# SPDX-License-Identifier: Apache-2.0
"""trim.py LIBRARY [OUT] [--leave-places]: takes the tensor work that nobody reads out of a finished V100 library.

One `mma.sync.aligned.m8n8k4` becomes four machine instructions, HMMA.884 STEP0 to STEP3, each two of a lane's eight sums. A round of writing has four rows at the most, so with the inputs as second operand
STEP2 and STEP3 make sums that nobody reads (inkling2_experts/fp4.cuh, mma_few). The compiler (nvcc 12.4) leaves them in. A step is dead if no way through the program leads from its two sums to an
instruction that reads them, other than a dead step. What each instruction reads and writes and where it jumps says NVIDIA's disassembler (nvdisasm -plr).

The rest is closed up: every jump, return address, jump table and list of offsets is made anew. A dead step's pause goes to the instruction in front of it, what it waits for to the one behind it, and the
flags that it raises to the step of its product that stays: so a warp does everything that stays at the clock at which it did it before, and the others of its scheduler get the turns that are free now. In
the end the disassembler must show the old program without the dead steps, name for name and label for label; anything this program does not know is an error. --leave-places: empty instructions in the
places of the dead steps, nothing moves. The library must hold its programs uncompressed (nvcc -no-compress)."""
from __future__ import annotations

import re
import struct
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

MACHINE = 190  # of an ELF file for NVIDIA's cards
SIZE, LINE = 16, 128  # bytes of an instruction; a program's length is a multiple of a line's, empty instructions fill the last one
HMMA, BRA, BSSY, CALL, RET, BRX, MOV = 0x236, 0x947, 0x945, 0x944, 0x950, 0x949, 0x802  # the low twelve bits of an instruction
FAR = {BRA, BSSY, CALL, RET, BRX}  # those that hold the distance to a place in the program
NOP = 0x7918
NO_FLAG = 7
OFFSETS, PAIRS, TABLE = {0x31, 0x28, 0x1C, 0x1D}, 0x44, 0x34  # .nv.info: lists of offsets of instructions; offsets with a mask each; jump tables
HARMLESS = {0x05, 0x0A, 0x10, 0x17, 0x19, 0x1B, 0x1E, 0x29, 0x36, 0x37}  # .nv.info: sizes, parameters, versions, numbers of registers: nothing in them moves with the program


@dataclass
class Control:
    """The 21 bits in which the compiler tells a unit how long the warp pauses, which flags it raises and which it waits for."""

    pause: int
    stay: int
    written: int
    read: int
    wait: int
    again: int  # operands kept for the next instruction

    @staticmethod
    def of(high: int) -> Control:
        bits = high >> 41
        return Control(bits & 15, bits >> 4 & 1, bits >> 5 & 7, bits >> 8 & 7, bits >> 11 & 63, bits >> 17 & 15)

    def into(self, high: int) -> int:
        return high & ((1 << 41) - 1) | (self.pause | self.stay << 4 | self.written << 5 | self.read << 8 | self.wait << 11 | self.again << 17) << 41


@dataclass
class Instruction:
    at: int
    text: str
    low: int
    high: int
    reads: int  # one bit a register
    writes: int
    decides: int  # the predicates that it writes, one bit each
    labels: list[str] = field(default_factory=list)

    @property
    def kind(self) -> int:
        return self.low & 0xFFF

    @property
    def sure(self) -> bool:
        return self.low >> 12 & 15 == 7  # it runs on every lane, whatever the predicates say

    @property
    def guard(self) -> int:  # the predicate and whether it is turned round
        return self.low >> 12 & 15

    @property
    def name(self) -> str:
        return re.sub(r"^@!?U?P\w+\s+", "", self.text).split()[0]

    @property
    def idle(self) -> bool:  # it does nothing but write registers, on every lane: a tensor step, or a move from register to register
        return self.sure and (self.kind == HMMA or re.search(r"^(?:MOV R\d+|IMAD\.MOV\.U32 R\d+, RZ, RZ), R\d+$", self.text) is not None)

    @property
    def product(self) -> tuple[int, int]:  # the first registers of a tensor step's two operands
        return self.low >> 24 & 255, self.low >> 32 & 255


@dataclass
class Program:
    name: str
    place: int  # of its machine code in the library
    code: list[Instruction]
    where: dict[str, int]  # label: index of the instruction behind it


def fail(what: str) -> SystemExit:
    return SystemExit(f"trim.py: {what}")


# ---- the file

@dataclass(frozen=True)
class Section:
    name: str
    kind: int
    at: int
    length: int
    info: int
    header: int  # where the file says all this


def images(d: bytes) -> Iterator[tuple[int, list[Section], int]]:
    """Every V100 program file in a library: where it begins, its sections, its length."""
    at = -1
    while (at := d.find(b"\x7fELF\x02\x01", at + 1)) >= 0:
        if struct.unpack_from("<H", d, at + 0x12)[0] != MACHINE:
            continue
        phoff, shoff = struct.unpack_from("<QQ", d, at + 0x20)
        phsize, phcount, size, count, names = struct.unpack_from("<HHHHH", d, at + 0x36)
        rows = [struct.unpack_from("<IIQQQQII", d, at + shoff + i * size) for i in range(count)]
        base = at + rows[names][4]
        found = [Section(d[base + r[0] : d.index(b"\0", base + r[0])].decode(), r[1], at + r[4], r[5], r[7], at + shoff + i * size) for i, r in enumerate(rows)]
        yield at, found, max(shoff + count * size, phoff + phcount * phsize, *(s.at - at + s.length for s in found if s.kind != 8))


def listing(image: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(image)
        f.flush()
        return subprocess.run(["nvdisasm", "-plr", f.name], check=True, capture_output=True, text=True).stdout


def programs(text: str, d: bytes, sections: list[Section]) -> Iterator[Program]:
    """The kernels of a program file as the disassembler shows them, with the machine words from the file."""
    codes = {s.name: s for s in sections if s.name.startswith(".text.")}
    for part in re.split(r"(?m)^(?=\t\.section\t)", text):
        head = re.match(r"\t\.section\t(\.text\.[^,]+),", part)
        if not head:
            continue
        section = codes[head[1]]
        columns: list[tuple[int, int]] = []  # of the lifetimes: where each register's mark stands, and behind them each predicate's
        many = 0  # registers
        code: list[Instruction] = []
        waiting: list[str] = []
        for line in part.split("\n"):
            said, *more = re.split(r"// [|+]", line, maxsplit=1)
            lives = more[0] if more else ""
            if not columns and re.match(r"\s+#(\s+\d+)+", lives):
                parts = lives.split("|")
                many = len(re.findall(r"\d+", parts[0]))
                columns = [m.span() for m in re.finditer(r"\d+", parts[0] + "|" + parts[1])]
            if m := re.match(r"([.$\w]+):\s*$", said):
                waiting.append(m[1])
            elif m := re.match(r"\s+/\*([0-9a-f]+)\*/\s+(.*?)\s*;?\s*$", said):
                at, i = int(m[1], 16), len(code)
                if at != i * SIZE or not columns:
                    raise fail(f"{head[1]}: the listing is not read right at {m[1]}")
                low, high = struct.unpack_from("<QQ", d, section.at + at)
                marks = ["" if m[2].startswith("CALL") else lives[a:b].strip() for a, b in columns]  # what a function touches, its own instructions say
                bad = set(marks) - {"", ":", "^", "v", "x"}
                if bad:
                    raise fail(f"{head[1]} at {m[1]}: marks {bad}")
                reads, writes = (sum(1 << r for r, x in enumerate(marks) if x in kinds) for kinds in (("v", "x"), ("^", "x")))
                own = (1 << many) - 1
                code.append(Instruction(at, re.sub(r"\s+", " ", m[2]), low, high, reads & own, writes & own, writes >> many, waiting))
                waiting = []
        rest = d[section.at + len(code) * SIZE : section.at + section.length]  # the disassembler does not show the empty ones that fill the last line
        if any(struct.unpack_from("<Q", rest, k)[0] != NOP for k in range(0, len(rest), SIZE)):
            raise fail(f"{head[1]}: {len(code)} instructions in {section.length} bytes")
        yield Program(head[1][6:], section.at, code, {name: i for i, one in enumerate(code) for name in one.labels} | {name: len(code) for name in waiting})


# ---- the ways through a program

def label(one: Instruction) -> str:
    m = re.search(r"`\(([^)]+)\)", one.text)
    if not m:
        raise fail(f"{one.at:#x}: no label in {one.text}")
    return m[1]


def functions(p: Program) -> list[tuple[str, range]]:
    """The kernel itself and behind it the compiler's own functions, which only a CALL enters."""
    begins = sorted((i, name) for name, i in p.where.items() if name == p.name or name.startswith("$__internal_"))
    ends = [i for i, _ in begins[1:]] + [len(p.code)]
    return [(name, range(i, end)) for (i, name), end in zip(begins, ends)]


def ways(p: Program) -> list[list[int]]:
    """Behind each instruction all that can come next. A CALL goes on to the instruction behind it (what the function reads, dead_ones adds), a RET nowhere. BSSY names the place where the lanes meet again
    and keeps it in a register B; BSYNC of the same register goes there: which BSSY it can be, their ways say."""
    end = len(p.code)
    on: list[list[int]] = []
    for i, one in enumerate(p.code):
        name, then = one.name.split(".")[0], [i + 1]
        if one.kind == BRA:
            then = [p.where[label(one)]] + ([] if one.sure and one.name == "BRA" else then)
        elif one.kind == BRX:
            then = [p.where[x] for x in re.search(r'"BRANCH_TARGETS ([^"]+)"', one.text)[1].split(",")] + ([] if one.sure else then)
        elif name in ("EXIT", "RET"):
            then = [] if one.sure else then
        elif name == "BMOV" and not re.search(r"BMOV\.32\.CLEAR RZ, B\d+$", one.text) or name in ("JMP", "JMX", "JCAL", "RTT", "KILL", "PBK", "SSY", "BRK"):
            raise fail(f"{one.at:#x}: {one.text} goes a way that is not known here")
        on.append([x for x in then if x < end])
    place: list[dict[str, set[int]]] = [{} for _ in p.code]  # in front of each instruction: where a BSYNC of each register would go
    todo = [r[0] for _, r in functions(p)]
    seen = [False] * end
    while todo:
        i = todo.pop()
        one, seen[i], here = p.code[i], True, place[i]
        register = one.text.split()[-1] if one.name == "BSYNC" else ""
        if register:
            on[i] = sorted(set(on[i]) | here.get(register, set()))
        if one.kind == BSSY:
            here = {**here, one.text.split()[-2].rstrip(","): {p.where[label(one)]}}
        for x in on[i]:
            more = not seen[x]
            for name, to in here.items():
                if not to <= place[x].get(name, set()):
                    place[x][name] = place[x].get(name, set()) | to
                    more = True
            if more:
                todo.append(x)
    return on


Live = tuple[int, ...]  # sets of registers (one bit each) that somebody will read: [the guard of whoever reads them]. Guard 7: whatever the predicates say; 0 to 6: if this one is true; 8 to 14: if it is false
ALWAYS, GUARDS = 7, 16


def in_front(one: Instruction, out: list[int], needs: int, decides: int) -> Live:
    """What is live in front of an instruction with `out` behind it. A register that is read behind a predicate is not live in front of the instruction that writes it behind the same one, as long as nobody
    has decided the predicate anew in between."""
    for k in range(7):
        if decides >> k & 1:
            out[ALWAYS] |= out[k] | out[k + 8]
            out[k] = out[k + 8] = 0
    for g in range(GUARDS) if one.sure else (one.guard,):
        out[g] &= ~one.writes
    out[one.guard] |= needs
    return tuple(out)


def dead_ones(p: Program) -> set[int]:
    """The tensor steps from whose sums no way leads to a reader, and the moves that only hand such sums on from one register to another. Each counts as dead until a reader is found."""
    on = ways(p)
    inside = {}  # of the functions: what they read, and which predicates they decide
    for name, there in functions(p):
        inside[name] = [0, 0]
        for i in there:
            inside[name][0] |= p.code[i].reads
            inside[name][1] |= p.code[i].decides
    before: list[list[int]] = [[] for _ in p.code]
    for i, many in enumerate(on):
        for x in many:
            before[x].append(i)
    live: list[Live] = [(0,) * GUARDS] * len(p.code)  # in front of each instruction
    dead, todo = set(range(len(p.code))), list(range(len(p.code)))
    while todo:
        i = todo.pop()
        one = p.code[i]
        out = [0] * GUARDS
        for x in on[i]:
            out = [a | b for a, b in zip(out, live[x])]
        if not (one.idle and one.writes and not one.writes & _any(out)):
            dead.discard(i)
            reads, decides = inside[label(one)] if one.kind == CALL else (0, 0)
            out = in_front(one, out, one.reads | reads, one.decides | decides)
        if tuple(out) != live[i]:
            live[i] = tuple(out)
            todo += before[i]
    return dead


def _any(live: Live | list[int]) -> int:
    out = 0
    for x in live:
        out |= x
    return out


# ---- without them

def distance(one: Instruction) -> int:
    """From the instruction behind this one to the place it names. The two lowest bits of the field say something else."""
    far = one.low >> 32 & ~3 | (one.high & 0x3FFFF) << 32
    return far - (1 << 50) if far >> 49 else far


def with_distance(one: Instruction, far: int) -> None:
    if far % 4:
        raise fail(f"{one.at:#x}: a distance of {far}")
    far &= (1 << 50) - 1
    one.low = one.low & 0x3FFFFFFFF | (far & 0xFFFFFFFF) << 32
    one.high = one.high & ~0x3FFFF | far >> 32


def loosen(p: Program, dead: set[int]) -> tuple[set[int], set[int]]:
    """Gives what hangs on the dead steps to their neighbours. Returns those that can go for good, and those whose place must stay, empty."""
    empty: set[int] = set()
    for i in sorted(dead):
        one, c = p.code[i], Control.of(p.code[i].high)
        if one.kind != HMMA:
            if (c.written, c.read) != (NO_FLAG, NO_FLAG):
                raise fail(f"{p.name} at {one.at:#x}: a move that raises a flag")
            continue
        # the step of the same product in front of it that stays: whoever waits for a flag of the product now waits for that one
        j = i - 1
        while j >= 0 and not p.code[j + 1].labels and not (p.code[j].kind == HMMA and j not in dead and p.code[j].product == one.product):
            j -= 1
        if j < 0 or p.code[j + 1].labels or i - j > 24:
            raise fail(f"{p.name} at {one.at:#x}: a dead step without a living one of its product in front of it")
        first, kept = p.code[j], Control.of(p.code[j].high)
        for which in ("written", "read"):
            ours, theirs = getattr(c, which), getattr(kept, which)
            if ours != NO_FLAG and theirs not in (NO_FLAG, ours):
                raise fail(f"{p.name} at {one.at:#x}: two different flags for one product")
            if ours != NO_FLAG:
                setattr(kept, which, ours)
        if not any(k not in dead and p.code[k].kind == HMMA and p.code[k].product == one.product for k in range(j + 1, i)):
            kept.again = 0
        first.high = kept.into(first.high)
        c.written = c.read = NO_FLAG
        c.again = 0
        one.high = c.into(one.high)
    for i in sorted(dead):
        one, c = p.code[i], Control.of(p.code[i].high)
        j, k = i - 1, i + 1
        while j in dead and j not in empty:
            j -= 1
        front, back = Control.of(p.code[j].high), Control.of(p.code[k].high)
        if one.labels or p.code[j].kind in FAR or front.pause + c.pause > 15:
            empty.add(i)
            continue
        front.pause += c.pause
        back.wait |= c.wait
        p.code[j].high, p.code[k].high = front.into(p.code[j].high), back.into(p.code[k].high)
    return dead - empty, empty


def rebuild(p: Program, dead: set[int], d: bytearray, sections: list[Section], leave: bool) -> tuple[int, set[int]]:
    """Takes the dead ones out of the library `d`. Returns how many went for good, and which instructions of the new program are the empty ones in the places of the others."""
    for i, one in enumerate(p.code):  # the distances are read right if they lead where the disassembler says
        if one.kind in (BRA, BSSY, CALL) and "`(" in one.text and one.at + SIZE + distance(one) != p.where[label(one)] * SIZE:
            raise fail(f"{p.name} at {one.at:#x}: {one.text} leads to {one.at + SIZE + distance(one):#x}")
        if one.kind in (RET, BRX) and one.at + SIZE + distance(one) != 0:
            raise fail(f"{p.name} at {one.at:#x}: {one.text} does not count from the program's begin")
    gone, empty = loosen(p, dead)
    if leave:
        gone, empty = set(), dead
    for i in empty:
        p.code[i].low, p.code[i].high = NOP, Control.of(p.code[i].high).into(0)
    new, n = {}, 0
    for i in range(len(p.code)):
        new[i * SIZE] = n * SIZE
        n += i not in gone
    new[len(p.code) * SIZE] = n * SIZE
    for i, one in enumerate(p.code):
        if one.kind == CALL:  # the register with the way back is set a few instructions in front of it, to a number
            k = next((k for k in range(i - 1, max(i - 12, -1), -1) if p.code[k].kind == MOV and p.code[k].low >> 32 == one.at + SIZE), None)
            if k is None:
                raise fail(f"{p.name} at {one.at:#x}: no return address in front of {one.text}")
            p.code[k].low = p.code[k].low & 0xFFFFFFFF | new[one.at + SIZE] << 32
        if one.kind in FAR:
            target = one.at + SIZE + distance(one)
            with_distance(one, new[target] - new[one.at] - SIZE)
    if gone:
        code = b"".join(struct.pack("<QQ", one.low, one.high) for i, one in enumerate(p.code) if i not in gone)
        code += struct.pack("<QQ", NOP, Control(0, 0, NO_FLAG, NO_FLAG, 0, 0).into(0)) * (-len(code) % LINE // SIZE)
        tables(p, d, sections, new, gone, len(code))
    else:
        code = b"".join(struct.pack("<QQ", one.low, one.high) for one in p.code)
    d[p.place : p.place + len(code)] = code
    return len(gone), {new[i * SIZE] // SIZE for i in empty}


def tables(p: Program, d: bytearray, sections: list[Section], new: dict[int, int], gone: set[int], length: int) -> None:
    """Everything outside the machine code that names a place in it, and its length."""
    here, own = next((i, s) for i, s in enumerate(sections) if s.name == ".text." + p.name)
    struct.pack_into("<Q", d, own.header + 0x20, length)
    jumps: set[int] = set()

    def moved(at: int) -> None:
        old, = struct.unpack_from("<I", d, at)
        if old not in new or old // SIZE in gone:
            raise fail(f"{p.name}: an offset {old:#x} that is no instruction's")
        struct.pack_into("<I", d, at, new[old])

    for s in sections:
        if s.name == ".nv.info." + p.name:
            at = s.at
            while at < s.at + s.length:
                form, what, size = struct.unpack_from("<BBH", d, at)
                at += 4
                if form != 4:
                    if what not in HARMLESS:
                        raise fail(f"{p.name}: an attribute {what:#x} nobody knows")
                    continue
                if what in OFFSETS:
                    for k in range(at, at + size, 4):
                        moved(k)
                elif what == PAIRS:
                    for k in range(at, at + size, 8):
                        moved(k)
                elif what == TABLE:
                    k = at
                    while k < at + size:
                        moved(k)
                        many, = struct.unpack_from("<I", d, k + 8)
                        for x in range(many):
                            jumps.add(struct.unpack_from("<I", d, k + 12 + 4 * x)[0])
                            moved(k + 12 + 4 * x)
                        k += 12 + 4 * many
                elif what not in HARMLESS:
                    raise fail(f"{p.name}: an attribute {what:#x} nobody knows")
                at += size
        elif s.name.startswith((".rel.text", ".rela.text")) and s.info == here:
            raise fail(f"{p.name}: its machine code has addresses that are put in when it is loaded")
        elif s.name == ".symtab":
            for k in range(s.at, s.at + s.length, 24):
                _, info, _, where, value, size = struct.unpack_from("<IBBHQQ", d, k)
                if where == here and info & 15 == 2:  # the kernel or a function that it calls; the last one goes on to the end of the section, as does the kernel
                    end = length if value + size == own.length else new[value + size]
                    struct.pack_into("<QQ", d, k + 8, new[value], end - new[value])
    for one in (x for x in p.code if x.kind == BRX):
        table = next(s for s in sections if s.name == ".nv.constant2." + p.name)
        at = table.at
        found = 0
        while at < table.at + table.length and struct.unpack_from("<I", d, at)[0] in jumps:  # it stands first
            moved(at)
            at, found = at + 4, found + 1
        if not found:
            raise fail(f"{p.name} at {one.at:#x}: no jump table in front of the constants")


# ---- is it still the same program?

def plain(p: Program, without: set[int]) -> list[str]:
    """The program as the disassembler says it, with labels by their order and without addresses, dead steps, and the empty instructions at the end."""
    code = [one for i, one in enumerate(p.code) if i not in without]
    while code and code[-1].text == "NOP" and not code[-1].labels:
        code.pop()
    numbers: dict[str, str] = {}
    out = []
    backs = {one.at + SIZE for one in code if one.kind == CALL}
    for one in code:
        out += [f"label {numbers.setdefault(x, str(len(numbers)))}" for x in one.labels]
        words = re.sub(r"\.L_x_\d+", lambda m: f"L{numbers.setdefault(m[0], str(len(numbers)))}", one.text).replace(".reuse", "")
        if one.kind == MOV and one.low >> 32 in backs:
            words = words.rsplit(",", 1)[0] + ", back"
        out.append(re.sub(r"^BRX (\w+) .*?\(", r"BRX \1 (", words))
    return out


def main() -> int:
    words = [x for x in sys.argv[1:] if x != "--leave-places"]
    leave, source = "--leave-places" in sys.argv, Path(words[0])
    d, seen = bytearray(source.read_bytes()), 0
    for at, sections, length in list(images(bytes(d))):
        if not any(s.name.startswith(".text.") for s in sections):
            continue
        for p in programs(listing(bytes(d[at : at + length])), bytes(d), sections):
            seen += 1
            steps, dead, long = sum(one.kind == HMMA for one in p.code), dead_ones(p), len(p.code)
            idle = sum(p.code[i].kind == HMMA for i in dead)
            if not dead:
                print(f"{p.name[-50:]}: {steps} tensor steps, all of them read")
                continue
            was = plain(p, dead)
            gone, empty = rebuild(p, dead, d, sections, leave)
            image = bytes(d[at : at + length])
            now = next(x for x in programs(listing(image), image, next(images(image))[1]) if x.name == p.name)
            if (left := dead_ones(now)) or was != (is_ := plain(now, empty)):
                k = 0 if left else next((k for k, (a, b) in enumerate(zip(was, is_)) if a != b), min(len(was), len(is_)))
                raise fail(f"{p.name}: the new program is not the old one without its dead steps" + (f", {len(left)} are left" if left else f": line {k}: {was[k : k + 1]} is now {is_[k : k + 1]}"))
            print(f"{p.name[-50:]}: of {steps} tensor steps nobody reads {idle}, nor {len(dead) - idle} moves: {gone} gone, {len(empty)} places empty; {long} instructions, now {long - gone}")
    if not seen:
        raise fail(f"{source}: no V100 program in it (compressed?)")
    out = Path(words[1]) if len(words) > 1 else source
    out.write_bytes(d)
    out.chmod(0o755)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
