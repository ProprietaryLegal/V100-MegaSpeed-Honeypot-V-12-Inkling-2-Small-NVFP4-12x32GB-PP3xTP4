# SPDX-License-Identifier: Apache-2.0
"""The maker's code in FP32 over whole texts, a layer at a time: what every part of the engine is compared with.

    $PY -m models.inkling2.reference.run --out DIR chat code opinion     the golden files, with the BF16 runs beside them
    $PY -m models.inkling2.reference.run --out DIR --plain mytext.json ...                          any token files, FP32 only: picks, features, ends

A text is a name in <out>/texts/ or the path of a token file (texts.py says what is in one). README.md in the golden folder names every file and tensor.
All texts go through a layer in one call, laid end to end with a few rows between them that the maker's own padding mask keeps out of the convolutions.
Each layer runs three times while it is loaded: in FP32 (the truth), in BF16 from the FP32 state ("local", what one layer adds), and in BF16 from its
own state ("free", the maker's real run); the two in BF16 go through together. `--first` goes on from the state the last call left. Needs the maker's transformers (main f49b28c).
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file
from safetensors.torch import save_file as write_file
from torch import nn

from .. import shape
from . import card, maker
from .checkpoint import Checkpoint
from .compare import INNER, off, other_picks
from .record import Ranges, Recorder
from .rounded import WAYS, Change
from .texts import Text, load

ROOM = 5  # GB of the card
STRIDE = 8  # every eighth row is measured besides the windows
BEFORE = shape.TAPS - 1  # rows before a window that its convolutions reach, and so the rows that keep two texts apart
HEAD_ROWS = 128  # rows whose logits are on the card at once
HISTORY = ("k_raw", "v_raw", "att_out", "exp_out")  # what goes into the four convolutions
FP32, BF16 = torch.float32, torch.bfloat16
Columns = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Texts:
    """Several texts in one pass. A row of the pass is a token of one of them or one of the rows between two; `kept` counts without those between."""

    texts: list[Text]
    folders: list[Path]
    kept: torch.Tensor  # the rows of which everything is kept, rising

    def laid(self, between: int) -> list[tuple[int, int]]:
        """[first, end) of each text when this many rows lie between two."""
        out, at = [], 0
        for t in self.texts:
            out.append((at, at + len(t.tokens)))
            at += len(t.tokens) + between
        return out

    @property
    def spans(self) -> list[tuple[int, int]]:
        return self.laid(BEFORE)

    def twice(self) -> Texts:
        """The same texts again behind themselves: two runs in one pass."""
        return Texts(self.texts * 2, self.folders * 2, torch.cat([self.kept, self.kept + self.laid(0)[-1][1]]))

    @property
    def real(self) -> torch.Tensor:
        """The rows of the pass that are tokens."""
        return torch.cat([torch.arange(a, b) for a, b in self.spans])

    def split(self, x: torch.Tensor) -> list[torch.Tensor]:
        """A column of all texts' rows, without those between, as one column a text."""
        return [x[a:b].contiguous() for a, b in self.laid(0)]

    def kept_of(self, i: int, a: int, b: int) -> slice:
        """Where the rows a to b of text i stand among the kept rows."""
        first = self.laid(0)[i][0]
        lo, hi = torch.searchsorted(self.kept, torch.tensor([first + a, first + b])).tolist()
        return slice(lo, hi)


@dataclass
class State:
    """What goes from layer to layer, in host memory, for every row of the pass."""

    partial: torch.Tensor  # [rows, hidden]
    blocks: torch.Tensor  # [rows, completed blocks, hidden]

    def after(self, layer: int, partial: torch.Tensor) -> State:
        done = self.blocks if layer % shape.BLOCK_LAYERS else torch.cat([self.blocks, self.partial[:, None]], dim=1)
        return State(partial, done)

    def beside(self, other: State) -> State:
        """Two runs in one pass, in the second one's type, with the rows between them that keep two texts apart."""

        def join(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return torch.cat([a.to(b.dtype), b.new_zeros(BEFORE, *b.shape[1:]), b])

        return State(join(self.partial, other.partial), join(self.blocks, other.blocks))


def save_file(tensors: Columns, path: Path) -> None:
    """Whole or not there: others read these files while the pass goes on."""
    part = path.with_suffix(".part")
    write_file(tensors, part)
    part.replace(path)


def say(*what: object) -> None:
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *what, flush=True)


def lay(texts: list[Text], out: Path, plain: bool) -> Texts:
    kept, first = set(), 0
    for t in texts:
        n = len(t.tokens)
        if not plain:
            kept |= {first + r for r in range(0, n, STRIDE if n > 256 else 1)}
            for a, b in t.windows:
                kept |= {first + r for r in range(max(0, a - BEFORE), b)}
        first += n
    folders = [out / t.name for t in texts]
    for f in folders:
        f.mkdir(parents=True, exist_ok=True)
    return Texts(texts, folders, torch.tensor(sorted(kept), dtype=torch.long))


@torch.no_grad()
def through(layer: nn.Module, t: Texts, state: State, dtype: torch.dtype, device: torch.device, ranges: Ranges | None) -> tuple[torch.Tensor, Columns, Columns]:
    """All texts through one layer: the new partial sum, the kept rows, the whole columns."""
    recorder = Recorder(layer, t.spans, t.kept, ranges)
    layer.self_attn.spans = t.spans
    x, blocks = state.partial.to(device, dtype)[None], state.blocks.to(device, dtype)[None]

    mixed = [blocks]  # what the two mixes read; a gigabyte in the late layers, and the experts after them need the room

    def second_mix_begins(_: nn.Module, args: tuple[torch.Tensor, torch.Tensor]) -> None:
        if args[0] is not blocks:  # the layer completes a block and has put it behind a copy of the others: these are not needed any more
            blocks.data = blocks.new_empty(0)
            mixed.append(args[0])

    def experts_begin(_: nn.Module, args: tuple[torch.Tensor]) -> None:
        for b in mixed:
            b.data = b.new_empty(0)

    layer.mlp_input.register_forward_pre_hook(second_mix_begins)
    layer.mlp.register_forward_pre_hook(experts_begin)
    between = torch.zeros(1, x.shape[1], device=device)
    between[:, t.real.to(device)] = 1
    out = layer(x, blocks, conv_mask=between if len(t.texts) > 1 else None)
    kept, whole = recorder.result()
    return out[0].contiguous(), kept, whole


def noise(true: Columns, other: Columns, device: torch.device) -> Columns:
    """How far a BF16 run is from the truth, row by row. An expert's inner values count where both runs chose the same experts in the same order."""
    same = (true["pick"] == other["pick"]).all(dim=1)
    out = {}
    for name, a in true.items():
        if name in ("pick", "gap") or name not in other:
            continue
        d = off(other[name].to(device), a.to(device)).cpu()
        out[name] = torch.where(same, d, torch.nan) if name in (*INNER, "pick_weight") else d
    return out


def window_files(t: Texts, name: str, true: Columns, runs: list[Columns]) -> None:
    for i, text in enumerate(t.texts):
        for a, b in text.windows:
            at = t.kept_of(i, a, b)
            out = {k: v[at].contiguous() for k, v in true.items()}
            if a >= BEFORE:
                out |= {f"before.{k}": true[k][at.start - BEFORE : at.start].contiguous() for k in HISTORY}
            save_file(out, t.folders[i] / f"{name}.w{a:05d}.safetensors")
            if runs:
                save_file({k: torch.stack([r[k][at] for r in runs]) for k in runs[0]}, t.folders[i] / f"{name}.w{a:05d}.bf16.safetensors")


def one_layer(t: Texts, layer: int, make: Callable[[torch.dtype], nn.Module], device: torch.device, true: State, free: State | None) -> tuple[State, State | None, str]:
    """`make` gives the layer in one type; only one of them is on the card at a time, and of the truth nothing stays there."""
    name, ranges = f"L{layer:02d}", Ranges()
    out, kept, whole = through(make(FP32), t, true, FP32, device, ranges)
    out = out.cpu()
    spread = ranges.result()
    where = t.folders[0].parent / "range"
    where.mkdir(exist_ok=True)
    (where / f"{name}.json").write_text(json.dumps({k: asdict(v) for k, v in spread.items()}))
    wanted = whole.keys() if len(t.kept) else {"pick", "partial_in"} if layer in shape.FEATURE_LAYERS else {"pick"}
    split = {k: t.split(whole[k]) for k in wanted}
    for i, folder in enumerate(t.folders):
        save_file({k: v[i] for k, v in split.items()}, folder / f"{name}.all.safetensors")
    news = f"largest {max(s.top for s in spread.values()):.4g}, over 65,504: {sum(s.over for s in spread.values())}"
    runs: list[Columns] = []
    free_after = None
    if free is not None:
        b_out, b_kept, b_whole = through(make(BF16), t.twice(), true.beside(free), BF16, device, None)
        b_out, apart = b_out.cpu(), []
        ends, picks = (b_out[: len(out)], b_out[-len(out) :]), b_whole["pick"].chunk(2)
        for i in (0, 1):  # from the FP32 state, from its own
            runs.append({k: v.chunk(2)[i] for k, v in b_kept.items()})
            apart.append(noise(kept, runs[i], device) | {"all.partial_out": off(ends[i][t.real], out[t.real]), "all.pick": other_picks(picks[i], whole["pick"])})
        free_after = free.after(layer, ends[1].clone())
        for i, folder in enumerate(t.folders):
            at = t.kept_of(i, 0, len(t.texts[i].tokens))
            cut = {k: torch.stack([t.split(d[k])[i] if k.startswith("all.") else d[k][at] for d in apart]) for k in apart[0]}
            save_file(cut | {"rows": (t.kept[at] - t.laid(0)[i][0]).contiguous()}, folder / f"{name}.noise.safetensors")
        news += ", BF16 off by (middle row) " + ", ".join(f"{d['all.partial_out'].median():.4f}" for d in apart)
    if len(t.kept):
        window_files(t, name, kept, runs)
    return true.after(layer, out), free_after, news


@torch.no_grad()
def the_end(t: Texts, ckpt: Checkpoint, cfg: maker.Inkling2TextConfig, change: Change, device: torch.device, true: State, free: State | None) -> None:
    """The final mix, norm and head: the five best tokens of every row, the final rows, the features, the window rows' full logits."""
    real, unembed = t.real, change("model.llm.unembed.weight", ckpt.tensor("model.llm.unembed.weight"))
    follows = torch.cat([torch.tensor(x.tokens[1:] + [-1]) for x in t.texts])  # the token the text goes on with
    out: Columns = {"tokens": torch.cat([torch.tensor(x.tokens) for x in t.texts]), "partial_out": true.partial[real]}
    for label, state, dtype in [("", true, FP32)] + ([("local.", true, BF16), ("free.", free, BF16)] if free is not None else []):
        x = maker.final_rows(ckpt, cfg, state.partial[real].to(dtype), state.blocks[real].to(dtype), device)
        head = maker.Head(cfg, unembed, dtype, device)
        best, ids, chance, behind = [], [], [], []
        for a in range(0, len(real), HEAD_ROWS):
            _, capped = head(x[a : a + HEAD_ROWS])
            top = capped.topk(5, dim=1)
            best.append(top.values.cpu())
            ids.append(top.indices.int().cpu())
            at = follows[a : a + HEAD_ROWS].to(device).clamp_min(0)[:, None]
            chance.append(torch.log_softmax(capped, dim=1).gather(1, at)[:, 0].cpu())
            behind.append((top.values[:, 0] - capped.gather(1, at)[:, 0]).cpu())
        out |= {f"{label}x_end": x.cpu(), f"{label}top5_logit": torch.cat(best), f"{label}top5_token": torch.cat(ids)}
        out |= {f"{label}log_chance_of_next": torch.cat(chance), f"{label}behind": torch.cat(behind)}
        if label == "":
            for i, text in enumerate(t.texts):
                for a, b in text.windows:
                    mine = t.split(x)[i][a:b]
                    raw, capped = head(mine)
                    save_file({"x_end": mine.contiguous().cpu(), "logit_raw": raw.cpu(), "logit": capped.cpu()}, t.folders[i] / f"end.w{a:05d}.safetensors")
        del head
    split = {k: t.split(v) for k, v in out.items()}
    for i, text in enumerate(t.texts):
        mine = {k: v[i] for k, v in split.items()}
        save_file(mine, t.folders[i] / "end.safetensors")
        features = [load_file(t.folders[i] / f"L{at:02d}.all.safetensors")["partial_in"] for at in shape.FEATURE_LAYERS[:-1]] + [mine["x_end"]]
        save_file({"feature": torch.stack(features)}, t.folders[i] / "features.safetensors")
        says, sure = mine["top5_token"][:-1, 0], mine["log_chance_of_next"][:-1]
        say(f"{text.name}: the best token is the text's next one in {float((says == mine['tokens'][1:]).float().mean()):.1%} of the rows, perplexity {float((-sure).mean().exp()):.3f}")
        if text.written:
            late = mine["behind"][-text.written - 1 : -1]
            say(f"{text.name}: of the {text.written} tokens written, {int((late > 0).sum())} are not the best one here; the furthest lies {float(late.max()):.3f} behind it (logits)")


def state_file(out: Path, t: Texts) -> Path:
    return out / f"state.{'-'.join(x.name for x in t.texts)}.safetensors"


def keep_state(out: Path, t: Texts, layer: int, true: State, free: State | None) -> None:
    held = {"next": torch.tensor(layer), "true.partial": true.partial, "true.blocks": true.blocks}
    if free is not None:
        held |= {"free.partial": free.partial, "free.blocks": free.blocks}
    save_file(held, state_file(out, t))


def begin(t: Texts, out: Path, first: int, plain: bool, ckpt: Checkpoint, cfg: maker.Inkling2TextConfig) -> tuple[State, State | None]:
    if first:
        s = load_file(state_file(out, t))
        if int(s["next"]) != first:
            raise ValueError(f"the kept state enters layer {int(s['next'])}, not {first}")
        return State(s["true.partial"], s["true.blocks"]), None if plain else State(s["free.partial"], s["free.blocks"])

    def new(dtype: torch.dtype) -> State:
        x = torch.zeros(t.spans[-1][1], cfg.hidden_size, dtype=dtype)
        for (a, b), text in zip(t.spans, t.texts):
            x[a:b] = maker.embed(ckpt, cfg, torch.tensor(text.tokens), dtype)
        return State(x, x.new_zeros(len(x), 0, cfg.hidden_size))

    return new(FP32), None if plain else new(BF16)


def wait_for(ckpt: Checkpoint, layer: int, minutes: int) -> bool:
    """True when the layer's files are whole. The download brings one every few minutes; none for `minutes` means that it has stopped."""
    names, until = maker.layer_names(ckpt, layer), time.time() + 60 * minutes
    if not ckpt.whole(names) and minutes:
        say(f"layer {layer} has not arrived yet")
    while not ckpt.whole(names):
        if time.time() >= until:
            return False
        time.sleep(5)
    return True


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("texts", nargs="+")
    ask.add_argument("--out", type=Path, required=True)
    ask.add_argument("--first", type=int, default=0)
    ask.add_argument("--last", type=int, default=shape.LAYERS, help="one past the last layer")
    ask.add_argument("--plain", action="store_true", help="no windows, no BF16 runs: the picks, the features and the ends")
    ask.add_argument("--weights", choices=WAYS, default="published", help="the dense weights as a kernel would hold them (rounded.py), with --plain; ends.py compares")
    ask.add_argument("--wait", type=int, default=0, help="minutes to wait for a layer that is still being downloaded")
    args = ask.parse_args()
    if args.weights != "published" and not args.plain:
        ask.error("other weights are no golden files: --plain and a folder of their own")
    change = WAYS[args.weights]

    device = card.take(ROOM)
    ckpt = Checkpoint()
    cfg = maker.text_config(ckpt)
    t = lay([load(Path(x) if x.endswith(".json") else args.out / "texts" / f"{x}.json") for x in args.texts], args.out, args.plain)
    true, free = begin(t, args.out, args.first, args.plain, ckpt, cfg)

    with ThreadPoolExecutor(8) as readers, ThreadPoolExecutor(1) as ahead:
        room = [torch.empty(maker.expert_bytes(ckpt, 0), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        coming: Future[maker.Published] | None = None
        at = args.first

        def fetch(layer: int) -> Future[maker.Published]:
            return ahead.submit(maker.read_experts, ckpt, layer, room[layer % 2], readers)

        while at < args.last and wait_for(ckpt, at, args.wait):
            t0 = time.time()
            experts = (coming or fetch(at)).result()
            coming = fetch(at + 1) if at + 1 < args.last and ckpt.whole(maker.layer_names(ckpt, at + 1)) else None
            dense = {n: change(n, ckpt.tensor(n)) for n in maker.dense_names(ckpt, at)}
            t1 = time.time()
            true, free, news = one_layer(t, at, partial(maker.decoder_layer, cfg, at, dense, experts, device=device), device, true, free)
            say(f"layer {at}: read {t1 - t0:.1f} s, run {time.time() - t1:.1f} s, card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, {news}")
            at += 1
            keep_state(args.out, t, at, true, free)
    if at < args.last:
        say(f"layer {at} did not arrive; the state before it is kept")
        return 3
    if at == shape.LAYERS:
        the_end(t, ckpt, cfg, change, device, true, free)
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
