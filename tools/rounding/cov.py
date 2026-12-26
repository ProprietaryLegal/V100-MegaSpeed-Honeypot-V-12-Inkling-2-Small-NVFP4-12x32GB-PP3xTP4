# SPDX-License-Identifier: Apache-2.0
"""cov.py : while a text is read, what the dense weights multiply is looked at (for forms.py): the input of a layer's wide matrix, 4,608 wide (a global layer has three, one for each group of rows),
and of its out matrix, the four cards' gates side by side, 6,144 wide. The rows wait in the machine's memory until the text is read. Then
of texts to learn from (`learn*`, and all that the model has written itself): x^T x over all living rows, FP32, the lower triangle row by row, summed up over the texts and kept at the end of a
form as FORM/moments.stageN.safetensors, {"L5.wide.0": .., "L5.out": ..}: what learnt rounding needs to know;
of every other text: every tenth row itself, FP16, beside the arm's work as rows.stageN.safetensors: what a rounding is judged by.
Of texts to learn from the hand-over a stage has taken is deleted when the stage is done: it is large and nobody needs it again."""
import torch
from safetensors.torch import save_file

from models.inkling2 import shape as s
from models.inkling2.engine import read_kernels, relay

EACH, AT_ONCE = 10, 4096
rows: dict[str, list[torch.Tensor]] = {}
sums: dict[str, torch.Tensor] = {}
gates: dict[int, torch.Tensor] = {}
now = {"learn": False, "on": True}  # on: not every form of a run has to be looked at (forms.py)
kept = {"files": 0, "rows": 0}


def add(name: str, x: torch.Tensor) -> None:
    rows.setdefault(name, []).append((x if now["learn"] else x[::EACH]).cpu())


def moments(parts: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """The lower triangle of x^T x."""
    n = parts[0].shape[1]
    m = torch.zeros(n, n, device=device)
    for some in torch.cat(parts).split(AT_ONCE):
        x = some.to(device).float()
        m.addmm_(x.T, x)
    return m[torch.ones(n, n, dtype=torch.bool, device=device).tril()].cpu()


def to_learn_from(text) -> bool:
    return text.name.startswith("learn") or text.own is not None


def by_stage(engine, some: dict):
    for stage in engine.stages:
        if mine := {name: x for name, x in some.items() if int(name[1 : name.index(".")]) in stage.layers}:
            yield stage, mine


def finish(engine, folder) -> None:
    """A form has done all its texts."""
    for stage, mine in by_stage(engine, sums):
        save_file(mine, folder / f"moments.stage{stage.index}.safetensors")
        kept["files"] += 1
    sums.clear()


def install() -> None:
    wide, out, run, work = read_kernels.Attention.wide, read_kernels.Attention.out, relay.run, relay.work

    def wide_too(self, c) -> None:
        wide(self, c)
        if c.card.r == 0 and now["on"]:
            live = int(c.chunk.head[3])
            kept["rows"] += live
            for i in range(3 if s.is_global(c.layer) else 1):
                add(f"L{c.layer}.wide.{i}", c.chunk.x[i][:live])

    def out_too(self, c) -> None:
        out(self, c)
        if not now["on"]:
            return
        gates[c.card.r] = c.chunk.gated[: int(c.chunk.head[3])].cpu()
        if len(gates) == s.CARDS:
            add(f"L{c.layer}.out", torch.cat([gates.pop(r) for r in range(s.CARDS)], dim=1))

    def run_too(engine, passes, text, slot, folder, drafts):
        rows.clear(), gates.clear()
        now["learn"] = to_learn_from(text)
        said = run(engine, passes, text, slot, folder, drafts)
        for stage, mine in by_stage(engine, rows):
            if now["learn"]:
                for name, parts in mine.items():
                    new = moments(parts, stage.cards[-1].device)
                    sums[name] = sums[name].add_(new) if name in sums else new
            else:
                save_file({name: torch.cat(parts) for name, parts in mine.items()}, folder / f"rows.stage{stage.index}.safetensors")
                kept["files"] += 1
        rows.clear()
        return said

    def work_too(engine, stages, all_stages, text, slot, folder, arm, go_on, drafts) -> None:
        work(engine, stages, all_stages, text, slot, folder, arm, go_on, drafts)
        taken, given = (folder / arm.name / f"border{i}.safetensors" for i in (stages[0], stages[-1] + 1))
        if to_learn_from(text) and stages[0] and not taken.is_symlink() and given.exists():  # given only in memory yet (forms.py): a run that is ended would have neither
            taken.unlink(missing_ok=True)

    read_kernels.Attention.wide, read_kernels.Attention.out, relay.run, relay.work = wide_too, out_too, run_too, work_too


def told() -> str:
    return f"what the dense weights multiply: {kept['files']} files, {kept['rows']} rows of layers"
