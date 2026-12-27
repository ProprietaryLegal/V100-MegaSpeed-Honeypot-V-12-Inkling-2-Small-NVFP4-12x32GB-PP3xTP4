# SPDX-License-Identifier: Apache-2.0
"""Run python3 docs/img/make_charts.py to plot the public measurements in README.md."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TEXT = (HERE.parents[1] / "README.md").read_text()


def rows(header: str) -> list[list[str]]:
    table = TEXT.split("### " + header + "\n")[1].split("\n##")[0]
    values = [line.strip("|").split("|") for line in table.splitlines() if line.startswith("|")]
    return [[s.strip() for s in line] for line in values[2:]]


@dataclass(frozen=True)
class Palette:
    paper: str
    ink: str
    muted: str
    grid: str
    blue: str
    orange: str


THEMES = {
    "light": Palette("#fcfcfb", "#1a1a19", "#575954", "#e3e3df", "#2571c8", "#d95728"),
    "dark": Palette("#1a1a19", "#fcfcfb", "#c2c3bc", "#424541", "#67b1ff", "#ff8754"),
}


class Chart:
    def __init__(self, colors: Palette, mobile: bool, title: str, description: str):
        self.c = colors
        self.mobile = mobile
        self.width, self.height = (440, 690) if mobile else (880, 400)
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            f'<rect width="100%" height="100%" fill="{colors.paper}"/>',
            '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        ]
        self.label(24, 33, title, 20, bold=True)
        self.label(24, 57, "Twelve 32 GB V100s  ·  December 26, 2026", 14, muted=True)
        self.line(24, 75, self.width - 24, 75)
        if not mobile:
            self.line(440, 94, 440, 369)

    def label(self, x: float, y: float, text: str, size: int = 14, *, bold: bool = False,
              muted: bool = False, anchor: str = "start") -> None:
        color = self.c.muted if muted else self.c.ink
        self.lines.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
                          f'font-size="{size}" font-weight="{600 if bold else 400}" '
                          f'fill="{color}">{escape(text)}</text>')

    def line(self, x: int, y: int, right: int, end: int) -> None:
        self.lines.append(f'<path d="M{x} {y} L{right} {end}" stroke="{self.c.grid}" fill="none"/>')

    def bar(self, x: int, y: int, length: float, height: int, fill: str) -> None:
        self.lines.append(f'<rect x="{x}" y="{y}" width="{length:.3f}" height="{height}" rx="2" fill="{fill}"/>')

    def paired(self, title: str, subtitle: str, first: str, second: str,
               series: list[tuple[str, str, str]]) -> None:
        self.label(24, 104, title, 17, bold=True)
        self.label(24, 126, subtitle, muted=True)
        for x, color, key in ((24, self.c.blue, first), (203, self.c.orange, second)):
            self.bar(x, 143, 14, 6, color)
            self.label(x + 21, 151, key)
        scale = 234 / max(float(value) for _, a, b in series for value in (a, b))
        for row, (name, a, b) in enumerate(series):
            y = 177 + row * 53
            self.label(88, y + 14, name, anchor="end")
            for label, color, dy in ((a, self.c.blue, 0), (b, self.c.orange, 19)):
                length = scale * float(label)
                self.bar(102, y + dy - 6, length, 12, color)
                self.label(111 + length, y + dy + 5, label, bold=True)

    def single(self, title: str, subtitle: str, units: str, values: list[tuple[str, str]], foot: str) -> None:
        x, y = (0, 302) if self.mobile else (440, 0)
        if self.mobile:
            self.line(24, 379, 416, 379)
        self.label(x + 24, y + 104, title, 17, bold=True)
        self.label(x + 24, y + 126, subtitle, muted=True)
        self.label(x + 24, y + 151, units, bold=True)
        scale = 200 / max(float(value) for _, value in values)
        for row, (name, label) in enumerate(values):
            middle = y + 182 + row * (38 if len(values) == 5 else 50)
            length = scale * float(label)
            self.label(x + 141, middle + 5, name, anchor="end")
            self.bar(x + 153, middle - 8, length, 16, self.c.blue)
            self.label(x + 161 + length, middle + 5, label, bold=True)
        self.label(x + 24, y + 370, foot, 13, muted=True)

    def save(self, name: str, theme: str) -> None:
        extra = "-mobile" if self.mobile else ""
        (HERE / f"{name}{extra}-{theme}.svg").write_text("\n".join(self.lines + ["</g>", "</svg>", ""]))


CURVES = {  # text, light, dark: told apart by readers who are colour-blind, and named at the end of each line
    "Code": ("#2571c8", "#338ced"),
    "Law": ("#d95728", "#e76624"),
    "Reasoning": ("#00a88a", "#00a888"),
    "Prose": ("#8a3ab0", "#9887ef"),
}


class Context(Chart):
    """Tokens per second against the length of the context, reading on the left and writing on the right."""

    def __init__(self, theme: str, mobile: bool):
        super().__init__(THEMES[theme], mobile, "Inkling 2 Small  /  Speed by context",
                         "Tokens per second for reading a new prompt and for writing, by tokens of context.")
        self.theme = theme
        self.size(440 if mobile else 880, 980 if mobile else 520)
        if mobile:
            self.line(24, 522, 416, 522)
        else:
            self.line(440, 369, 440, 489)

    def size(self, width: int, height: int) -> None:
        self.lines[0] = self.lines[0].replace(f'height="{self.height}"', f'height="{height}"').replace(
            f"0 0 {self.width} {self.height}", f"0 0 {width} {height}")
        self.width, self.height = width, height

    def panel(self, x: int, y: int, title: str, subtitle: str, right: int, longest: int,
              ticks: list[tuple[int, str]], marks: list[tuple[int, str]], room: int = 0) -> None:
        self.label(x + 24, y + 104, title, 17, bold=True)
        self.label(x + 24, y + 126, subtitle, muted=True)
        self.x0, self.x1, self.y0, self.y1 = x + 62 + room, x + right, y + 446, y + 158
        self.longest, self.top = longest, ticks[-1][0]
        for value, text in ticks:
            self.line(self.x0 - room, round(self.at(0, value)[1]), self.x1, round(self.at(0, value)[1]))
            self.label(self.x0 - room - 9, self.at(0, value)[1] + 5, text, 13, muted=True, anchor="end")
        for tokens, text in marks:
            self.label(self.at(tokens, 0)[0], self.y0 + 21, text, 13, muted=True, anchor="middle")
        self.label((self.x0 + self.x1) / 2, self.y0 + 43, "Tokens of context", 13, muted=True, anchor="middle")

    def at(self, tokens: float, rate: float) -> tuple[float, float]:
        return (self.x0 + (self.x1 - self.x0) * tokens / self.longest,
                self.y0 - (self.y0 - self.y1) * rate / self.top)

    def curve(self, points: list[tuple[int, float]], color: str) -> None:
        places = [self.at(*point) for point in points]
        path = " L".join(f"{x:.1f} {y:.1f}" for x, y in places)
        self.lines.append(f'<path d="M{path}" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                          'stroke-linecap="round" fill="none"/>')
        for x, y in places:
            self.lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" '
                              f'stroke="{self.c.paper}" stroke-width="2"/>')

    def reading(self, points: list[tuple[int, float]]) -> None:
        self.panel(0, 0, "Reading a new prompt, tokens per second", "One chat  \u00b7  Two runs at each length", 404,
                   points[-1][0], [(0, "0"), (4000, "4K"), (8000, "8K"), (12000, "12K")],
                   [(n, f"{round(n / 1000)}K") for n, _ in points if n not in (16384, 94208)])
        self.curve(points, CURVES["Code"][self.theme == "dark"])
        for tokens, rate in points:
            x, y = self.at(tokens, rate)
            if tokens == 1024:
                self.label(x + 11, y + 5, f"{rate:,.0f}", bold=True)
            elif tokens == 127642:
                self.label(x + 7, y - 7, f"{rate:,.0f}", bold=True)
            elif tokens not in (16384, 94208):
                self.label(x, y - 12, f"{rate:,.0f}", bold=True, anchor="middle")

    def writing(self, lengths: list[int], series: dict[str, list[float]]) -> None:
        x, y = (0, 450) if self.mobile else (440, 0)
        self.panel(x, y, "Writing, tokens per second", "One chat  \u00b7  Temperature 0  \u00b7  Two questions a point", 304,
                   lengths[-1], [(0, "0"), (200, "200"), (400, "400"), (600, "600")],
                   [(n, f"{round(n / 1000)}K") for n in lengths], room=40)
        for name, rates in series.items():
            self.curve(list(zip(lengths, rates)), CURVES[name][self.theme == "dark"])
            left, top = self.at(lengths[0], rates[0])
            self.label(left - 9, top + 5, f"{rates[0]:.0f}", bold=True, anchor="end")
        below = 0.0
        for name, rates in sorted(series.items(), key=lambda item: -item[1][-1]):
            right, level = self.at(lengths[-1], rates[-1])
            below = max(level - 3, below + 16)
            self.lines.append(f'<path d="M{right + 6:.1f} {level:.1f} L{right + 14:.1f} {below:.1f}" '
                              f'stroke="{CURVES[name][self.theme == "dark"]}" fill="none"/>')
            self.label(right + 18, below + 5, f"{rates[-1]:.0f}", bold=True)
            self.label(right + 47, below + 5, name)


def number(text: str) -> float:
    return float(text.replace(",", ""))


def main() -> None:
    greedy = [line for line in rows("One chat") if line[1] == "0"]
    lengths = [int(number(line[0])) for line in greedy]
    kinds = {name: [number(line[column]) for line in greedy]
             for name, column in (("Code", 4), ("Law", 3), ("Reasoning", 5), ("Prose", 2))}
    fresh = [(int(number(n)), number(rate)) for n, repeats, _, rate in rows("Reading a new prompt") if repeats == "2"]
    if len(greedy) != 4 or len(fresh) != 7:
        raise ValueError("Missing measurements by context in README.md")
    for theme in THEMES:
        for mobile in (False, True):
            context = Context(theme, mobile)
            context.reading(fresh)
            context.writing(lengths, kinds)
            context.save("context", theme)
    write = [(n, code, law) for n, t, _, law, code, _ in rows("One chat") if t == "0"]
    cold = [(n, delay) for n, _, delay, _ in rows("Reading a new prompt")
            if n in {"1,024", "61,440", "128,000", "251,893", "420,387"}]
    combined = {(n, k): rate for n, k, _, repeats, _, rate in rows("Several chats") if repeats == "2"}
    chats = [(f"{k} chat" + ("s" if k > 1 else ""), combined["1,024", str(k)], combined["127,642", str(k)])
             for k in range(1, 5)]
    follow = TEXT.split("### Continuing a chat\n")[1].split("\n##")[0]
    a, b, c, d = re.findall(r"\b(\d+\.\d+) seconds", follow)
    if len(write) != 4 or len(cold) != 5:
        raise ValueError("Missing measurements in README.md")
    for theme, colors in THEMES.items():
        for mobile in (False, True):
            speed = Chart(colors, mobile, "Inkling 2 Small  /  One chat",
                          "Writing speed by opening length and wait for the answer to start on new legal text.")
            speed.paired("Writing speed in tokens per second", "Opening tokens  ·  Two questions at temperature 0",
                         "Code", "Legal text", write)
            speed.single("Time to the first token", "New prompt from Title 28 of the U.S. Code", "Prompt tokens  /  Seconds",
                         cold, "Three runs at 128,000 tokens and two at each other length.")
            speed.save("speed", theme)
        more = Chart(colors, False, "Inkling 2 Small  /  Returning to a chat",
                     "Combined writing speed on legal text and the wait for a follow-up answer.")
        more.paired("Combined tokens per second", "Legal text  ·  Temperature 0  ·  Two runs per group",
                    "1,024 tokens each", "127,642 tokens each", chats)
        more.single("Time to the first token", "Follow-ups in a chat that opened at 128,000 tokens",
                    "Added tokens  /  Seconds",
                    [("877", a), ("4,181", b), ("877 on cards", c), ("877 restored", d)],
                    "Top pair, three trials each. Bottom pair, two chats writing, one trial.")
        more.save("chats", theme)


if __name__ == "__main__":
    main()
