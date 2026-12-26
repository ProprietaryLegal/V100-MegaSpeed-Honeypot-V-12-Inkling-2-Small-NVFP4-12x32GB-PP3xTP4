#!/usr/bin/python3 -I
"""extract_usc.py IN.htm OUT.txt: the plain text of one United States Code title as the Government Publishing
Office publishes it (govinfo, USCODE-<year>-title<N>.htm). Drops tags, comments, the head and scripts; one line per
block element; runs of blanks become one blank. Nothing is added to the text. Refuses to overwrite OUT.txt."""
import html.parser
import re
import sys

BLOCK = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "br", "li", "title"}
SKIP = {"head", "script", "style"}


class Text(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP:
            self.skip += 1
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP:
            self.skip -= 1
        elif tag in BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip == 0:
            self.parts.append(data)


def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    p = Text()
    p.feed(open(src, encoding="utf-8").read())
    p.close()
    if p.skip != 0:
        raise SystemExit("unbalanced head/script/style element")
    lines = [re.sub(r"[ \t\r\f\v ]+", " ", ln).strip() for ln in "".join(p.parts).split("\n")]
    text = "\n".join(ln for ln in lines if ln) + "\n"
    with open(dst, "x", encoding="utf-8") as f:
        f.write(text)
    print(f"{len(text)} characters, {text.count(chr(10))} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
