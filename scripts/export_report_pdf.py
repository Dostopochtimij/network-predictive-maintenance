"""Export docs/report.md to docs/report.pdf (simple text PDF via matplotlib pages)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "report.md"
OUT = ROOT / "docs" / "report.pdf"


def chunk_lines(lines: list[str], n: int = 42) -> list[list[str]]:
    pages = []
    buf: list[str] = []
    for line in lines:
        # wrap long lines
        while len(line) > 110:
            buf.append(line[:110])
            line = line[110:]
            if len(buf) >= n:
                pages.append(buf)
                buf = []
        buf.append(line)
        if len(buf) >= n:
            pages.append(buf)
            buf = []
    if buf:
        pages.append(buf)
    return pages


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    lines = text.splitlines()
    pages = chunk_lines(lines, n=40)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        for i, page_lines in enumerate(pages, start=1):
            fig = plt.figure(figsize=(8.27, 11.69))  # A4
            fig.clf()
            ax = fig.add_axes([0.06, 0.05, 0.88, 0.9])
            ax.axis("off")
            content = "\n".join(page_lines)
            ax.text(0, 1, content, va="top", ha="left", family="DejaVu Sans", fontsize=9, wrap=False)
            ax.set_title(f"PdM Report — page {i}/{len(pages)}", fontsize=10, loc="right", color="#555")
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", OUT, "pages=", len(pages))


if __name__ == "__main__":
    main()
