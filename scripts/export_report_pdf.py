"""Export docs/report.md to docs/report.pdf: Markdown -> styled HTML -> PDF (headless Microsoft Edge / Chrome)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BUILD = DOCS / "_build"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]

REPORT_CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
body { font-family: 'Segoe UI', 'IBM Plex Sans', Arial, sans-serif; font-size: 10.6pt; line-height: 1.42; color: #1b1d29; }
h1 { font-size: 16pt; color: #102a43; margin: 0 0 6pt; line-height: 1.2; }
h2 { font-size: 13pt; color: #208feb; border-bottom: 1.5px solid #208feb; padding-bottom: 2pt; margin: 14pt 0 6pt; }
h3 { font-size: 10.8pt; color: #102a43; margin: 10pt 0 4pt; }
p { margin: 3pt 0 5pt; text-align: justify; }
ul, ol { margin: 2pt 0 5pt; padding-left: 17pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 8pt; font-size: 8.9pt; page-break-inside: avoid; }
th { background: #e7e9f1; color: #102a43; font-weight: 600; }
th, td { border: 0.6pt solid #c3c8d9; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
tr:nth-child(even) td { background: #f7f8fb; }
td:first-child { white-space: nowrap; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.4pt; background: #f0f2f7; padding: 0 2pt; border-radius: 2pt; }
img { display: block; max-width: 100%; max-height: 105mm; margin: 6pt auto 2pt; }
p:has(> img) { page-break-inside: avoid; margin: 0; }
em { color: #52606d; }
p > em:only-child { display: block; text-align: center; font-size: 8.3pt; margin-bottom: 6pt; }
hr { border: none; border-top: 1px solid #c3c8d9; margin: 8pt 0; }
"""


def find_browser() -> str:
    for candidate in BROWSERS:
        if os.path.isabs(candidate) and Path(candidate).exists():
            return candidate
        if not os.path.isabs(candidate) and shutil.which(candidate):
            return shutil.which(candidate)
    raise FileNotFoundError("Microsoft Edge / Chrome not found for headless PDF printing")


def html_to_pdf(html_path: Path, pdf_path: Path) -> int:
    """Print an HTML file to PDF with a headless Chromium browser and return the page count."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            find_browser(),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    return len(PdfReader(str(pdf_path)).pages)


def render_markdown(md_path: Path, title: str, css: str) -> str:
    body = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables", "sane_lists"])
    base = md_path.parent.resolve().as_uri() + "/"
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><base href="{base}"><title>{title}</title>
<style>{css}</style></head><body>{body}</body></html>"""


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    html = BUILD / "report.html"
    html.write_text(render_markdown(DOCS / "report.md", "Отчёт ИА: Predictive Maintenance", REPORT_CSS), encoding="utf-8")
    pages = html_to_pdf(html, DOCS / "report.pdf")
    print(f"wrote {DOCS / 'report.pdf'} ({pages} pages)")
    if pages > 15:
        raise SystemExit(f"report has {pages} pages, the limit is 15")


if __name__ == "__main__":
    main()

