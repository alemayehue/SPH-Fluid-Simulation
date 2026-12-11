"""Build report/report.pdf and slides/slides.pdf using Microsoft Edge's print-to-PDF.

Needs: pip install markdown
Usage (from the project folder): python scripts/build_docs.py
"""
import subprocess
import tempfile
import time
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

REPORT_STYLE = """
@page { size: letter; margin: 0.85in; }
body { font-family: Cambria, Georgia, serif; font-size: 11pt; line-height: 1.4; color: #191919; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; break-after: avoid; }
img { display: block; width: 72%; margin: 6pt auto; }
p:has(img) { break-after: avoid; margin: 0; }
table { border-collapse: collapse; width: 100%; font-size: 10pt; margin: 6pt 0 10pt; break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 4pt 7pt; text-align: left; vertical-align: top; }
th { background: #f2f2f2; }
code { font-family: Consolas, monospace; font-size: 9.5pt; }
li { margin-bottom: 3pt; }
"""


def print_to_pdf(html_path, pdf_path):
    pdf_path.unlink(missing_ok=True)  # so a failed print cannot leave an old PDF looking current
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                       check=True, capture_output=True, timeout=120)
        # Edge can return before its PDF is finished, so wait for the file to appear.
        for _ in range(60):
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                time.sleep(1)
                break
            time.sleep(0.5)
    if not pdf_path.exists():
        raise SystemExit(f"Edge did not create {pdf_path}")
    print("wrote", pdf_path.relative_to(ROOT))


def main():
    body = markdown.markdown((ROOT / "report/report.md").read_text(encoding="utf-8"), extensions=["tables"])
    page = ROOT / "report/report.html"
    page.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Report</title>'
                    f"<style>{REPORT_STYLE}</style><body>{body}</body></html>", encoding="utf-8")
    print_to_pdf(page, ROOT / "report/report.pdf")
    page.unlink()  # only needed to make the PDF
    print_to_pdf(ROOT / "slides/slides.html", ROOT / "slides/slides.pdf")


if __name__ == "__main__":
    main()
