"""把 reports/technical_report.md 导出成一份好读的 PDF（A4，自动分页）。

依赖 base python 的 markdown + pymupdf（不是 yolo 环境里的包）。
用法：python scripts/23_export_report_pdf.py [--md reports/technical_report.md] [--out reports/technical_report.pdf]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CSS = """
body { font-family: sans-serif; font-size: 9.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 17pt; margin: 4pt 0 8pt 0; color: #0b3d91; }
h2 { font-size: 13pt; margin: 14pt 0 5pt 0; color: #0b3d91; border-bottom: 1px solid #c9d4e6; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 10pt 0 4pt 0; color: #123; }
h4 { font-size: 10pt; margin: 8pt 0 3pt 0; }
p { margin: 3pt 0; }
li { margin: 1pt 0; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 8pt; width: 100%; }
th { background: #eef2f8; border: 0.6pt solid #9fb3cc; padding: 2.5pt 3pt; text-align: left; }
td { border: 0.6pt solid #b9c6d8; padding: 2.5pt 3pt; }
code { font-family: monospace; font-size: 8.2pt; background: #f3f5f8; padding: 0 2pt; }
pre { font-family: monospace; font-size: 8pt; background: #f6f8fa; padding: 4pt; border-left: 2pt solid #8aa4c8; white-space: pre-wrap; }
blockquote { margin: 3pt 0 3pt 6pt; padding-left: 6pt; border-left: 2pt solid #8aa4c8; color: #333; }
hr { border: none; border-top: 0.6pt solid #ccc; margin: 8pt 0; }
img { max-width: 100%; }
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="reports/technical_report.md")
    ap.add_argument("--out", default="reports/technical_report.pdf")
    args = ap.parse_args()

    import markdown
    import pymupdf

    md = (ROOT / args.md).read_text(encoding="utf-8")
    # 图片 src 改为相对仓库根（archive 根）的路径，否则 Story 找不到图、只能渲染成 [image]
    md = md.replace("](../figures/", "](figures/")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists", "nl2br"])
    html = f"<html><body>{body}</body></html>"

    archive = pymupdf.Archive(str(ROOT))
    story = pymupdf.Story(html=html, user_css=CSS, archive=archive)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = pymupdf.DocumentWriter(str(out))
    page_rect = pymupdf.paper_rect("a4")
    where = page_rect + (40, 40, -40, -46)
    more = 1
    pages = 0
    while more:
        dev = writer.begin_page(page_rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages += 1
    writer.close()
    print(f"wrote {out} ({pages} pages, {out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
