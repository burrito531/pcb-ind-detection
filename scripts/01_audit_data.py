"""Step 1/2: audit the PCB-IND release. Read-only.

Usage
-----
    python scripts/01_audit_data.py
    python scripts/01_audit_data.py --root D:/doubao/PCB-IND_v4/YOLO
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcbdefect.data import audit_dataset  # noqa: E402
from pcbdefect.data.audit import render_markdown, write_reports  # noqa: E402

DEFAULT_ROOT = Path(r"D:\doubao\PCB-IND_v4\YOLO")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    args = ap.parse_args()

    if not (args.root / "labels").is_dir():
        print(f"[error] not a YOLO dataset root: {args.root}", file=sys.stderr)
        return 2

    print(f"[audit] {args.root}")
    rep = audit_dataset(args.root)
    note = (f"> 源数据：PCB-IND v4（Fujian Fuqiang Delicate Circuit Plate AOI 产线）\n"
            f"> 引用：Scientific Data 论文 + Zenodo DOI 10.5281/zenodo.18000850，CC BY 4.0\n"
            f"> 本报告由 `scripts/01_audit_data.py` 自动生成，只读，不修改源数据。")
    md, js = write_reports(rep, args.out, note)

    print(f"  images : {sum(rep.split_images.values())}")
    print(f"  boxes  : {rep.total_boxes}")
    print(f"  empty  : {len(rep.empty_labels)}")
    print(f"  dup    : {rep.duplicate_images_across_splits} cross-split")
    print(f"  issues : {dict(rep.issue_kinds) or 'none'}")
    for i in rep.issues:
        print(f"    - {i.path}:{i.line} {i.kind} :: {i.detail}")
    print(f"[ok] {md}")
    print(f"[ok] {js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
