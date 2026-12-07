"""Step 2/2: build the cleaned mirror + data yaml.

Usage
-----
    python scripts/02_build_clean.py
    python scripts/02_build_clean.py --src D:/doubao/PCB-IND_v4/YOLO --overwrite
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcbdefect.data import clean_dataset  # noqa: E402
from pcbdefect.data.clean import write_data_yaml  # noqa: E402

DEFAULT_SRC = Path(r"D:\doubao\PCB-IND_v4\YOLO")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=ROOT / "data" / "clean")
    ap.add_argument("--yaml", type=Path, default=ROOT / "data" / "pcb_ind.yaml")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not (args.src / "labels").is_dir():
        print(f"[error] not a YOLO dataset root: {args.src}", file=sys.stderr)
        return 2

    print(f"[clean] {args.src} -> {args.dst}")
    rep = clean_dataset(args.src, args.dst, overwrite=args.overwrite)
    report_md = ROOT / "reports" / "fix_report.md"
    report_md.parent.mkdir(parents=True, exist_ok=True)
    report_md.write_text(rep.to_markdown(), encoding="utf-8")

    y = write_data_yaml(args.dst, args.yaml)

    print(f"  images kept : {dict(rep.images_per_split)}")
    print(f"  boxes kept  : {dict(rep.kept_boxes)}")
    print(f"  dropped     : {dict(rep.dropped) or 'none'}")
    print(f"  clamped     : {rep.clamped}")
    print(f"  empty label : {dict(rep.empty_after_clean)}")
    print(f"[ok] {report_md}")
    print(f"[ok] {y}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
