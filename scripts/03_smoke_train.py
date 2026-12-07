"""Smoke test: prove the data pipeline and the training loop both work.

Runs 2 epochs on ~6% of the training split at imgsz=320.  Takes about a minute.
This is not an experiment -- it exists so that a broken label, a bad path, or a
class-count mismatch fails here instead of four hours into E0.

Usage
-----
    python scripts/03_smoke_train.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "pcb_ind.yaml"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--fraction", type=float, default=0.06)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    if not args.data.exists():
        print(f"[error] missing {args.data}; run scripts/02_build_clean.py first",
              file=sys.stderr)
        return 2

    from ultralytics import YOLO

    print(f"[smoke] {args.epochs} epoch, imgsz={args.imgsz}, fraction={args.fraction}")
    model = YOLO("yolo11n.yaml")
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        workers=2,
        project=str(ROOT / "runs" / "smoke"),
        name="pipe_check",
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=0,
    )
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, split="val", verbose=False)
    print(f"[ok] mAP@0.5={metrics.box.map50:.4f} mAP@0.5:0.95={metrics.box.map:.4f}")
    print("[ok] pipeline works; proceed to E0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
