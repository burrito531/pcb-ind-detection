"""Sanity-check one experiment config without spending a full run.

Two things go wrong silently in this project and both waste a night:

1. ``extends:`` merges to something other than what you think (wrong batch,
   wrong imgsz, wrong data path).
2. ultralytics quietly overrides your learning rate. With ``optimizer: auto``
   it *logs* "ignoring 'lr0=...'" and substitutes its own (for nc=8 that is
   AdamW lr=8.33e-4); with ``stages:`` the per-stage ``lr0`` override would then
   be swallowed too, so a freeze/unfreeze recipe silently becomes a flat run.

So: print the resolved args, run a couple of epochs on a sliver of the data with
AMP off (amp check downloads a model, which hangs on a slow link), then read the
``lr/pg*`` columns back and assert the peak matches ``lr0``.

Usage
-----
    python scripts/10_check_config.py --config e1_b_freeze_unfreeze
    python scripts/10_check_config.py --config e2_scale_960 --epochs 2
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcbdefect.train.runner import load_config, train_once  # noqa: E402

INTERESTING = ("epochs", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum", "cos_lr", "warmup_epochs", "amp")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--fraction", type=float, default=0.06)
    ap.add_argument("--run-name", default="check")
    args = ap.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg.get("train", {})
    print(f"config     : {args.config}")
    print(f"model      : {cfg.get('model')}")
    print(f"data       : {cfg.get('data')}")
    for k in INTERESTING:
        if k in train_cfg:
            print(f"  {k:<12}: {train_cfg[k]}")
    for i, stage in enumerate(cfg.get("stages") or [], start=1):
        print(f"  stage{i}     : {stage}")

    # amp off: the AMP check downloads a checkpoint and can hang for minutes
    train_once(
        cfg,
        seed=0,
        run_name=args.run_name,
        extra=dict(epochs=args.epochs, fraction=args.fraction, amp=False, workers=0, plots=False, save=False, verbose=False),
    )

    results = REPO_ROOT / "runs" / args.run_name / "results.csv"
    rows = list(csv.DictReader(results.open(encoding="utf-8")))
    cols = [c for c in rows[0] if c.startswith("lr/pg")]
    peak = max(float(r[cols[0]]) for r in rows)
    tail = min(float(r[cols[0]]) for r in rows)
    want = float(train_cfg.get("lr0", 0.0))
    print(f"\nlr/pg0 trace: {[round(float(r[cols[0]]), 7) for r in rows]}")
    print(f"peak {peak:.7f} / first {float(rows[0][cols[0]]):.7f} (warmup) / last {tail:.7f}")
    print(f"configured lr0 = {want:.7f} -> peak is {peak / want:.3f}x of it" if want else "")
    if want and not (0.5 * want <= peak <= 1.05 * want):
        print("MISMATCH: peak lr does not match lr0 -- check `optimizer:` (auto overrides lr0)")
        return 4
    print("OK: the run really used the configured lr0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
