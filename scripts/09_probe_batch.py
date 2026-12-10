"""Probe whether a (imgsz, batch) pair fits in the laptop's 6 GB before committing hours.

The E2 experiment varies ``imgsz`` 320 / 640 / 960, and at constant batch the
activation memory scales with ``imgsz**2`` -- 960 needs ~2.25x the memory of 640.
Rather than guess, run one *real* training step with the real config (so the
target assigner and loss are in the memory profile, which is where the earlier
CUDA OOM actually happened) on a small fraction of the split, then read
``torch.cuda.max_memory_allocated``.

A CLI-only probe that just builds the model and runs a forward pass would
underestimate: the assigner allocates ``nc*n_anchors`` tensors per image, and
that is not visible from a forward pass alone.

Usage
-----
    python scripts/09_probe_batch.py --config e2_scale_960 --batch 4
    python scripts/09_probe_batch.py --config e2_scale_960 --batch 8 --imgsz 960
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcbdefect.train.runner import load_config, train_once  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment name, e.g. e2_scale_960")
    ap.add_argument("--batch", type=int, default=None, help="override batch")
    ap.add_argument("--imgsz", type=int, default=None, help="override imgsz")
    ap.add_argument("--fraction", type=float, default=0.02, help="share of the train split to touch")
    args = ap.parse_args()

    import torch

    cfg = load_config(args.config)
    train_cfg = dict(cfg.get("train", {}))
    if args.batch is not None:
        train_cfg["batch"] = args.batch
    if args.imgsz is not None:
        train_cfg["imgsz"] = args.imgsz
    cfg["train"] = train_cfg

    imgsz, batch = train_cfg.get("imgsz"), train_cfg.get("batch")
    print(f"probe: model={cfg.get('model')} imgsz={imgsz} batch={batch} fraction={args.fraction}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3

    try:
        train_once(
            cfg,
            seed=0,
            run_name=f"probe_{cfg.get('exp', args.config).replace('/', '_')}_{imgsz}_b{batch}",
            extra={
                "epochs": 1,
                "fraction": args.fraction,
                "val": False,
                "plots": False,
                "workers": 0,
                "cache": False,
                "save": False,
                "verbose": False,
                "exist_ok": True,
            },
        )
    except Exception as exc:  # OOM or anything else -- report, do not crash the shell
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"FAILED after {peak:.2f} GB peak of {total:.2f} GB")
        print(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
        traceback.print_exc(limit=2)
        return 3

    peak = torch.cuda.max_memory_allocated() / 1024**3
    headroom = total - peak
    verdict = "ok" if headroom > 1.0 else ("tight" if headroom > 0.4 else "NO")
    print(f"peak {peak:.2f} GB of {total:.2f} GB -> headroom {headroom:.2f} GB [{verdict}]")
    return 0 if verdict != "NO" else 4


if __name__ == "__main__":
    raise SystemExit(main())
