"""Measure the real cost of one training epoch for the candidate models.

Schedule decisions on a 6 GB laptop GPU have to come from measurement, not from
a FLOPs ratio: wall-clock time is dominated by data loading, validation and
thermal throttling as much as by the forward pass. One epoch per candidate is
cheap enough to afford and accurate enough to plan with.

    python scripts/04_time_epoch.py

Writes reports/timing.json with seconds-per-epoch and the derived full-run
estimates that the experiment plan uses.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

CANDIDATES = [
    ("yolo11n", "yolo11n.pt", 640, 8),
    ("yolo11s", "yolo11s.pt", 640, 8),
]


def time_one_epoch(name: str, weights: str, imgsz: int, batch: int) -> dict:
    from ultralytics import YOLO

    from pcbdefect.train.runner import load_config

    # Use the real augmentation/hyper-parameters from base.yaml: timing with
    # stock defaults would measure a different job than the one we will run.
    args = dict(load_config("base")["train"])
    run_name = f"time_{name}_{imgsz}"
    started = time.perf_counter()
    model = YOLO(weights)
    model.train(
        data=str(REPO_ROOT / "data" / "pcb_ind.yaml"),
        epochs=1,
        imgsz=imgsz,
        batch=batch,
        workers=4,
        project=str(REPO_ROOT / "runs" / "timing"),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=0,
        **{k: v for k, v in args.items() if k not in {"epochs", "imgsz", "batch", "workers"}},
    )
    wall = time.perf_counter() - started
    results = Path(model.trainer.save_dir) / "results.csv"
    rows = list(csv.DictReader(results.open(encoding="utf-8")))
    logged = float(rows[-1]["time"])
    return {"model": name, "imgsz": imgsz, "batch": batch, "epoch_s": round(logged, 1), "wall_s": round(wall, 1)}


def main() -> int:
    out = []
    for name, weights, imgsz, batch in CANDIDATES:
        print(f"timing {name} @{imgsz} batch={batch} ...", flush=True)
        entry = time_one_epoch(name, weights, imgsz, batch)
        print(f"  {entry['epoch_s']}s per epoch (wall {entry['wall_s']}s)", flush=True)
        out.append(entry)

    fastest = min(x["epoch_s"] for x in out)
    summary = {
        "measured": out,
        "estimates": {
            "note": "seconds are per epoch including validation on the 478-image val split",
            "e0_100ep_x3seeds_h": round(next(x["epoch_s"] for x in out if x["model"] == "yolo11s") * 100 * 3 / 3600, 1),
            "e0_60ep_x3seeds_h": round(next(x["epoch_s"] for x in out if x["model"] == "yolo11s") * 60 * 3 / 3600, 1),
            "ablation_60ep_x1seed_h": round(fastest * 60 / 3600, 1),
        },
    }
    path = REPO_ROOT / "reports" / "timing.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["estimates"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
