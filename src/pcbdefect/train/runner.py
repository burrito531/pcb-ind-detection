"""Config-driven training driver.

One experiment = one YAML file in ``configs/``. Everything that is not the
independent variable lives in ``configs/base.yaml`` and is inherited, so a diff
between two experiment files is exactly the claim being tested.

Usage is through ``scripts/run.py``; this module holds the mechanics:

* recursive ``extends:`` merge, so no hyper-parameter is copy-pasted;
* optional two-stage training (``stages:``) for freeze-then-unfreeze recipes;
* optional layer-wise learning rate for the backbone;
* multi-seed execution with mean/std aggregation.

Why multi-seed at all: on a 478-image validation split, a single-run mAP moves
by more than a point just from data-order and augmentation RNG. Any comparison
without a spread is a coin flip dressed as a result.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
REPORT_DIR = ROOT / "reports"
RUN_DIR = ROOT / "runs"

METRIC_KEYS = {
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50_95",
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; ``override`` wins on leaves, lists are replaced whole."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml``, resolving ``extends:`` chains.

    The child's own ``extends`` key is dropped from the result so callers never
    have to think about inheritance order.
    """
    path = Path(name)
    if not path.is_absolute():
        path = CONFIG_DIR / (name if name.endswith((".yaml", ".yml")) else f"{name}.yaml")
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(load_config(str(path.parent / parent)), raw)


def _abs(path_like: str) -> str:
    """Resolve repo-relative paths; leave absolute paths alone."""
    p = Path(path_like)
    return str(p if p.is_absolute() else ROOT / p)


def read_last_metrics(save_dir: Path) -> dict[str, float]:
    """Pull the final epoch's validation metrics out of ``results.csv``."""
    csv_path = save_dir / "results.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"no results.csv in {save_dir}")
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty results.csv in {save_dir}")
    last = {k.strip(): v for k, v in rows[-1].items()}
    out: dict[str, float] = {}
    for raw_key, short in METRIC_KEYS.items():
        value = last.get(raw_key)
        if value not in (None, ""):
            out[short] = float(value)
    out["epochs_run"] = float(len(rows))
    return out


def _make_layerwise_trainer(divisor: float, backbone_layers: int):
    """Trainer whose backbone layers get ``lr / divisor``.

    Ultralytics builds three decay-class parameter groups but assigns a single
    lr to all of them. Real fine-tuning recipes lower the backbone lr because
    COCO features are worth keeping while the head is still random. We let the
    parent build the optimizer (so 'auto' optimizer selection keeps working),
    then split each group into backbone / head and scale the backbone lr.

    This survives the cosine schedule because ``LambdaLR`` snapshots
    ``group['initial_lr']`` per group -- that snapshot is taken when the
    scheduler is constructed, which happens *after* we return.
    """
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class _LayerwiseTrainer(DetectionTrainer):
        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            optimizer = super().build_optimizer(
                model=model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations
            )
            is_backbone: dict[int, bool] = {}
            for module_name, module in unwrap_model(model).named_modules():
                for param_name, param in module.named_parameters(recurse=False):
                    fullname = f"{module_name}.{param_name}" if module_name else param_name
                    parts = fullname.split(".")
                    idx = int(parts[1]) if len(parts) > 2 and parts[1].isdigit() else None
                    is_backbone[id(param)] = idx is not None and idx < backbone_layers

            new_groups = []
            for group in optimizer.param_groups:
                params = list(group["params"])
                backbone = [p for p in params if is_backbone.get(id(p))]
                head = [p for p in params if not is_backbone.get(id(p))]
                hyper = {k: v for k, v in group.items() if k not in {"params", "lr", "initial_lr"}}
                if backbone:
                    new_groups.append({"params": backbone, "lr": lr / divisor, **hyper})
                if head:
                    new_groups.append({"params": head, "lr": lr, **hyper})
            for group in new_groups:
                group.pop("initial_lr", None)
            optimizer.param_groups = new_groups
            return optimizer

    return _LayerwiseTrainer


def train_once(
    cfg: dict[str, Any],
    *,
    seed: int,
    run_name: str,
    weights: str | None = None,
    overrides: dict[str, Any] | None = None,
    layerwise: bool = False,
    extra: dict[str, Any] | None = None,
):
    """Run one training job and return the trained ``YOLO`` instance."""
    from ultralytics import YOLO

    train_args = dict(cfg.get("train", {}))
    if overrides:
        train_args.update(overrides)

    train_args.update(
        {
            "data": _abs(cfg["data"]),
            "project": str(RUN_DIR),
            "name": run_name,
            "seed": seed,
            "exist_ok": False,
            "verbose": True,
        }
    )
    if extra:
        train_args.update(extra)

    model = YOLO(weights or _abs(cfg["model"]))

    trainer_cls = None
    if layerwise:
        divisor = float(cfg.get("layerwise_lr", {}).get("divisor", 10.0))
        trainer_cls = _make_layerwise_trainer(divisor, backbone_layers=int(cfg.get("backbone_layers", 11)))

    cw = cfg.get("class_weight") or {}
    if cw.get("mode"):
        # E4b: class-frequency rebalancing of the classification loss only.
        from .loss import class_frequencies, inverse_sqrt_weights, make_weighted_trainer

        if layerwise:
            raise ValueError("class_weight and layerwise_lr are separate arms; enable only one per experiment")
        mode = str(cw["mode"])
        if mode != "inv_sqrt":
            raise ValueError(f"unsupported class_weight.mode={mode!r} (only 'inv_sqrt')")
        counts = class_frequencies(_abs(cw.get("labels", "data/clean/labels/train")), int(cw.get("nc", 8)))
        weights = inverse_sqrt_weights(counts)
        print(f"[class_weight] counts={counts.astype(int).tolist()}")
        print(f"[class_weight] weights={[round(float(w), 4) for w in weights]}")
        trainer_cls = make_weighted_trainer(weights)

    model.train(trainer=trainer_cls, **train_args)
    return model


def run_experiment(
    name: str,
    *,
    seeds: list[int] | None = None,
    epochs: int | None = None,
    fraction: float | None = None,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Train every seed of one experiment and write per-seed metrics.

    ``quick`` shrinks the run (few epochs, few images) so the plumbing can be
    tested on a laptop without burning GPU hours.
    """
    cfg = load_config(name)
    exp = cfg.get("exp", name)
    seeds = seeds or list(cfg.get("seeds", [0, 1, 2]))
    layerwise = "layerwise_lr" in cfg
    stages = cfg.get("stages")

    if quick:
        epochs = epochs or 2
        fraction = fraction if fraction is not None else 0.08
        seeds = seeds[:1]
        if stages:
            # Keep the two-stage shape but shrink both stages, so the plumbing
            # (checkpoint hand-off between stages) is still exercised.
            stages = [dict(stage, epochs=epochs) for stage in stages]

    rows = []
    for seed in seeds:
        run_name = f"{name}_s{seed}"
        if stages:
            weights = None
            overrides: dict[str, Any] = {}
            for stage_no, stage in enumerate(stages, start=1):
                overrides.update(stage)
                model = train_once(
                    cfg,
                    seed=seed,
                    run_name=f"{run_name}_stage{stage_no}",
                    weights=weights,
                    overrides=overrides,
                    layerwise=layerwise,
                    extra={"fraction": fraction} if fraction else None,
                )
                weights = str(Path(model.trainer.save_dir) / "weights" / "best.pt")
                save_dir = Path(model.trainer.save_dir)
        else:
            overrides = {}
            if epochs is not None:
                overrides["epochs"] = epochs
            model = train_once(
                cfg,
                seed=seed,
                run_name=run_name,
                overrides=overrides,
                layerwise=layerwise,
                extra={"fraction": fraction} if fraction else None,
            )
            save_dir = Path(model.trainer.save_dir)

        metrics = read_last_metrics(save_dir)
        row = {"exp": exp, "config": name, "seed": seed, "save_dir": str(save_dir), **metrics}
        rows.append(row)
        print(f"[{exp}] seed={seed} " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        # Persist after every seed, not once at the end: an overnight run that
        # gets killed (user needs the GPU, thermal shutdown, power loss) must
        # still leave the finished seeds on disk with their spread intact.
        _write_report(exp, name, [row])

    return rows


def _write_report(exp: str, config_name: str, rows: list[dict[str, Any]]) -> None:
    """Upsert per-seed rows, then write the mean +/- std summary.

    Seeds are merged rather than overwritten because a 10-hour experiment is
    routinely split across sessions: run seeds 0 tonight, 1 and 2 tomorrow, and
    the spread must still be computed over all three. Overwriting would leave a
    report that silently claims n=1.
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / f"{config_name}.csv"

    merged: dict[int, dict[str, Any]] = {}
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for old in csv.DictReader(handle):
                if old.get("exp") == exp and old.get("config") == config_name:
                    merged[int(float(old["seed"]))] = old
    for row in rows:
        merged[int(row["seed"])] = {k: (str(v) if not isinstance(v, str) else v) for k, v in row.items()}
    all_rows = [merged[key] for key in sorted(merged)]

    fieldnames = sorted({key for row in all_rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary: dict[str, Any] = {"exp": exp, "config": config_name, "n_seeds": len(all_rows)}
    for key in ("mAP50", "mAP50_95", "precision", "recall"):
        values = [float(row[key]) for row in all_rows if row.get(key) not in (None, "")]
        if values:
            summary[key] = statistics.mean(values)
            summary[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0

    json_path = REPORT_DIR / f"{config_name}.json"
    json_path.write_text(
        json.dumps({"summary": summary, "runs": all_rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[{exp}] mAP50 {summary.get('mAP50', float('nan')):.4f} "
        f"+/- {summary.get('mAP50_std', 0.0):.4f} over {len(all_rows)} seed(s) -> {csv_path}"
    )
