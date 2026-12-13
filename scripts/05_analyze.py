"""Analyse a checkpoint: per-class AP, per-size AP, confusions, operating curve.

    # while a run is still training, look at its latest weights
    python scripts/05_analyze.py --run runs/e0_baseline_s_s0

    # or point straight at a checkpoint
    python scripts/05_analyze.py --weights runs/e0_baseline_s_s0/weights/best.pt --split test

    # plumbing check on a handful of images without touching the GPU
    python scripts/05_analyze.py --weights yolo11n.pt --max-images 8 --device cpu

Writes reports/analysis_<run>.md and .json, and prints the numbers that matter
to the terminal so a long night's runs can be triaged at a glance.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_DATA = REPO_ROOT / "data" / "pcb_ind.yaml"


def _best_from_csv(run_dir: Path) -> dict | None:
    """Best and final epoch metrics from the training log, if present."""
    path = run_dir / "results.csv"
    if not path.exists():
        return None
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        return None
    k50, k95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"
    best = max(rows, key=lambda r: float(r[k50]))
    last = rows[-1]
    return dict(
        best50=float(best[k50]),
        best50_95=float(best[k95]),
        best_epoch=int(best["epoch"]),
        last50=float(last[k50]),
        last50_95=float(last[k95]),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="run directory; uses weights/best.pt (falls back to last.pt)")
    ap.add_argument("--weights", help="explicit checkpoint path")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="'0' for GPU, 'cpu' to stay off the GPU during training")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--error-conf", type=float, default=0.25, help="operating point for the confusion/FP tables")
    ap.add_argument("--n-boot", type=int, default=1000, help="image-level bootstrap replicates for the per-class CIs (0 = off)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.weights:
        weights = Path(args.weights)
        run_dir = weights.parent.parent
    elif args.run:
        run_dir = Path(args.run)
        # 允许只写实验名（e0_baseline_s_s0），不必带 runs/ 前缀，
        # 也可传绝对路径；找不到时报错而不是静默用相对路径继续。
        if not run_dir.is_absolute() and not run_dir.exists() and (REPO_ROOT / "runs" / run_dir).exists():
            run_dir = REPO_ROOT / "runs" / run_dir
        candidates = [run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"]
        weights = next((c for c in candidates if c.exists()), None)
        if weights is None:
            print(f"no weights under {run_dir / 'weights'}", file=sys.stderr)
            return 2
    else:
        ap.error("pass either --run or --weights")

    from pcbdefect.eval.analyze import analyze, collect, write_report

    print(f"weights : {weights}")
    print(f"split   : {args.split}  imgsz {args.imgsz}  device {args.device}")
    preds, gts, paths = collect(
        weights,
        args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        max_images=args.max_images,
    )
    print(f"images  : {len(paths)}   gt boxes: {sum(len(g['cls']) for g in gts)}")

    result = analyze(preds, gts, error_conf=args.error_conf, n_boot=args.n_boot)

    extra = ""
    logged = _best_from_csv(run_dir) if weights.parent.name == "weights" else None
    if logged:
        extra = (
            f"训练日志：最佳 mAP50 {logged['best50']:.4f}（ep{logged['best_epoch']}）、"
            f"最佳 mAP50-95 {logged['best50_95']:.4f}，末轮 {logged['last50']:.4f} / {logged['last50_95']:.4f}。"
            f"本报告 {result['overall']['map50']:.4f} / {result['overall']['map50_95']:.4f}。"
            "差异有两个来源：一是匹配规则，本仓库要求一对一匹配（一个真值只能被一个预测认领），"
            "ultralytics 允许重复认领，所以这里通常略低；二是 best.pt 按 "
            "fitness=0.1·mAP50+0.9·mAP50-95 选出来的，它未必是 mAP50 最高的那个 epoch。"
            "看趋势不看绝对值。"
        )

    out = Path(args.out) if args.out else REPO_ROOT / "reports" / f"analysis_{run_dir.name}_{args.split}.md"
    write_report(result, out, f"分析报告 · {run_dir.name} · {args.split}", extra_md=extra)

    o = result["overall"]
    print(f"\nmAP50 {o['map50']:.4f}   mAP50-95 {o['map50_95']:.4f}   preds {o['n_pred']}  gt {o['n_gt']}")
    print("per-class AP50:")
    for r in sorted(result["per_class"], key=lambda x: x["ap50"]):
        print(f"  {r['cls']:>2} {r['ap50']:.3f}  n_gt={r['n_gt']:>4}  R={r['recall']:.3f} P={r['precision']:.3f}")
    print("by size AP50:")
    for label, v in result["by_size"].items():
        shown = "—" if v["map50"] is None else f"{v['map50']:.3f}"
        print(f"  {label:<16} {shown}   n_gt={v['n_gt']}")
    t = result["typology"]
    print(f"FP typology: background {t['background']} / localization {t['localization']} / class {t['class_confusion']}")
    print(f"\nwrote {out} (+ .json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
