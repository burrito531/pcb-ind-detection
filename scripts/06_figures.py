"""Draw the figures that go into the README and the technical report.

Everything is generated from files on disk (``results.csv`` and the analysis
JSON), so no retraining and no notebook state is involved:

    python scripts/06_figures.py
    python scripts/06_figures.py --exp e0_baseline_s --analysis reports/analysis_e0_baseline_s_s0_val.json

Figures land in ``figures/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = REPO_ROOT / "runs"
FIGURES = REPO_ROOT / "figures"

CLASSES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper", "copper_burr", "stain", "short", "open"]
SIZE_LABELS = ["tiny:<16px", "small:16-32", "medium:32-64", "large:>=64"]

# A Chinese-capable font, so axis labels are not boxes.
for _name in ("Microsoft YaHei", "SimHei", "DengXian"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120


def _read_csv(run_dir: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader((run_dir / "results.csv").open(encoding="utf-8")))
    if not rows:
        return {}
    keys = ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)", "metrics/recall(B)"]
    out = {"epoch": np.array([int(r["epoch"]) for r in rows])}
    for k in keys:
        out[k] = np.array([float(r[k]) for r in rows])
    return out


def fig_curves(exp: str, out: Path) -> Path | None:
    """mAP vs epoch, one thin line per seed plus the mean and the seed spread."""
    runs = sorted(p for p in RUNS.glob(f"{exp}_s*") if (p / "results.csv").exists())
    if not runs:
        print(f"  skip curves: no {exp}_s*/results.csv")
        return None
    series = [(p.name.split("_s")[-1], _read_csv(p)) for p in runs]
    series = [(n, d) for n, d in series if d]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ["metrics/mAP50(B)", "metrics/mAP50-95(B)"], ["mAP@0.5", "mAP@0.5:0.95"]):
        stacked = []
        for name, d in series:
            ax.plot(d["epoch"], d[key], lw=0.9, alpha=0.55, label=f"seed {name}")
            stacked.append(d[key])
        m = min(len(s) for s in stacked)
        arr = np.vstack([s[:m] for s in stacked])
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        ep = series[0][1]["epoch"][:m]
        ax.plot(ep, mean, lw=2.2, color="black", label=f"{len(series)} seed 均值")
        ax.fill_between(ep, mean - std, mean + std, color="black", alpha=0.12, label="±1 seed 标准差")
        best = int(ep[int(mean.argmax())])
        ax.axvline(best, ls=":", lw=1, color="tab:red")
        ax.annotate(f"均值峰值 ep{best}", (best, mean.max()), textcoords="offset points", xytext=(6, -14), color="tab:red", fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel(title)
        ax.set_title(f"{exp} · {title}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_per_class(analysis: dict, out: Path) -> Path:
    rows = sorted(analysis["per_class"], key=lambda r: r["ap50"])
    names = [CLASSES[r["cls"]] for r in rows]
    ap = [r["ap50"] for r in rows]
    n = [r["n_gt"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.barh(names, ap, color="#4c72b0")
    for b, v, cnt in zip(bars, ap, n):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}  (n={cnt})", va="center", fontsize=8)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("AP@0.5")
    ax.set_title("分类别 AP@0.5（val，括号内为该类真值框数）")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_class_bucket(analysis: dict, out: Path) -> Path:
    """Heatmap of AP50 per class per size bucket, blank where a class has no boxes."""
    matrix = analysis.get("by_size_by_class", {})
    classes = [c for c in CLASSES if c in matrix]
    data = np.full((len(classes), len(SIZE_LABELS)), np.nan)
    annot = np.empty((len(classes), len(SIZE_LABELS)), dtype=object)
    for i, c in enumerate(classes):
        for j, lab in enumerate(SIZE_LABELS):
            v = matrix[c].get(lab)
            if v is None:
                annot[i, j] = "—"
            else:
                data[i, j] = v[1]
                annot[i, j] = f"{v[0]}/{v[1]:.2f}"

    fig, ax = plt.subplots(figsize=(8, 4.6))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#f0f0f0")
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(classes)):
        for j in range(len(SIZE_LABELS)):
            ax.text(j, i, annot[i, j], ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(SIZE_LABELS)), SIZE_LABELS)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_title("类别 × 尺寸桶：框数 / AP@0.5（空白=该桶没有该类框）")
    fig.colorbar(im, ax=ax, label="AP@0.5", shrink=0.85)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_operating(analysis: dict, out: Path) -> Path:
    curve = analysis["operating_curve"]
    tau = [c["tau"] for c in curve]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for key, label, style in [
        ("false_call_rate", "误报率（无缺陷 patch 报警）", "-o"),
        ("escape_rate", "漏报率（有缺陷 patch 不报警）", "-s"),
        ("recall_defect_patch", "缺陷 patch 召回", "--"),
    ]:
        ax.plot(tau, [c[key] for c in curve], style, ms=4, label=label)
    ax.set_xlabel("置信度阈值 τ")
    ax.set_ylabel("比例")
    ax.set_title("阈值 → 误报率 / 漏报率 / 召回（patch 级，一个 patch 任一框超阈值即报警）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_typology(analysis: dict, out: Path) -> Path:
    t = analysis["typology"]
    parts = [("背景误报", t["background"]), ("定位偏差", t["localization"]), ("类别混淆", t["class_confusion"])]
    thr = analysis["overall"]["error_conf"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    left = 0.0
    colors = ["#8c8c8c", "#dd8452", "#4c72b0"]
    total = sum(v for _, v in parts) or 1
    for (label, v), color in zip(parts, colors):
        ax.barh([0], [v], left=left, color=color, label=f"{label} {v}")
        if v:
            ax.text(left + v / 2, 0, f"{label}\n{v} ({v / total:.0%})", ha="center", va="center", fontsize=9, color="white")
        left += v
    ax.set_yticks([])
    ax.set_xlabel(f"误报个数（工作点 conf ≥ {thr:.2f}，共 {total} 个误报）")
    ax.set_title("误报结构")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="e0_baseline_s")
    ap.add_argument("--analysis", default="reports/analysis_e0_baseline_s_s0_val.json")
    ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()

    outdir = REPO_ROOT / args.outdir if not Path(args.outdir).is_absolute() else Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    made = [fig_curves(args.exp, outdir / "curves.png")]

    ana_path = REPO_ROOT / args.analysis if not Path(args.analysis).is_absolute() else Path(args.analysis)
    if ana_path.exists():
        analysis = json.loads(ana_path.read_text(encoding="utf-8"))
        made += [
            fig_per_class(analysis, outdir / "per_class_ap.png"),
            fig_class_bucket(analysis, outdir / "class_by_bucket.png"),
            fig_operating(analysis, outdir / "operating_curve.png"),
            fig_typology(analysis, outdir / "fp_typology.png"),
        ]
    else:
        print(f"  skip analysis figures: {ana_path} not found (run scripts/05_analyze.py first)")

    for p in [m for m in made if m]:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
