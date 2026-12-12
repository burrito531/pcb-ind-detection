"""Figure for E1: fine-tuning strategy (how much of the backbone to adapt).

    D:\\miniconda3\\envs\\yolo\\python.exe scripts\\12_fig_e1.py

Reads only `reports/analysis_*.json` (own one-to-one metric on best.pt), so it
never touches the GPU and always agrees with `reports/technical_report.md`.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcbdefect.eval.metrics import SIZE_LABELS  # noqa: E402

E0_RUNS = ["e0_baseline_s_s0", "e0_baseline_s_s1", "e0_baseline_s_s2"]
VARIANTS = [
    ("E0 全参微调 (100ep)", E0_RUNS, "#2b6cb0"),
    ("E1a 冻 backbone (96ep)", ["e1_a_head_only_s0"], "#c53030"),
    ("E1b 冻 50ep→解冻 50ep", ["e1_b_freeze_unfreeze_s0_stage2"], "#dd6b20"),
    ("E1c 分层 lr (backbone 1/10)", ["e1_c_layerwise_lr_s0"], "#2f855a"),
]


def _load(run: str) -> dict:
    path = REPO_ROOT / "reports" / f"analysis_{run}_val.json"
    if not path.exists():
        raise SystemExit(f"missing {path} — run scripts/05_analyze.py --run runs/{run} first")
    return json.loads(path.read_text(encoding="utf-8"))


def _setup_fonts() -> None:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
        if name in have:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    _setup_fonts()
    data = {label: [_load(r) for r in runs] for label, runs, _ in VARIANTS}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1, 1.15]})

    # ---- left: overall metric vs the E0 3-seed band
    labels = [v[0] for v in VARIANTS]
    colors = [v[2] for v in VARIANTS]
    x = np.arange(len(labels))
    w = 0.36
    m50 = [st.mean(d["overall"]["map50"] for d in data[l]) for l in labels]
    m95 = [st.mean(d["overall"]["map50_95"] for d in data[l]) for l in labels]
    e0_50 = m50[0]
    e0_95 = m95[0]
    s50 = st.stdev(d["overall"]["map50"] for d in data[labels[0]])
    s95 = st.stdev(d["overall"]["map50_95"] for d in data[labels[0]])

    ax1.axhspan(e0_50 - 2 * s50, e0_50 + 2 * s50, color="#2b6cb0", alpha=0.10, zorder=0)
    ax1.axhline(e0_50, color="#2b6cb0", ls="--", lw=1, alpha=0.7)
    b1 = ax1.bar(x - w / 2, m50, w, color=colors, label="mAP@0.5")
    b2 = ax1.bar(x + w / 2, m95, w, color=colors, alpha=0.45, label="mAP@0.5:0.95")
    for bars, vals, base, sd in ((b1, m50, e0_50, s50), (b2, m95, e0_95, s95)):
        for bar, v in zip(bars, vals):
            delta = (v - base) / sd
            ax1.annotate(f"{v:.3f}\n{delta:+.1f}σ", (bar.get_x() + bar.get_width() / 2, v),
                         textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=9)
    ax1.set_ylim(0.45, 0.90)
    ax1.set_ylabel("AP (本仓库一对一匹配口径)")
    ax1.set_title("E1 微调策略：越保守越差\n阴影 = E0 的 ±2σ 显著性带（mAP@0.5）", fontsize=11)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    # ---- right: per-size buckets
    xb = np.arange(len(SIZE_LABELS))
    nb = len(labels)
    bw = 0.8 / nb
    for i, (label, _runs, color) in enumerate(VARIANTS):
        vals = [st.mean(d["by_size"][b]["map50"] for d in data[label]) for b in SIZE_LABELS]
        ax2.bar(xb + (i - (nb - 1) / 2) * bw, vals, bw, color=color, label=label)
        for xv, v in zip(xb + (i - (nb - 1) / 2) * bw, vals):
            ax2.annotate(f"{v:.2f}", (xv, v), textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=7.5, rotation=90)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b.split(":")[0] + "\n" + b.split(":")[1] for b in SIZE_LABELS], fontsize=9)
    ax2.set_ylabel("AP@0.5")
    ax2.set_ylim(0.0, 0.92)
    e0_large = st.mean(d["by_size"]["large:>=64"]["map50"] for d in data[labels[0]])
    e1a_large = st.mean(d["by_size"]["large:>=64"]["map50"] for d in data[labels[1]])
    ax2.set_title(
        "按等效边长分桶：冻 backbone 主要伤大目标\n"
        f"(E1a large {e0_large:.2f}→{e1a_large:.2f})",
        fontsize=11,
    )
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = REPO_ROOT / "figures" / "e1_strategies.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
