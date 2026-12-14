"""E4 图：两条不平衡 arm 与 E0 的对照（左：整体，右：分类别）。

数据只来自 reports/analysis_*.json（本仓库一对一匹配口径），不重训、不读 runs/。
用法：python scripts/19_fig_e4.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGS = ROOT / "figures"

CLASSES = [
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open",
]
E0_RUNS = ["e0_baseline_s_s0", "e0_baseline_s_s1", "e0_baseline_s_s2"]
E4B_RUNS = ["e4b_class_weight_s0", "e4b_class_weight_s1", "e4b_class_weight_s2"]
ARMS = [("e0", "E0 全参微调（3 seed）"), ("e4a", "E4a 过采样"), ("e4b", "E4b 类别加权（3 seed）")]

# 与 §5.4.1 功效核算一致：可分辨的最小差（2×bootstrap 半宽，取 E0-s0 的估计）
MIN_DIFF = {"scratch": 0.08, "missing_copper": 0.09, "copper_burr": 0.13,
            "mouse_bite": 0.16, "short": 0.19, "stain": 0.28,
            "spurious_copper": 0.28, "open": 0.35}


def _load(tag: str) -> dict:
    return json.loads((REPORTS / f"analysis_{tag}_val.json").read_text(encoding="utf-8"))


def _setup_cjk() -> None:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
        if name in have:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    _setup_cjk()
    data = {k: [_load(r) for r in E0_RUNS] for k in ("e0",)}
    data["e4a"] = [_load("e4a_oversample_s0")]
    data["e4b"] = [_load(r) for r in E4B_RUNS]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # ---- 左：整体 AP50 / AP50-95，E0 给 ±2σ 带 ----
    labels, m50, m95 = [], [], []
    for key, name in ARMS:
        runs = data[key]
        labels.append(name)
        m50.append(float(np.mean([r["overall"]["map50"] for r in runs])))
        m95.append(float(np.mean([r["overall"]["map50_95"] for r in runs])))

    e0_50 = np.array([r["overall"]["map50"] for r in data["e0"]])
    e0_95 = np.array([r["overall"]["map50_95"] for r in data["e0"]])
    band50 = 2 * e0_50.std(ddof=1)
    band95 = 2 * e0_95.std(ddof=1)

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, m50, w, color="#4c78a8", label="mAP@0.5")
    b2 = ax1.bar(x + w / 2, m95, w, color="#a4c2e4", label="mAP@0.5:0.95")
    ax1.axhspan(m50[0] - band50, m50[0] + band50, color="#4c78a8", alpha=0.12, lw=0)
    ax1.axhline(m50[0], color="#4c78a8", ls="--", lw=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("AP（本仓库一对一匹配口径）")
    ax1.set_title("E4 类别不平衡：过采样无效，加权补 seed 后也不显著\n阴影 = E0 的 ±2σ 带（mAP@0.5）", fontsize=11)
    ax1.set_ylim(0.45, 0.90)

    for bars, vals, ref, sigma in (
        (b1, m50, m50[0], band50 / 2),
        (b2, m95, m95[0], band95 / 2),
    ):
        for bar, val in zip(bars, vals):
            delta = val - ref
            ax1.annotate(
                f"{val:.3f}\n{delta:+.3f}（{delta / sigma:+.1f}σ）",
                (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points", xytext=(0, 3), ha="center",
                fontsize=7.5, color="#222",
            )
    ax1.legend(fontsize=8, loc="lower right")

    # ---- 右：分类别 AP50，E0 均值 vs 两条 arm ----
    def per_class(run: dict) -> dict[int, float]:
        return {int(r["cls"]): float(r["ap50"]) for r in run["per_class"]}

    e0_cls = [np.mean([per_class(r)[i] for r in data["e0"]]) for i in range(len(CLASSES))]
    a_cls = [per_class(data["e4a"][0])[i] for i in range(len(CLASSES))]
    b_cls = [float(np.mean([per_class(r)[i] for r in data["e4b"]])) for i in range(len(CLASSES))]

    x2 = np.arange(len(CLASSES))
    w2 = 0.27
    ax2.bar(x2 - w2, e0_cls, w2, color="#4c78a8", label="E0（3 seed 均值）")
    ax2.bar(x2, a_cls, w2, color="#e45756", label="E4a 过采样")
    ax2.bar(x2 + w2, b_cls, w2, color="#54a24b", label="E4b 加权（3 seed 均值）")

    for i, c in enumerate(CLASSES):
        d = b_cls[i] - e0_cls[i]
        weak = d > MIN_DIFF[c]
        ax2.annotate(f"{d:+.3f}" + ("*" if weak else ""),
                     (x2[i] + w2, b_cls[i]), textcoords="offset points", xytext=(0, 2),
                     ha="center", fontsize=7, color="#54a24b" if d > 0 else "#b03030")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=7.5)
    ax2.set_ylabel("AP@0.5")
    ax2.set_ylim(0, 1.18)
    ax2.set_title("分类别：stain / open 三 seed 均值略升，但都在功效不足区\n"
                  "* = 差值超过该类可分辨最小差（都没有）", fontsize=11)
    ax2.legend(fontsize=7.5, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.005))

    fig.tight_layout()
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "e4_imbalance.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
