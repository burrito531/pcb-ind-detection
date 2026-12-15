"""E7 图：左=分类器 val 准确率（分类别，按 GT 数标色）；右=复判三变体 vs 基线 mAP。

只读 reports/e7_roi_cls.json 与 reports/e7_rescore.json，不重训。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]

CLASSES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper",
           "copper_burr", "stain", "short", "open"]


def _cjk_font() -> None:
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue


def main() -> None:
    _cjk_font()
    cls = json.loads((ROOT / "reports/e7_roi_cls.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "reports/e7_rescore.json").read_text(encoding="utf-8"))
    pcv = cls["per_class_val"]
    pc_res = res["baseline_E0s0"]["per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    # ---- left: per-class classifier accuracy
    names = sorted(CLASSES, key=lambda c: pcv[c]["acc"])
    accs = [pcv[c]["acc"] for c in names]
    ns = [pcv[c].get("n", pcv[c].get("n_gt", 0)) for c in names]
    colors = ["#d9534f" if a < 0.7 else ("#f0ad4e" if a < 0.85 else "#4c9a5f") for a in accs]
    bars = ax1.barh(range(len(names)), accs, color=colors)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels([f"{c}  (n={n})" for c, n in zip(names, ns)], fontsize=9)
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("分类器 val 准确率")
    ax1.set_title(f"E7 一阶段：二阶段 ROI 分类器（ResNet18）\n总体 val acc = {cls['best_val_acc']:.3f}，弱类正是 stain / open")
    for b, a in zip(bars, accs):
        ax1.text(a + 0.01, b.get_y() + b.get_height() / 2, f"{a:.3f}", va="center", fontsize=8)
    ax1.axvline(cls["best_val_acc"], color="#555", ls="--", lw=1)
    ax1.grid(axis="x", alpha=0.3)

    # ---- right: rescore variants
    keys = list(res.keys())
    labels = ["基线 E0-s0", "V1 重判类+乘置信度", "V2 仅重判类", "V3 仅乘置信度"]
    m50 = [res[k]["map50"] for k in keys]
    m95 = [res[k]["map50_95"] for k in keys]
    x = range(len(keys))
    w = 0.38
    b1 = ax2.bar([i - w / 2 for i in x], m50, w, label="mAP@0.5", color="#3b6fb6")
    b2 = ax2.bar([i + w / 2 for i in x], m95, w, label="mAP@0.5:0.95", color="#9db8e0")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, fontsize=8.5)
    lo = min(min(m50), min(m95)) - 0.05
    ax2.set_ylim(max(0, lo), max(m50) + 0.055)
    ax2.set_ylabel("AP（本仓库一对一匹配口径）")
    ax2.set_title("E7 二阶段 ROI 复判：三种变体全部变差\n(预注册预测 V1 落在 ±0.02，实测 −0.049)")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002,
                     f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=7)
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = ROOT / "figures/e7_rescore.png"
    fig.savefig(out, dpi=140)
    print("wrote", out)


if __name__ == "__main__":
    main()
