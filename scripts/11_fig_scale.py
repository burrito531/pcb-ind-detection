"""E2 输入尺度对比图（只读报告 JSON，不重训）。

左：mAP@0.5 与 mAP@0.5:0.95 随 imgsz 的变化，基线带 ±2σ 区间；
右：三个尺度下按等效边长分桶的 AP50。

用法：python scripts/11_fig_scale.py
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

# (imgsz, 分析 json, 训练日志里的最终 mAP50, s/epoch, batch)
RUNS = [
    (320, "analysis_e2_scale_320_s0_val.json", 0.82128, 46.5, 16),
    (640, "analysis_e0_baseline_s_s0_val.json", 0.83196, 119.5, 8),
    (960, "analysis_e2_scale_960_s0_val.json", 0.79812, 248.3, 4),
]

# E0 三 seed 的均值与标准差（训练日志口径）
E0_MEAN50, E0_STD50 = 0.83196, 0.00991
E0_MEAN95, E0_STD95 = 0.61044, 0.00557

CJK = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"]


def _setup_font() -> None:
    from matplotlib.font_manager import FontProperties, findfont

    for name in CJK:
        try:
            if Path(findfont(FontProperties(family=name))).suffix.lower() in {".ttf", ".ttc", ".otf"}:
                plt.rcParams["font.sans-serif"] = [name]
                break
        except Exception:  # noqa: BLE001
            continue
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    _setup_font()
    FIGS.mkdir(exist_ok=True)

    rows = []
    for imgsz, name, log_map50, s_per_ep, batch in RUNS:
        path = REPORTS / name
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            dict(
                imgsz=imgsz,
                log50=log_map50,
                map50=data["overall"]["map50"],
                map5095=data["overall"]["map50_95"],
                s_per_ep=s_per_ep,
                batch=batch,
                by_size=data["by_size"],
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), constrained_layout=True)

    ax = axes[0]
    xs = [r["imgsz"] for r in rows]
    ax.axhspan(E0_MEAN50 - 2 * E0_STD50, E0_MEAN50 + 2 * E0_STD50, color="#4c72b0", alpha=0.12,
               label="E0 @640 的 ±2σ 带（mAP@0.5）")
    ax.plot(xs, [r["log50"] for r in rows], "o-", color="#4c72b0", label="mAP@0.5（训练日志末轮）")
    ax.plot(xs, [r["map50"] for r in rows], "s--", color="#4c72b0", alpha=0.55, label="mAP@0.5（本仓库一对一匹配）")
    ax.plot(xs, [r["map5095"] for r in rows], "^-", color="#dd8452", label="mAP@0.5:0.95")
    for idx, r in enumerate(rows):
        ha = "left" if idx == 0 else ("right" if idx == len(rows) - 1 else "center")
        dx = 4 if idx == 0 else (-4 if idx == len(rows) - 1 else 0)
        ax.annotate(f"b{r['batch']} · {r['s_per_ep']:.0f}s/ep", (r["imgsz"], r["log50"]),
                    textcoords="offset points", xytext=(dx, 11), ha=ha, fontsize=8, color="#333")
    ax.set_xlabel("imgsz（源图 300×300，全部为上采样）")
    ax.set_ylabel("mAP")
    ax.set_xticks(xs)
    ax.set_title("E2 输入尺度：640 是内部最优点")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    sizes = ["tiny:<16px", "small:16-32", "medium:32-64", "large:>=64"]
    labels = ["tiny\n<16px", "small\n16-32", "medium\n32-64", "large\n>=64"]
    width = 0.26
    colors = {320: "#55a868", 640: "#4c72b0", 960: "#c44e52"}
    x = np.arange(len(sizes))
    for k, r in enumerate(rows):
        vals = [r["by_size"][s]["map50"] for s in sizes]
        ax.bar(x + (k - 1) * width, vals, width, color=colors[r["imgsz"]], label=f"imgsz {r['imgsz']}")
        for xi, v in zip(x + (k - 1) * width, vals):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AP@0.5")
    ax.set_title("分桶：小目标随分辨率升，大目标两端都掉")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)

    out = FIGS / "e2_scale.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
