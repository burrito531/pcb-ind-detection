"""E8 强颜色增广图：只读 reports/analysis_*_val.json 与训练日志口径的 e8 csv。不训练、不用 GPU。

    python scripts/28_fig_e8.py
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False
CL = ["mouse_bite", "missing_copper", "scratch", "spurious_copper", "copper_burr", "stain", "short", "open"]


def load(i: int, exp: str) -> dict:
    p = REPO_ROOT / "reports" / f"analysis_{exp}{i}_val.json"
    return json.loads(p.read_text(encoding="utf-8"))


def per_class(d: dict) -> dict:
    return {r["cls"]: float(r["ap50"]) for r in d["per_class"]}


def main() -> int:
    e0 = [load(i, "e0_baseline_s_s") for i in range(3)]
    e8 = [load(i, "e8_strong_color_s") for i in range(3)]

    def mean_sd(ds, f):
        v = [f(d) for d in ds]
        return st.mean(v), st.stdev(v)

    m50_0, sd50_0 = mean_sd(e0, lambda d: d["overall"]["map50"])
    m50_8, sd50_8 = mean_sd(e8, lambda d: d["overall"]["map50"])
    m95_0, sd95_0 = mean_sd(e0, lambda d: d["overall"]["map50_95"])
    m95_8, sd95_8 = mean_sd(e8, lambda d: d["overall"]["map50_95"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    # ---- 左：整体（本仓库一对一，best.pt）----
    ax = axes[0]
    labels = ["mAP@0.5", "mAP@0.5:0.95"]
    x = np.arange(2)
    v0 = [m50_0, m95_0]
    v8 = [m50_8, m95_8]
    s0 = [sd50_0, sd95_0]
    s8 = [sd50_8, sd95_8]
    ax.bar(x - 0.18, v0, 0.34, yerr=s0, capsize=4, label="E0 全参微调（3 seed）", color="#3b6fb6")
    ax.bar(x + 0.18, v8, 0.34, yerr=s8, capsize=4, label="E8 强颜色增广（3 seed）", color="#e08a3c")
    for xi, (a, b, sa, sb) in enumerate(zip(v0, v8, s0, s8)):
        sig0 = sa / np.sqrt(3)  # 不是显著性，仅用于估计
        ax.text(xi - 0.18, a + sa + 0.012, f"{a:.4f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, b + sb + 0.012, f"{b:.4f}", ha="center", fontsize=8)
        d = b - a
        color = "#b03a2e" if abs(d) > 2 * sa else "#555555"
        ax.text(xi, max(a + sa, b + sb) + 0.065, f"Δ={d:+.4f}（{d/sa:+.1f}σ）", ha="center", fontsize=8.5, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AP（本仓库一对一，best.pt）")
    ax.set_ylim(0.45, 0.97)
    ax.set_title("E8 强颜色增广：两口径均不显著\n误差棒 = 3 seed 标准差；σ 为 E0 的 seed 间σ")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.3)

    # ---- 右：分类别 ----
    ax = axes[1]
    pcs0 = [per_class(d) for d in e0]
    pcs8 = [per_class(d) for d in e8]
    idx = np.arange(len(CL))
    xs = [i for i in range(len(CL))]
    a0, a8, sd0, sd8 = [], [], [], []
    for i in xs:
        v0i = [p[i] for p in pcs0]
        v8i = [p[i] for p in pcs8]
        a0.append(st.mean(v0i)); a8.append(st.mean(v8i))
        sd0.append(st.stdev(v0i)); sd8.append(st.stdev(v8i))
    ax.bar(idx - 0.18, a0, 0.34, label="E0", color="#3b6fb6")
    ax.bar(idx + 0.18, a8, 0.34, label="E8", color="#e08a3c")
    for i in xs:
        d = a8[i] - a0[i]
        ax.text(i, max(a0[i], a8[i]) + 0.015, f"{d:+.3f}", ha="center", fontsize=7, color="#333")
    ax.set_xticks(idx)
    ax.set_xticklabels([c.replace("_", "\n") for c in CL], fontsize=7.5)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("AP@0.5")
    ax.set_title("分类别：open +0.061（功效不足）、stain −0.024\n多数类别差异在噪声内")
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = REPO_ROOT / "figures" / "e8_strong_color.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
