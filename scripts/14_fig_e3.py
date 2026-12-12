"""Figure for E3: the P2 head (stride-4 branch) as a falsification test.

    D:\\miniconda3\\envs\\yolo\\python.exe scripts\\14_fig_e3.py

Reads only `reports/analysis_*.json` (own one-to-one metric on best.pt).
Left  : per-size bucket AP for E0 (3 seed) vs E3, with the bucket-level 2*sigma band.
Right : per-class AP for E0-seed0 vs E3 (both single seed, apples to apples).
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
E3_RUN = "e3_p2head_s0"
NAMES = [  # official class order
    "mouse_bite", "missing_copper", "scratch", "spurious_copper",
    "copper_burr", "stain", "short", "open",
]


def _load(run: str) -> dict:
    path = REPO_ROOT / "reports" / f"analysis_{run}_val.json"
    if not path.exists():
        raise SystemExit(f"missing {path} — run scripts/05_analyze.py --run {run} first")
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
    e0 = [_load(r) for r in E0_RUNS]
    e3 = _load(E3_RUN)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1, 1.2]})

    # ---- left: buckets, E0 mean +- 2 sigma of per-seed bucket values
    x = np.arange(len(SIZE_LABELS))
    w = 0.36
    e0_vals = [st.mean(d["by_size"][b]["map50"] for d in e0) for b in SIZE_LABELS]
    e3_vals = [e3["by_size"][b]["map50"] for b in SIZE_LABELS]
    e0_sd = [
        st.stdev(d["by_size"][b]["map50"] for d in e0) if len(e0) > 1 else 0.0
        for b in SIZE_LABELS
    ]
    ax1.bar(x - w / 2, e0_vals, w, color="#2b6cb0", label="E0 全参微调 @640 b8 (3 seed)")
    ax1.bar(x + w / 2, e3_vals, w, color="#6b46c1", label="E3 +P2 头 @640 b4 (1 seed)")
    for xv, base, sd, v in zip(x, e0_vals, e0_sd, e3_vals):
        ax1.errorbar(xv - w / 2, base, yerr=2 * sd, color="#1a365d", capsize=4, lw=1.2, zorder=3)
        delta = (v - base)
        ax1.annotate(f"{v:.3f}\n{delta:+.3f}", (xv + w / 2, v), textcoords="offset points",
                     xytext=(0, 4), ha="center", fontsize=8.5)
        ax1.annotate(f"{base:.3f}", (xv - w / 2, base + 2 * sd), textcoords="offset points",
                     xytext=(0, 4), ha="center", fontsize=8.5, color="#1a365d")
    ax1.set_xticks(x)
    ax1.set_xticklabels([b.split(":")[0] + "\n" + b.split(":")[1] for b in SIZE_LABELS], fontsize=9)
    ax1.set_ylabel("AP@0.5")
    ax1.set_ylim(0, 0.95)
    ax1.set_title("分桶：加了 stride-4 分支，小目标桶反而掉 0.113\n"
                  "误差棒 = E0 三个 seed 的 ±2σ", fontsize=11)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(axis="y", alpha=0.25)

    # ---- right: per class, E0-seed0 vs E3 (both single seed)
    raw0 = e0[0]["per_class"]
    raw3 = e3["per_class"]
    by_cls0 = {int(r["cls"]): float(r["ap50"]) for r in raw0}
    by_cls3 = {int(r["cls"]): float(r["ap50"]) for r in raw3}
    pc0 = [by_cls0.get(i, 0.0) for i in range(8)]
    pc3 = [by_cls3.get(i, 0.0) for i in range(8)]
    xc = np.arange(8)
    ax2.bar(xc - w / 2, pc0, w, color="#2b6cb0", label="E0-s0")
    ax2.bar(xc + w / 2, pc3, w, color="#6b46c1", label="E3")
    for xv, a, b in zip(xc, pc0, pc3):
        ax2.annotate(f"{b - a:+.3f}", (xv + w / 2, max(a, b) + 0.015), ha="center",
                     fontsize=8, color="#742a2a" if b < a else "#22543d")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([n.replace("_", "\n") for n in NAMES], fontsize=8.5)
    ax2.set_ylabel("AP@0.5")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("分类别：掉的全是 scratch（−0.267，P 0.94 / R 0.51 = 漏检）\n"
                  "E0 取 seed0 与 E3 单 seed 对等比较", fontsize=11)
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = REPO_ROOT / "figures" / "e3_p2head.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
