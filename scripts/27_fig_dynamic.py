"""动态 batch 图：只读 reports/dynamic_batch.json，不训练、不用 GPU。

    python scripts/27_fig_dynamic.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> int:
    data = json.loads((REPO_ROOT / "reports" / "dynamic_batch.json").read_text(encoding="utf-8"))
    res = data["results"]
    bs = sorted((int(k) for k in res))
    per_img = [res[str(b)]["per_image_p50_ms"] for b in bs]
    fps = [res[str(b)]["throughput_fps"] for b in bs]
    pre = [res[str(b)]["pre_ms"] / b for b in bs]
    inf = [res[str(b)]["infer_ms_h2d_inf_d2h"] / b for b in bs]
    nms = [res[str(b)]["nms_ms"] / b for b in bs]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    ax = axes[0]
    x = np.arange(len(bs))
    ax.plot(x, per_img, "o-", color="#1f4e9c", lw=2, label="每张端到端 p50 (ms)")
    for xi, v in zip(x, per_img):
        ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1f4e9c")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("batch 大小（动态引擎，profile 1 / 优化 8 / 上限 16）")
    ax.set_ylabel("每张耗时 (ms)", color="#1f4e9c")
    ax.set_ylim(min(per_img) - 2, max(per_img) + 3)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, fps, "s--", color="#d95f02", lw=2, label="吞吐 (张/秒)")
    for xi, v in zip(x, fps):
        ax2.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#d95f02")
    ax2.set_ylabel("吞吐（张/秒）", color="#d95f02")
    ax2.set_ylim(min(fps) - 5, max(fps) + 8)
    ax.set_title("动态 batch：吞吐提升有限，单张延迟只降 19%")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8, frameon=False)

    ax = axes[1]
    bottom = np.zeros(len(bs))
    for vals, name, color in ((pre, "预处理（CPU letterbox+归一化）", "#8fb3e0"), (inf, "推理（H2D+TRT+D2H）", "#e08a4b"), (nms, "NMS（CPU）", "#9dc99d")):
        ax.bar(x, vals, bottom=bottom, label=name, color=color, width=0.6)
        bottom += np.asarray(vals)
    for xi, v in zip(x, inf):
        ax.annotate(f"推理 {v:.1f}", (xi, v / 2), ha="center", va="center", fontsize=7.5, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("batch 大小")
    ax.set_ylabel("摊到每张的分段耗时 p50 (ms)")
    ax.set_title("每张耗时构成：batch≥4 后 CPU 预处理占 70%")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.set_ylim(0, max(per_img) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = REPO_ROOT / "figures" / "dynamic_batch.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
