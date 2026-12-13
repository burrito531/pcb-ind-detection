"""部署图：分段耗时 + 工作点曲线。只读 `reports/deploy_bench.json`，不训练、不用 GPU。

    python scripts/18_fig_deploy.py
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
sys.path.insert(0, str(REPO_ROOT / "src"))

CJK = ["Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"]
plt.rcParams["font.sans-serif"] = CJK
plt.rcParams["axes.unicode_minus"] = False


def main() -> int:
    path = REPO_ROOT / "reports" / "deploy_bench.json"
    if not path.exists():
        raise SystemExit(f"先跑 scripts/17_bench_deploy.py（缺 {path}）")
    data = json.loads(path.read_text(encoding="utf-8"))
    stages = data["stages"]
    sweep = data.get("tau_sweep")
    label = data.get("label", data.get("backend", ""))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # ---- 左：分段 p50 堆叠条 ----
    ax = axes[0]
    keys = [("decode", "解码"), ("preprocess", "预处理"), ("inference", "推理"), ("postprocess_nms", "NMS")]
    vals, names = [], []
    for k, cn in keys:
        s = stages.get(k)
        if s:
            vals.append(s["p50"])
            names.append(cn)
    bottom = 0.0
    colors = ["#9aa6b2", "#7fb3d5", "#e59866", "#a9cce3"]
    for v, n, c in zip(vals, names, colors):
        ax.bar([0], [v], bottom=bottom, color=c, label=f"{n} {v:.1f} ms", width=0.55)
        bottom += v
    ax.bar([0], [stages["total"]["p50"]], color="none", edgecolor="k", width=0.55, linewidth=1.2)
    ax.axhline(stages["total"]["p95"], color="crimson", ls="--", lw=1.2, label=f"p95 合计 {stages['total']['p95']:.1f} ms")
    ax.set_xlim(-0.6, 0.9)
    ax.set_xticks([])
    ax.set_ylabel("单张耗时 (ms)")
    ax.set_title(f"端到端分段耗时（{label}）\n{stages['fps_p50']} FPS @ p50", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")

    # ---- 右：工作点曲线 ----
    if sweep:
        ax = axes[1]
        rows = sweep["rows"]
        tau = [r["tau"] for r in rows]
        fp = [r["fp_per_image"] for r in rows]
        esc = [r["escape_rate"] for r in rows]
        ax.plot(tau, fp, "o-", color="#c0392b", label="每图误报框数（左轴）")
        ax.set_xlabel("置信度阈值 τ")
        ax.set_ylabel("误报框数 / 张", color="#c0392b")
        ax.tick_params(axis="y", labelcolor="#c0392b")
        ax2 = ax.twinx()
        ax2.plot(tau, [e * 100 for e in esc], "s-", color="#2471a3", label="缺陷 patch 漏报率（右轴）")
        ax2.set_ylabel("漏报率 %", color="#2471a3")
        ax2.tick_params(axis="y", labelcolor="#2471a3")
        ax.axvline(0.25, color="gray", ls=":", lw=1)
        ax.set_title(f"工作点权衡（val {sweep['n_images']} 张，虚线 = τ 0.25）", fontsize=11)
        lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "没有 τ 扫描数据\n加 --tau-sweep 重跑", ha="center", va="center")

    fig.tight_layout()
    out = REPO_ROOT / "figures" / "deploy_curve.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
