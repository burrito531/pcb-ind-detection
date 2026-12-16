"""一次性 test 复核：最终交付模型 E0-s0 的 best.pt（PyTorch FP32）与 TensorRT FP16 引擎。

规则（事先写死在 docs/PAPER_ALIGNMENT.md）：
  - test 划分只评估这一次，不再据此调参或重训；
  - 两个模型用完全相同的协议：ultralytics val，split=test，imgsz=640，batch=1，
    conf=0.001，iou=0.7；同时用同一协议再量一次 val 作对照（确认与之前 deploy 精度对照一致）。

输出 reports/test_final_eval.md / .json。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_val(weights: str, data: str, split: str, imgsz: int, batch: int,
             conf: float, iou: float, device: str) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    t0 = time.time()
    m = model.val(data=data, split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou,
                  device=device, verbose=False, plots=False, save=False)
    box = m.box
    out = {
        "map50": round(float(box.map50), 5),
        "map50_95": round(float(box.map), 5),
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "seconds": round(time.time() - t0, 1),
    }
    # ultralytics 8.4 的 BoxMetrics 提供 per-class ap50 / ap（不是所有版本都有，取不到就跳过）
    for attr, key in (("ap50", "per_class_ap50"), ("ap", "per_class_ap")):
        try:
            vals = getattr(box, attr)
            if vals is not None and len(vals):
                out[key] = [round(float(v), 4) for v in vals]
        except Exception:
            pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/e0_baseline_s_s0/weights/best.pt")
    ap.add_argument("--engine", default="deploy/e0_baseline_s_s0_640_fp16.engine")
    ap.add_argument("--data", default="data/pcb_ind.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="reports/test_final_eval.md")
    args = ap.parse_args()

    res: dict[str, dict] = {}
    for split in ("val", "test"):
        for tag, w in (("pt_fp32", args.weights), ("trt_fp16", args.engine)):
            print(f"evaluating {tag} on {split} ...", flush=True)
            res.setdefault(split, {})[tag] = _run_val(
                w, args.data, split, args.imgsz, args.batch, args.conf, args.iou, args.device)

    out = ROOT / args.out
    (out.with_suffix(".json")).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 一次性 test 复核（最终交付模型 E0-s0 best.pt）", "",
          f"协议：ultralytics val，`split=test`，imgsz={args.imgsz}，batch={args.batch}，"
          f"conf={args.conf}，iou={args.iou}；同一协议同时量 val 作对照。",
          "规则：test 只评估这一次（见 `docs/PAPER_ALIGNMENT.md`），不据此调参。", "",
          "| split | 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | 用时 s |", "|---|---|---|---|---|---|---|"]
    for split in ("val", "test"):
        for tag in ("pt_fp32", "trt_fp16"):
            r = res[split][tag]
            md.append(f"| {split} | {tag} | {r['map50']:.5f} | {r['map50_95']:.5f} | "
                      f"{r['precision']:.4f} | {r['recall']:.4f} | {r['seconds']} |")
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", out)
    print("\n".join(md[6:]))


if __name__ == "__main__":
    main()
