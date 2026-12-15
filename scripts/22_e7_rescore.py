"""E7 阶段三：用二阶段 ROI 分类器对 E0-s0 在 val 上的检测框做复判（重打分）。

流程：
  1. collect() 重新跑 E0-s0 best.pt 在 val 上（conf=0.001，要低置信度尾巴）。
  2. 每个预测框按 1.5 倍边距裁块、160px 缩放 → ResNet18 → softmax 概率 p(c)。
  3. 复判规则（预注册，主变体 V1）：
       new_cls  = argmax_c p(c)
       new_conf = conf_det * p(new_cls)
     对照变体 V2（只改类、不改置信度）：new_cls = argmax, new_conf = conf_det。
     对照变体 V3（只改置信度、不改类）：new_cls = cls_det, new_conf = conf_det * p(cls_det)。
  4. 用本仓库 evaluate() + bootstrap_ci() 评估三个变体，与基线同口径对比。
输出 reports/e7_rescore.md / .json。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pcbdefect.eval.analyze import CLASSES, collect  # noqa: E402
from pcbdefect.eval.metrics import bootstrap_ci, evaluate  # noqa: E402

SIZE = 160


def _crop(im: Image.Image, box, margin: float = 1.5) -> Image.Image:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * margin / 2, (y2 - y1) * margin / 2
    w, h = im.size
    x1 = int(round(max(0, cx - hw))); y1 = int(round(max(0, cy - hh)))
    x2 = int(round(min(w, cx + hw))); y2 = int(round(min(h, cy + hh)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return Image.new("RGB", (SIZE, SIZE))
    return im.crop((x1, y1, x2, y2)).resize((SIZE, SIZE), Image.BICUBIC)


@torch.no_grad()
def score_crops(model, crops, device, batch=256):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    out = []
    model.eval()
    for i in range(0, len(crops), batch):
        xs = torch.stack([tf(c) for c in crops[i:i + batch]]).to(device)
        out.append(torch.softmax(model(xs), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def build_model(ckpt):
    from torchvision import models
    import torch.nn as nn
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(ckpt["classes"]))
    m.load_state_dict(ckpt["state_dict"])
    return m


def rescore(preds, paths, model, device):
    """Returns three variants of per-image prediction dicts."""
    v1, v2, v3 = [], [], []
    total = 0
    for p, path in zip(preds, paths):
        boxes = np.asarray(p["boxes"], float)
        cls_det = np.asarray(p["cls"], int)
        conf = np.asarray(p["conf"], float)
        n = len(boxes)
        total += n
        if n == 0:
            empty = dict(boxes=np.zeros((0, 4)), cls=np.zeros(0, int), conf=np.zeros(0))
            v1.append(empty); v2.append(dict(empty)); v3.append(dict(empty))
            continue
        with Image.open(path) as im0:
            im = im0.convert("RGB")
            crops = [_crop(im, b) for b in boxes]
        probs = score_crops(model, crops, device)  # (n, 8)
        top = probs.argmax(1)
        ptop = probs[np.arange(n), top]
        v1.append(dict(boxes=boxes, cls=top.astype(int), conf=conf * ptop))
        v2.append(dict(boxes=boxes, cls=top.astype(int), conf=conf.copy()))
        v3.append(dict(boxes=boxes, cls=cls_det, conf=conf * probs[np.arange(n), cls_det]))
    print(f"rescored {total} boxes over {len(preds)} images")
    return {"V1_重判类+乘置信度": v1, "V2_仅重判类": v2, "V3_仅乘置信度": v3}


def summarize(preds, gts, n_boot=1000):
    ev = evaluate(preds, gts)
    ci = bootstrap_ci(preds, gts, n_boot=n_boot)
    o = ev["overall"]
    per = {}
    for row in ev["per_class"]:
        c = row["cls"]
        b = ci["per_class"].get(c) or ci["per_class"].get(str(c))
        per[CLASSES[c]] = dict(
            n_gt=row["n_gt"], ap50=row["ap50"], ap=row["ap"],
            precision=row["precision"], recall=row["recall"],
            ap50_ci=b["ap50_ci"] if b else None,
        )
    return dict(
        map50=o.map50, map50_95=o.map50_95, n_pred=int(ev["n_pred"]),
        overall_ci=ci["overall"], per_class=per,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/e0_baseline_s_s0/weights/best.pt")
    ap.add_argument("--cls-weights", default="models/e7_roi_cls.pt")
    ap.add_argument("--dataset", default="data/pcb_ind.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default="reports/e7_rescore.md")
    args = ap.parse_args()

    ckpt = torch.load(ROOT / args.cls_weights, map_location="cpu", weights_only=False)
    assert list(ckpt["classes"]) == list(CLASSES), ckpt["classes"]
    model = build_model(ckpt)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(dev)

    print("collecting detector predictions ...")
    preds, gts, paths = collect(ROOT / args.weights, ROOT / args.dataset, split=args.split,
                                imgsz=args.imgsz, conf=args.conf, iou=0.7, batch=16, device=args.device)
    res = {}
    print("evaluating baseline ...")
    res["baseline_E0s0"] = summarize(preds, gts, args.n_boot)
    variants = rescore(preds, paths, model, dev)
    for name, vp in variants.items():
        print("evaluating", name, "...")
        res[name] = summarize(vp, gts, args.n_boot)
        res[name]["n_pred"] = int(sum(len(p["conf"]) for p in vp))

    # markdown
    base = res["baseline_E0s0"]
    md = ["# E7 二阶段 ROI 复判：结果", "",
          f"- 检测器：`{args.weights}`；分类器：`{args.cls_weights}`（val acc {ckpt.get('val_acc', float('nan')):.3f}）",
          f"- val {len(gts)} 图 / {sum(len(g['boxes']) for g in gts)} 真值；预测框（conf 0.001 起）{base['n_pred']}",
          f"- 口径：本仓库一对一匹配；CI 为按图 bootstrap 95%（n={args.n_boot}）", "",
          "## 总览", "",
          "| 变体 | mAP@0.5 | mAP@0.5:0.95 | n_pred |", "|---|---|---|---|"]
    order = ["baseline_E0s0"] + list(variants.keys())
    for k in order:
        r = res[k]
        d50 = r["map50"] - base["map50"]; d95 = r["map50_95"] - base["map50_95"]
        lab = "基线 E0-s0" if k == "baseline_E0s0" else k
        md.append(f"| {lab} | {r['map50']:.4f} ({d50:+.4f}) | {r['map50_95']:.4f} ({d95:+.4f}) | {r['n_pred']} |")
    md += ["", "## 分类别 AP@0.5（CI 半宽）", "",
           "| 类别 | n_gt | 基线 | " + " | ".join(f"{k}" for k in variants) + " | 与基线差（V1）|",
           "|---|---|---|" + "---|" * len(variants) + "---|"]
    for c in CLASSES:
        b = base["per_class"][c]
        cells = []
        v1d = ""
        for k in variants:
            v = res[k]["per_class"][c]
            ci = v["ap50_ci"]
            half = (ci[1] - ci[0]) / 2 if ci else float("nan")
            cells.append(f"{v['ap50']:.4f} (±{half:.3f})")
            if k.startswith("V1"):
                v1d = f"{v['ap50']-b['ap50']:+.4f}"
        bc = b["ap50_ci"]; bh = (bc[1] - bc[0]) / 2 if bc else float("nan")
        md.append(f"| {c} | {b['n_gt']} | {b['ap50']:.4f} (±{bh:.3f}) | " + " | ".join(cells) + f" | {v1d} |")
    md += ["", "## 分类别混淆矩阵变化（工作点 conf≥0.25，类别行=真值，列=预测）", ""]
    # confusion matrices via analyze helpers
    from pcbdefect.eval.analyze import _above
    from pcbdefect.eval.metrics import confusion_matrix
    cm_base = confusion_matrix(_above(preds, 0.25), gts)
    best_name = "V1_重判类+乘置信度"
    cm_v1 = confusion_matrix(_above(variants[best_name], 0.25), gts)
    labels = list(CLASSES) + ["missed"]
    rows = list(CLASSES) + ["background"]
    md += ["| 真值\\预测 | " + " | ".join(labels) + " |",
           "|---|" + "---|" * len(labels)]
    for i, c in enumerate(rows):
        md.append(f"| {c} base | " + " | ".join(str(int(x)) for x in cm_base[i]) + " |")
        md.append(f"| {c} V1 | " + " | ".join(str(int(x)) for x in cm_v1[i]) + " |")
    out = ROOT / args.out
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
