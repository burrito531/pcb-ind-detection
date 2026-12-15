"""E7 阶段一：把 train 的 GT 框裁成 ROI 分类器的训练集。

为什么要裁块而不是直接训检测：误差分析显示主因是类别混淆（spurious↔burr、
stain↔scratch），而这些类在原图里只有几十像素；检测头在 640 的整图上判别，
一个只学"这块小区域是什么"的二阶段分类器可以在更大的相对尺度上看细节。

每张图 2 个 crop：
  tight  : 框外扩 1.5 倍边长，不抖动
  jitter : 外扩 1.2~2.0 倍、中心 ±8% 抖动、亮度/对比度微扰（模拟检测框不精确）
输出 160x160 JPEG 到 data/crops/train/<class>/ 下；训练集之外不碰。
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("mouse_bite", "missing_copper", "scratch", "spurious_copper",
           "copper_burr", "stain", "short", "open")
SPLIT = "train"
OUT_SIZE = 160


def _to_px(line: str, w: int, h: int):
    c, cx, cy, bw, bh = line.split()[:5]
    c = int(float(c)); cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
    return c, cx * w, cy * h, bw * w, bh * h


def _crop(im: Image.Image, cx, cy, bw, bh, margin: float, jx=0.0, jy=0.0) -> Image.Image:
    w, h = im.size
    cx = cx + jx * bw
    cy = cy + jy * bh
    half_w = bw * margin / 2
    half_h = bh * margin / 2
    x1 = int(round(max(0, cx - half_w)))
    y1 = int(round(max(0, cy - half_h)))
    x2 = int(round(min(w, cx + half_w)))
    y2 = int(round(min(h, cy + half_h)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return im.crop((x1, y1, x2, y2)).resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/pcb_ind.yaml")
    ap.add_argument("--out", default="data/crops/train")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    import yaml

    ds = yaml.safe_load(open(ROOT / args.dataset, encoding="utf-8"))
    base = Path(ds["path"])
    if not base.is_absolute():
        base = (ROOT / base).resolve()
    img_dir = base / "images" / SPLIT
    lbl_dir = base / "labels" / SPLIT
    out_root = ROOT / args.out
    for c in CLASSES:
        (out_root / c).mkdir(parents=True, exist_ok=True)

    n_img = n_crop = n_skip = 0
    per_cls = {c: 0 for c in CLASSES}
    for lp in sorted(lbl_dir.glob("*.txt")):
        rows = [l for l in lp.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        ip = img_dir / f"{lp.stem}.jpg"
        if not ip.exists():
            n_skip += 1
            continue
        n_img += 1
        with Image.open(ip) as im0:
            im = im0.convert("RGB")
            W, H = im.size
            for k, line in enumerate(rows):
                c, cx, cy, bw, bh = _to_px(line, W, H)
                if c >= len(CLASSES) or bw < 4 or bh < 4:
                    n_skip += 1
                    continue
                # tight crop
                crop = _crop(im, cx, cy, bw, bh, 1.5)
                if crop is not None:
                    crop.save(out_root / CLASSES[c] / f"{lp.stem}_{k}_t.jpg", quality=92)
                    n_crop += 1; per_cls[CLASSES[c]] += 1
                # jitter crop
                margin = rng.uniform(1.2, 2.0)
                jx = rng.uniform(-0.08, 0.08)
                jy = rng.uniform(-0.08, 0.08)
                crop = _crop(im, cx, cy, bw, bh, margin, jx, jy)
                if crop is not None:
                    if rng.random() < 0.5:
                        crop = ImageEnhance.Sharpness(crop).enhance(rng.uniform(0.7, 1.5))
                    crop.save(out_root / CLASSES[c] / f"{lp.stem}_{k}_j.jpg", quality=92)
                    n_crop += 1; per_cls[CLASSES[c]] += 1

    print(f"images={n_img} crops={n_crop} skipped={n_skip}")
    for c in CLASSES:
        print(f"  {c:16s} {per_cls[c]}")


if __name__ == "__main__":
    main()
