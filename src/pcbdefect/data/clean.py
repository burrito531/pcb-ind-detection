"""Build a cleaned, training-ready mirror of the PCB-IND release.

Nothing in the release directory is modified.  We write::

    data/clean/images/{train,val,test}/   hardlinks (fallback: copies)
    data/clean/labels/{train,val,test}/   repaired label files
    data/pcb_ind.yaml                     absolute-path Ultralytics config

Repair policy (deliberately conservative -- a wrong fix is worse than a drop):

    malformed / non-numeric      -> drop the row
    class id out of range        -> drop the row
    zero or negative w/h         -> drop the row
    min side < MIN_SIDE_PX       -> drop the row (sub-pixel, unlearnable)
    duplicate identical row      -> drop the row
    box poking outside image     -> clamp to [0,1], keep if still valid
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .audit import (
    CLASSES,
    IMG_EXTS,
    MIN_SIDE_PX,
    OOB_TOL,
    SPLITS,
    _image_side,
    _parse_line,
)


@dataclass
class CleanReport:
    src: Path
    dst: Path
    dropped: Counter = field(default_factory=Counter)
    clamped: int = 0
    kept_boxes: Counter = field(default_factory=Counter)
    images_per_split: Counter = field(default_factory=Counter)
    empty_after_clean: Counter = field(default_factory=Counter)
    missing_image: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        L: list[str] = []
        a = L.append
        a("# 数据清洗记录\n")
        a(f"- 源：`{self.src}`")
        a(f"- 目标：`{self.dst}`\n")
        a("## 保留\n")
        a("| split | 图片 | 框 | 清洗后空标签 |")
        a("|---|---|---|---|")
        for s in SPLITS:
            a(f"| {s} | {self.images_per_split[s]} | {self.kept_boxes[s]} | "
              f"{self.empty_after_clean[s]} |")
        a(f"| **合计** | **{sum(self.images_per_split.values())}** | "
          f"**{sum(self.kept_boxes.values())}** | "
          f"**{sum(self.empty_after_clean.values())}** |\n")
        a("## 删除\n")
        if not self.dropped:
            a("无。\n")
        else:
            a("| 原因 | 条数 |\n|---|---|")
            for k, v in self.dropped.most_common():
                a(f"| `{k}` | {v} |")
            a("")
        a(f"## 越界裁剪\n\n共裁剪 {self.clamped} 个框到图像边界内。\n")
        if self.missing_image:
            a("## 缺少图片\n")
            for p in self.missing_image[:50]:
                a(f"- `{p}`")
            a("")
        return "\n".join(L)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # same volume on Windows: instant, zero extra space
    except OSError:
        shutil.copy2(src, dst)


def clean_dataset(src_root: Path, dst_root: Path, overwrite: bool = False) -> CleanReport:
    src_root, dst_root = Path(src_root), Path(dst_root)
    rep = CleanReport(src=src_root, dst=dst_root)

    if dst_root.exists() and overwrite:
        shutil.rmtree(dst_root)
    for split in SPLITS:
        img_out = dst_root / "images" / split
        lbl_out = dst_root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        imgs = {p.stem: p for p in (src_root / "images" / split).iterdir()
                if p.suffix.lower() in IMG_EXTS}
        lbls = {p.stem: p for p in (src_root / "labels" / split).glob("*.txt")}

        for stem, ip in imgs.items():
            _link_or_copy(ip, img_out / ip.name)
            rep.images_per_split[split] += 1

        side = _image_side(src_root, split, next(iter(imgs))) if imgs else 300
        kept = 0
        for stem, lp in sorted(lbls.items()):
            if stem not in imgs:
                rep.missing_image.append(f"labels/{split}/{lp.name}")
                continue
            out_rows: list[str] = []
            seen: set[tuple] = set()
            for raw in lp.read_text(encoding="utf-8", errors="replace").splitlines():
                if not raw.strip():
                    continue
                box, err = _parse_line(raw)
                if box is None:
                    rep.dropped[f"malformed"] += 1
                    continue
                if not 0 <= box.cls < len(CLASSES):
                    rep.dropped["class_out_of_range"] += 1
                    continue
                if box.w <= 0 or box.h <= 0:
                    rep.dropped["degenerate"] += 1
                    continue
                if min(box.w, box.h) * side < MIN_SIDE_PX:
                    rep.dropped["too_small"] += 1
                    continue
                key = (box.cls, round(box.cx, 6), round(box.cy, 6),
                       round(box.w, 6), round(box.h, 6))
                if key in seen:
                    rep.dropped["duplicate_row"] += 1
                    continue
                seen.add(key)

                x1 = box.cx - box.w / 2
                y1 = box.cy - box.h / 2
                x2 = box.cx + box.w / 2
                y2 = box.cy + box.h / 2
                if x1 < -OOB_TOL or y1 < -OOB_TOL or x2 > 1 + OOB_TOL or y2 > 1 + OOB_TOL:
                    x1, y1 = max(0.0, x1), max(0.0, y1)
                    x2, y2 = min(1.0, x2), min(1.0, y2)
                    w, h = x2 - x1, y2 - y1
                    if w <= 0 or h <= 0 or min(w, h) * side < MIN_SIDE_PX:
                        rep.dropped["clamp_to_nothing"] += 1
                        continue
                    box = type(box)(box.cls, (x1 + x2) / 2, (y1 + y2) / 2, w, h)
                    rep.clamped += 1

                out_rows.append(f"{box.cls} {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}")
                kept += 1

            (lbl_out / lp.name).write_text(
                ("\n".join(out_rows) + "\n") if out_rows else "", encoding="utf-8")
            if not out_rows:
                rep.empty_after_clean[split] += 1

        # every image must have a label file or Ultralytics warns on every epoch
        for stem, ip in imgs.items():
            target = lbl_out / f"{stem}.txt"
            if not target.exists():
                target.write_text("", encoding="utf-8")
                rep.empty_after_clean[split] += 1

        rep.kept_boxes[split] = kept
    return rep


def write_data_yaml(dst_root: Path, yaml_path: Path) -> Path:
    dst_root = Path(dst_root).resolve()
    yaml_path = Path(yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    body = [
        "# Generated by scripts/02_build_clean.py -- do not edit by hand.",
        f"path: {dst_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        *[f"  {i}: {n}" for i, n in enumerate(CLASSES)],
        "",
    ]
    yaml_path.write_text("\n".join(body), encoding="utf-8")
    return yaml_path
