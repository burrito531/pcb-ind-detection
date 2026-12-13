# -*- coding: utf-8 -*-
"""E4a: build a class-balanced training list by duplicating rare-class images.

Reads ``data/pcb_ind.yaml`` (clean split), counts boxes per class, and repeats
images that contain under-represented classes until the rarest class reaches
``--ratio`` of the most frequent one (default 3.0 -> 3:1). Outputs a plain text
file of image paths, which YOLO accepts as ``train:`` in a dataset yaml, so no
image is copied and the val/test splits stay untouched (comparability).

Why duplicate *images* instead of resampling boxes: the loader works per image,
and the defects on one ROI patch share lighting and focus. Duplicating a whole
patch keeps its defects and its hard negatives together, which is what the
model needs to see more of.
"""
from __future__ import annotations

import argparse
import collections
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="build oversampled train list (E4a)")
    p.add_argument("--dataset", default="data/pcb_ind.yaml", help="dataset yaml (clean split)")
    p.add_argument("--out-txt", default="data/clean/train_os.txt")
    p.add_argument("--out-yaml", default="data/pcb_ind_os.yaml")
    p.add_argument("--ratio", type=float, default=3.0, help="target max:min class ratio")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def resolve(entry: str) -> Path:
    p = Path(entry)
    return p if p.is_absolute() else ROOT / p


def main() -> int:
    a = parse_args()
    ds = yaml.safe_load(resolve(a.dataset).read_text(encoding="utf-8"))
    base = resolve(str(ds.get("path", ".")))
    train_entry = Path(str(ds["train"]))
    images_dir = (base / train_entry) if not train_entry.is_absolute() else train_entry
    labels_dir = images_dir.parent.parent / "labels" / images_dir.name

    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        print(f"[e4a] no images under {images_dir}")
        return 2

    per_image: dict[Path, list[int]] = {}
    total = collections.Counter()
    for img in images:
        lab = labels_dir / f"{img.stem}.txt"
        classes: list[int] = []
        if lab.exists():
            for line in lab.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    classes.append(int(float(parts[0])))
        per_image[img] = classes
        total.update(classes)

    nc = len(ds.get("names", {}))
    counts = [total.get(c, 0) for c in range(nc)]
    print(f"[e4a] images={len(images)} boxes={sum(counts)}")
    print(f"[e4a] before: {counts}  max/min={max(counts) / max(1, min(c for c in counts if c)):.2f}")

    target = max(counts) / a.ratio
    rng = random.Random(a.seed)
    pool: list[Path] = list(images)
    added = collections.Counter()
    # Repeat the images that carry the scarcest classes first; each pass tops up
    # one box per included class, so the loop terminates quickly at 3:1.
    guard = 0
    while True:
        deficit = [c for c in range(nc) if counts[c] < target and counts[c] > 0]
        if not deficit:
            break
        need = max(target - counts[c] for c in deficit)
        cands = [img for img in images if any(c in deficit for c in per_image[img])]
        if not cands:
            break
        rng.shuffle(cands)
        for img in cands:
            if counts[max(per_image[img], key=lambda c: target - counts[c])] >= target:
                continue
            pool.append(img)
            for c in per_image[img]:
                counts[c] += 1
            added[img] += 1
            guard += 1
            if guard > 200000:
                break
        guard += 1
        if guard > 200000:
            print("[e4a] guard hit, stopping")
            break

    print(f"[e4a] after:  {counts}  max/min={max(counts) / max(1, min(c for c in counts if c)):.2f}")
    print(f"[e4a] duplicated images={len(added)} extra rows={sum(added.values())} total rows={len(pool)}")

    out_txt = resolve(a.out_txt)
    out_yaml = resolve(a.out_yaml)
    if a.dry_run:
        print(f"[e4a] dry-run: would write {out_txt} and {out_yaml}")
        return 0

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(str(p).replace("\\", "/") for p in pool) + "\n", encoding="utf-8")

    new_ds = dict(ds)
    # `train:` is resolved against `path:`, so keep the entry relative to it
    # (an absolute path also works, but breaks moving the repo).
    new_ds["train"] = out_txt.relative_to(base).as_posix() if out_txt.is_relative_to(base) else str(out_txt)
    new_ds["path"] = str(base).replace("\\", "/")
    out_yaml.write_text(yaml.safe_dump(new_ds, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[e4a] wrote {out_txt} and {out_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
