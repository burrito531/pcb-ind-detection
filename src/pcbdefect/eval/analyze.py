"""Turn a trained checkpoint into the tables a decision can be made from.

The training log answers "what is mAP". This module answers the questions the
experiment matrix actually asks: which classes and which *object sizes* carry
the error, whether the false positives are empty-space alarms or mislabelled
defects, and what the patch-level trade-off between false calls and escapes
looks like at each confidence threshold.

Everything is written to `reports/analysis_<run>.md` plus a JSON twin, so a
number quoted in the write-up can always be traced back to a file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import yaml

from . import metrics as M

CLASSES = (
    "mouse_bite",
    "missing_copper",
    "scratch",
    "spurious_copper",
    "copper_burr",
    "stain",
    "short",
    "open",
)


# --------------------------------------------------------------------------- #
# dataset plumbing
# --------------------------------------------------------------------------- #
def load_dataset_yaml(path: str | Path) -> dict:
    """Read a YOLO data yaml and resolve every split to an absolute directory."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = Path(cfg.get("path", path.parent))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    cfg["path"] = str(root)
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if rel:
            p = Path(rel)
            cfg[split] = str(p if p.is_absolute() else (root / p).resolve())
    cfg.setdefault("names", {i: n for i, n in enumerate(CLASSES)})
    return cfg


def labels_dir_for(images_dir: str | Path) -> Path:
    """`.../images/val` -> `.../labels/val`, the layout the clean script writes."""
    parts = list(Path(images_dir).parts)
    if "images" not in parts:
        raise ValueError(f"cannot derive a labels directory from {images_dir}")
    parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts)


def list_split(dataset: dict, split: str) -> list[Path]:
    """All images of a split, sorted for reproducibility."""
    img_dir = Path(dataset[split])
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [p for p in sorted(img_dir.rglob("*")) if p.suffix.lower() in exts]
    if not files:
        raise FileNotFoundError(f"no images under {img_dir}")
    return files


def read_gt(label_path: Path, width: int, height: int) -> dict:
    """Normalised YOLO rows -> xyxy pixels."""
    boxes, cls = [], []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) < 5:
                continue
            c = int(float(f[0]))
            cx, cy, w, h = (float(v) for v in f[1:5])
            boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
            cls.append(c)
    return {"boxes": np.asarray(boxes, dtype=float).reshape(-1, 4), "cls": np.asarray(cls, dtype=int)}


def collect(
    weights: str | Path,
    dataset_path: str | Path,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.7,
    batch: int = 16,
    device: str | int = 0,
    max_images: int | None = None,
    verbose: bool = False,
) -> tuple[list[dict], list[dict], list[str]]:
    """Run the model over a split and return (preds, gts, image paths).

    `conf=0.001` rather than a usable threshold on purpose: AP needs the low
    confidence tail. The operating-point tables lower in the report apply the
    threshold afterwards, which is free, whereas re-running at a higher `conf`
    would silently delete recall.
    """
    from PIL import Image
    from ultralytics import YOLO

    dataset = load_dataset_yaml(dataset_path)
    images = list_split(dataset, split)
    if max_images:
        images = images[: int(max_images)]

    model = YOLO(str(weights))
    label_dir = labels_dir_for(dataset[split])

    preds: list[dict] = []
    gts: list[dict] = []
    for start in range(0, len(images), batch):
        chunk = images[start : start + batch]
        results = model.predict(
            source=[str(p) for p in chunk],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            verbose=verbose,
            stream=False,
        )
        for path, res in zip(chunk, results):
            with Image.open(path) as im:
                w, h = im.size
            gts.append(read_gt(label_dir / f"{path.stem}.txt", w, h))
            b = res.boxes
            if b is None or len(b) == 0:
                preds.append({"boxes": np.zeros((0, 4)), "cls": np.zeros(0, int), "conf": np.zeros(0)})
            else:
                preds.append(
                    {
                        "boxes": b.xyxy.detach().cpu().numpy().astype(float),
                        "cls": b.cls.detach().cpu().numpy().astype(int),
                        "conf": b.conf.detach().cpu().numpy().astype(float),
                    }
                )
    return preds, gts, [str(p) for p in images]


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def analyze(
    preds: Sequence[dict],
    gts: Sequence[dict],
    names: Sequence[str] = CLASSES,
    taus: Iterable[float] = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict:
    """Bundle every table into one JSON-serialisable dict."""
    nc = len(names)
    res = M.evaluate(preds, gts, nc=nc)
    cm = M.confusion_matrix(preds, gts, nc=nc)
    typo = M.error_typology(preds, gts)
    curve = M.image_level_curve(preds, gts, thresholds=taus)

    buckets = {}
    for label, r in res["by_size"].items():
        buckets[label] = None if r is None else dict(map50=round(r.map50, 4), map50_95=round(r.map50_95, 4), n_cls=int(len(r.classes)))

    return {
        "overall": dict(
            map50=round(res["overall"].map50, 4),
            map50_95=round(res["overall"].map50_95, 4),
            n_pred=res["n_pred"],
            n_gt=res["n_gt"],
        ),
        "per_class": res["per_class"],
        "by_size": buckets,
        "confusion": cm.tolist(),
        "typology": {k: v for k, v in typo.items() if k != "pairs"},
        "typology_pairs": [[list(k), v] for k, v in sorted(typo["pairs"].items(), key=lambda kv: -kv[1])],
        "operating_curve": curve,
    }


def _md_table(headers: Sequence[str], rows: Sequence[Sequence]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_report(result: dict, out_path: str | Path, title: str, names: Sequence[str] = CLASSES, extra_md: str = "") -> Path:
    """Render the JSON bundle as the markdown a human actually reads."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    o = result["overall"]

    parts = [f"# {title}", ""]
    if extra_md:
        parts += [extra_md, ""]

    parts += [
        "## 总览",
        "",
        _md_table(
            ["指标", "值"],
            [
                ["mAP@0.5", f"{o['map50']:.4f}"],
                ["mAP@0.5:0.95", f"{o['map50_95']:.4f}"],
                ["预测框数", o["n_pred"]],
                ["真值框数", o["n_gt"]],
            ],
        ),
        "",
        "## 分类别",
        "",
    ]

    rows = []
    for r in sorted(result["per_class"], key=lambda x: x["ap50"], reverse=True):
        rows.append(
            [
                names[r["cls"]],
                r["n_gt"],
                f"{r['ap50']:.3f}",
                f"{r['ap']:.3f}",
                f"{r['precision']:.3f}",
                f"{r['recall']:.3f}",
                f"{r['f1']:.3f}",
            ]
        )
    parts += [_md_table(["类别", "GT 数", "AP50", "AP50-95", "P", "R", "F1"], rows), ""]

    parts += ["## 按目标尺寸分桶", "", "桶边界是等效边长 sqrt(w·h)，单位是原图 300×300 的像素。", ""]
    rows = []
    for label, v in result["by_size"].items():
        rows.append([label, "—" if v is None else f"{v['map50']:.3f}", "—" if v is None else f"{v['map50_95']:.3f}"])
    parts += [_md_table(["尺寸桶", "AP50", "AP50-95"], rows), ""]

    parts += ["## 混淆矩阵（IoU 0.5）", ""]
    cm = result["confusion"]
    headers = [""] + list(names) + ["漏检"]
    rows = []
    for i, name in enumerate(list(names) + ["背景误报"]):
        rows.append([name] + cm[i])
    parts += [_md_table(headers, rows), ""]

    t = result["typology"]
    parts += [
        "## 误报归因",
        "",
        _md_table(
            ["类型", "数量", "含义"],
            [
                ["总误报", t["total_fp"], ""],
                ["背景误报", t["background"], "该位置什么都没有"],
                ["定位偏差", t["localization"], "框住了真缺陷但 IoU 在 0.1~0.5"],
                ["类别混淆", t["class_confusion"], "框对了但类别判错"],
            ],
        ),
        "",
    ]
    if result["typology_pairs"]:
        top = result["typology_pairs"][:8]
        parts += ["主要混淆对（真值 → 预测）:", ""]
        parts += _md_table(["真值", "预测", "次数"], [[names[a], names[b], n] for (a, b), n in top])
        parts += [""]

    parts += ["## 阈值-指标（patch 级）", "", "一个 patch 只要有任一预测超过阈值就算报警。", ""]
    rows = [
        [
            f"{r['tau']:.2f}",
            f"{r['false_call_rate']:.3f}",
            f"{r['escape_rate']:.3f}",
            f"{r['recall_defect_patch']:.3f}",
        ]
        for r in result["operating_curve"]
    ]
    parts += [_md_table(["阈值 τ", "误报率（干净片被叫）", "漏报率（缺陷片放过）", "缺陷片召回"], rows), ""]

    out_path.write_text("\n".join(parts), encoding="utf-8")
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path
