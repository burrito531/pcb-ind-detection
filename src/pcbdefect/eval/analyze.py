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
def _above(preds: Sequence[dict], thr: float) -> list[dict]:
    """Predictions above a confidence threshold, for tables that need one.

    AP wants the low-confidence tail; a confusion matrix or a false-positive
    breakdown does not. At conf=0.001 this model emits ~2800 boxes on the val
    split for 638 real defects, and every one of the extras would land in the
    "background false alarm" cell, drowning the 300 errors worth reading. So
    the error tables are computed at a stated operating point instead.
    """
    out = []
    for p in preds:
        conf = np.asarray(p["conf"], dtype=float)
        keep = conf >= thr
        out.append(
            {
                "boxes": np.asarray(p["boxes"], dtype=float)[keep],
                "cls": np.asarray(p["cls"], dtype=int)[keep],
                "conf": conf[keep],
            }
        )
    return out


def analyze(
    preds: Sequence[dict],
    gts: Sequence[dict],
    names: Sequence[str] = CLASSES,
    taus: Iterable[float] = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    error_conf: float = 0.25,
    min_cls_n: int = 10,
    n_boot: int = 1000,
) -> dict:
    """Bundle every table into one JSON-serialisable dict.

    `error_conf` is the operating point for the confusion matrix and the
    false-positive typology (AP itself still uses every prediction).
    `n_boot` is the number of image-level bootstrap replicates behind the
    per-class confidence intervals; 0 disables them.
    """
    nc = len(names)
    res = M.evaluate(preds, gts, nc=nc)
    at_thr = _above(preds, error_conf)
    cm = M.confusion_matrix(at_thr, gts, nc=nc)
    typo = M.error_typology(at_thr, gts)
    curve = M.image_level_curve(preds, gts, thresholds=taus)
    ci = M.bootstrap_ci(preds, gts, nc=nc, n_boot=n_boot) if n_boot else None

    # Sample counts per bucket: a bucket with 20 boxes cannot carry a
    # conclusion, and without its own n that is impossible to see. The
    # "reliable" column repeats the mean over classes holding at least
    # `min_cls_n` boxes in that bucket -- otherwise a class with 2 boxes and
    # AP 0 drags the bucket mean by 1/7 and looks like a real effect.
    gt_cls = np.concatenate([np.asarray(g["cls"], dtype=int) for g in gts]) if gts else np.zeros(0, int)
    gt_box = np.concatenate([np.asarray(g["boxes"], dtype=float).reshape(-1, 4) for g in gts]) if gts else np.zeros((0, 4))
    gt_side = M.side_px(gt_box)

    buckets = {}
    for label, r in res["by_size"].items():
        lo, hi = M.SIZE_RANGES[list(M.SIZE_LABELS).index(label)]
        n_in = int(((gt_side >= lo) & (gt_side < hi)).sum())
        entry = dict(
            map50=None if r is None else round(r.map50, 4),
            map50_95=None if r is None else round(r.map50_95, 4),
            map50_reliable=None,
            n_gt=n_in,
            n_cls=0 if r is None else int(len(r.classes)),
            n_cls_reliable=0,
            min_cls_n=0,
        )
        if r is not None and len(r.classes):
            entry["min_cls_n"] = int(np.min(r.n_pos))
            keep = np.asarray(r.n_pos) >= min_cls_n
            entry["n_cls_reliable"] = int(keep.sum())
            if keep.any():
                entry["map50_reliable"] = round(float(np.mean(np.asarray(r.ap)[keep, 0])), 4)
        buckets[label] = entry

    # Class x bucket matrix. In this dataset each defect class occupies a
    # narrow size range (missing_copper is tiny/medium, scratch is huge), so a
    # bucket mean mostly re-measures "which classes live here". Only this matrix
    # can separate "small objects are harder" from "the classes that happen to
    # be small are harder".
    cls_bucket: dict[str, dict[str, list[int, float, int]]] = {}
    for label, r in res["by_size"].items():
        if r is None or not len(r.classes):
            continue
        aps = np.asarray(r.ap)[:, 0]
        for c, npos, ap in zip(r.classes, r.n_pos, aps):
            cls_bucket.setdefault(names[int(c)], {})[label] = [int(npos), round(float(ap), 3), int(c)]

    return {
        "overall": dict(
            map50=round(res["overall"].map50, 4),
            map50_95=round(res["overall"].map50_95, 4),
            n_pred=res["n_pred"],
            n_gt=res["n_gt"],
            error_conf=error_conf,
            n_pred_at_error_conf=int(sum(len(p["cls"]) for p in at_thr)),
        ),
        "per_class": res["per_class"],
        "by_size": buckets,
        "by_size_by_class": cls_bucket,
        "by_size_min_cls_n": min_cls_n,
        "confusion": cm.tolist(),
        "typology": {k: v for k, v in typo.items() if k != "pairs"},
        "typology_pairs": [[list(k), v] for k, v in sorted(typo["pairs"].items(), key=lambda kv: -kv[1])],
        "operating_curve": curve,
        "bootstrap": ci,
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

    # Bootstrap CI table: without it a +0.05 jump on a 17-box class looks like
    # a result. The interval is what tells you whether the next experiment can
    # possibly detect the effect at this val-split size.
    if result.get("bootstrap"):
        b = result["bootstrap"]
        bo = b["overall"]
        parts += [
            "## 分类别 AP 与 bootstrap 95% 置信区间",
            "",
            f"按图片有放回重采样 {b['n_boot']} 次（α={b['alpha']}，{b['n_images']} 张 val 图）。"
            "重采样单位是**图片**不是框：同一张图里的多个缺陷不独立，"
            "同一块板的相邻帧更不独立，按框重采样会把区间算得过窄。",
            "",
            f"整体 mAP@0.5 = {bo['map50_point']:.3f}，95% CI "
            f"[{bo['map50_ci'][0]:.3f}, {bo['map50_ci'][1]:.3f}]，"
            f"半宽 ±{(bo['map50_ci'][1] - bo['map50_ci'][0]) / 2:.3f}；"
            f"mAP@0.5:0.95 = {bo['map50_95_point']:.3f}，95% CI "
            f"[{bo['map50_95_ci'][0]:.3f}, {bo['map50_95_ci'][1]:.3f}]。",
            "",
        ]
        rows = []
        main_ap = {int(r["cls"]): r["ap50"] for r in result["per_class"]}
        for cls, v in sorted(b["per_class"].items(), key=lambda kv: main_ap.get(int(kv[0]), 0.0), reverse=True):
            lo, hi = v["ap50_ci"]
            half = (hi - lo) / 2
            point = main_ap.get(int(cls), v["ap50_point"])
            inside = " ✓" if lo <= point <= hi else " ⚠"
            rows.append(
                [
                    names[int(cls)],
                    v["n_gt"],
                    f"{point:.3f}",
                    f"[{lo:.3f}, {hi:.3f}]{inside}",
                    f"±{half:.3f}",
                    f"{2 * half:.2f}",
                ]
            )
        parts += [
            _md_table(["类别", "GT 数", "AP50", "95% CI", "半宽", "可分辨的最小差"], rows),
            "",
            "**怎么用这张表**：两个实验在同一类别上的差，只有**大于最后一列**（两个 CI 基本不重叠）"
            "才值得当成效果。框数越少的类别半宽越大，这是 val 规模决定的，不是模型问题。"
            "所以「某个改动让 open 涨了 0.05」这类话，必须先看一眼 open 的可分辨差。"
            "AP50 列用的是主路径口径（与上面分类别表同源），区间由重采样的均值分布给出，"
            "两者估计器略有差异，点落在区间内即可放心；带 ⚠ 的说明该类别点估计在区间外，"
            "只能用来看相对宽度。",
            "",
        ]

    parts += [
        "## 按目标尺寸分桶",
        "",
        "桶边界是等效边长 sqrt(w·h)，单位是原图 300×300 的像素。"
        "分桶的 mAP 是对**桶内出现的每个类别**求平均，所以一个只有两三个框的类别拿到 AP 0，"
        "就能把一个桶的平均值拉低十几个点，看起来像「大目标更难」其实只是样本太少。"
        f"右两列就是为此设的：`样本≥{result['by_size_min_cls_n']}` 是只对桶内框数达到阈值的类别求平均。",
        "",
    ]
    rows = []
    thr_n = result["by_size_min_cls_n"]
    for label, v in result["by_size"].items():
        def _f(x):
            return "—" if x is None else f"{x:.3f}"

        rows.append(
            [
                label,
                v["n_gt"],
                v["n_cls"],
                v["min_cls_n"],
                _f(v["map50"]),
                v["n_cls_reliable"],
                _f(v["map50_reliable"]),
                _f(v["map50_95"]),
            ]
        )
    parts += [
        _md_table(
            ["尺寸桶", "GT 数", "有框类别", "最少类别框数", "AP50(全部类别)", f"样本≥{thr_n}", f"AP50(样本≥{thr_n})", "AP50-95(全部类别)"],
            rows,
        ),
        "",
    ]

    # Cross table: which class is hard, and whether it is hard at every size.
    rows = []
    for cls_name, per_b in result["by_size_by_class"].items():
        cells = []
        for label in M.SIZE_LABELS:
            v = per_b.get(label)
            cells.append("—" if v is None else f"{v[0]} / {v[1]:.2f}")
        rows.append([cls_name] + cells)
    if rows:
        parts += [
            "### 类别 × 尺寸桶（格子里是「框数 / AP50」）",
            "",
            "这张表才是判断「小目标更难」还是「小目标那一类更难」的地方。"
            "同一个类别在不同桶里的 AP50 变化，才是尺寸效应；行与行之间的差异是类别效应。",
            "",
            _md_table(["类别"] + list(M.SIZE_LABELS), rows),
            "",
        ]

    thr = o["error_conf"]
    parts += [f"## 混淆矩阵（IoU 0.5，置信度 ≥ {thr:.2f}）", ""]
    cm = result["confusion"]
    headers = [""] + list(names) + ["漏检"]
    rows = []
    for i, name in enumerate(list(names) + ["背景误报"]):
        rows.append([name] + cm[i])
    parts += [_md_table(headers, rows), ""]

    t = result["typology"]
    parts += [
        f"## 误报归因（置信度 ≥ {thr:.2f}）",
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
        # `parts` is a list of lines: append the rendered table as one block.
        # (`parts += some_str` would extend with single characters and shred it.)
        parts.append(_md_table(["真值", "预测", "次数"], [[names[a], names[b], n] for (a, b), n in top]))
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
