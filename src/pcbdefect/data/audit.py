"""Read-only audit of a YOLO-format detection dataset.

Design goals
------------
* Never mutate the release directory.
* Report every problem with a *file + line* so a human can go fix it.
* Emit both a machine-readable JSON and a human-readable Markdown report.

The checks encode the failure modes we actually hit while building this project:
degenerate boxes (zero height / sub-pixel width), centres pushed outside the
image by the cropping tool, duplicate rows, and class ids outside the label map.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

CLASSES: tuple[str, ...] = (
    "mouse_bite",
    "missing_copper",
    "scratch",
    "spurious_copper",
    "copper_burr",
    "stain",
    "short",
    "open",
)
SPLITS: tuple[str, ...] = ("train", "val", "test")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# A box narrower/shorter than this many pixels is not learnable: after the
# letterbox to 640 it is sub-pixel, and IoU against it is numerically unstable.
MIN_SIDE_PX = 2.0
# Tolerance when checking whether a box pokes outside the image, in normalised
# units. AOI crops routinely clip a defect at the patch border, and a clipped
# box is still a valid label once clamped.
OOB_TOL = 1e-6


@dataclass(frozen=True)
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def w_px(self) -> float:
        return self.w * 100.0  # normalised -> fraction, scaled by caller

    def scaled(self, size: int) -> "Box":
        return Box(self.cls, self.cx, self.cy, self.w * size, self.h * size)


@dataclass
class Issue:
    path: str
    line: int
    kind: str
    detail: str


@dataclass
class AuditReport:
    root: Path
    image_size: Counter = field(default_factory=Counter)
    split_images: Counter = field(default_factory=Counter)
    split_boxes: Counter = field(default_factory=Counter)
    class_boxes: Counter = field(default_factory=Counter)          # per split
    class_boxes_total: Counter = field(default_factory=Counter)    # all splits
    class_side_px: dict[int, list[float]] = field(default_factory=lambda: defaultdict(list))
    box_sides_px: list[float] = field(default_factory=list)
    empty_labels: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)
    orphan_labels: list[str] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    duplicate_images_across_splits: int = 0
    duplicate_image_examples: list[list[str]] = field(default_factory=list)

    # -- derived -----------------------------------------------------------
    @property
    def issue_kinds(self) -> Counter:
        return Counter(i.kind for i in self.issues)

    @property
    def total_boxes(self) -> int:
        return sum(self.class_boxes_total.values())

    def size_quantiles(self) -> dict[str, float]:
        return _quantiles(self.box_sides_px)

    def to_json(self) -> dict:
        return {
            "root": str(self.root),
            "image_size": {f"{w}x{h}": n for (w, h), n in self.image_size.items()},
            "split_images": dict(self.split_images),
            "split_boxes": dict(self.split_boxes),
            "class_boxes": {
                split: {CLASSES[c]: n for (s, c), n in sorted(self.class_boxes.items()) if s == split}
                for split in SPLITS
            },
            "class_boxes_total": {CLASSES[k]: n for k, n in sorted(self.class_boxes_total.items())},
            "size_quantiles_px": self.size_quantiles(),
            "class_median_side_px": {
                CLASSES[k]: round(sorted(v)[len(v) // 2], 2)
                for k, v in sorted(self.class_side_px.items())
                if v
            },
            "empty_labels": self.empty_labels,
            "missing_labels": self.missing_labels,
            "orphan_labels": self.orphan_labels,
            "issues": [i.__dict__ for i in self.issues],
            "issue_kinds": dict(self.issue_kinds),
            "duplicate_images_across_splits": self.duplicate_images_across_splits,
            "duplicate_image_examples": self.duplicate_image_examples,
        }


def _group_split(rep: AuditReport) -> dict[str, Counter]:
    out: dict[str, Counter] = {}
    for split in SPLITS:
        out[split] = Counter({k: v for k, v in rep.class_boxes.items() if k[0] == split})
    return out


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    v = sorted(values)
    n = len(v)

    def q(p: float) -> float:
        return round(v[min(n - 1, int(n * p))], 2)

    return {"min": round(v[0], 2), "p10": q(0.10), "p25": q(0.25), "p50": q(0.50),
            "p75": q(0.75), "p90": q(0.90), "max": round(v[-1], 2), "n": n}


def _parse_line(raw: str) -> tuple[Box | None, str | None]:
    parts = raw.split()
    if len(parts) != 5:
        return None, f"expected 5 fields, got {len(parts)}"
    try:
        c = int(float(parts[0]))
        cx, cy, w, h = (float(x) for x in parts[1:])
    except ValueError:
        return None, "non-numeric field"
    return Box(c, cx, cy, w, h), None


def _label_paths(root: Path, split: str) -> Iterator[Path]:
    yield from sorted((root / "labels" / split).glob("*.txt"))


def _image_paths(root: Path, split: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    d = root / "images" / split
    if not d.is_dir():
        return out
    for p in d.iterdir():
        if p.suffix.lower() in IMG_EXTS:
            out[p.stem] = p
    return out


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image

        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def audit_split(root: Path, split: str, rep: AuditReport, want_sizes: bool = True) -> None:
    images = _image_paths(root, split)
    labels = {p.stem: p for p in _label_paths(root, split)}
    rep.split_images[split] = len(images)

    for stem in sorted(set(images) - set(labels)):
        rep.missing_labels.append(f"images/{split}/{images[stem].name}")
    for stem in sorted(set(labels) - set(images)):
        rep.orphan_labels.append(f"labels/{split}/{labels[stem].name}")

    # image geometry: a mixed-resolution release silently breaks letterbox maths
    if want_sizes:
        for stem, p in images.items():
            sz = _image_size(p)
            if sz is None:
                rep.issues.append(Issue(str(p), 0, "unreadable_image", "PIL failed to open"))
            else:
                rep.image_size[sz] += 1

    for stem, lp in sorted(labels.items()):
        raw = lp.read_text(encoding="utf-8", errors="replace")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            rep.empty_labels.append(f"labels/{split}/{lp.name}")
            continue

        seen: set[tuple] = set()
        for idx, line in enumerate(lines, start=1):
            box, err = _parse_line(line)
            if box is None:
                rep.issues.append(Issue(str(lp), idx, "malformed", err or ""))
                continue
            key = (box.cls, round(box.cx, 6), round(box.cy, 6),
                   round(box.w, 6), round(box.h, 6))
            if key in seen:
                rep.issues.append(Issue(str(lp), idx, "duplicate_row", "identical to an earlier row"))
                continue
            seen.add(key)

            if not 0 <= box.cls < len(CLASSES):
                rep.issues.append(Issue(str(lp), idx, "class_out_of_range",
                                        f"class={box.cls}, valid 0..{len(CLASSES) - 1}"))
                continue
            if box.w <= 0 or box.h <= 0:
                rep.issues.append(Issue(str(lp), idx, "degenerate",
                                        f"w={box.w:.6f} h={box.h:.6f}"))
                continue

            side = _image_side(root, split, stem)
            wpx, hpx = box.w * side, box.h * side
            if min(wpx, hpx) < MIN_SIDE_PX:
                rep.issues.append(Issue(str(lp), idx, "too_small",
                                        f"{wpx:.2f}x{hpx:.2f}px < {MIN_SIDE_PX}px"))
                continue

            x1, y1 = box.cx - box.w / 2, box.cy - box.h / 2
            x2, y2 = box.cx + box.w / 2, box.cy + box.h / 2
            if x1 < -OOB_TOL or y1 < -OOB_TOL or x2 > 1 + OOB_TOL or y2 > 1 + OOB_TOL:
                rep.issues.append(Issue(
                    str(lp), idx, "out_of_bounds",
                    f"x[{x1:.4f},{x2:.4f}] y[{y1:.4f},{y2:.4f}] not inside [0,1]"))

            rep.split_boxes[split] += 1
            rep.class_boxes[(split, box.cls)] += 1
            rep.class_boxes_total[box.cls] += 1
            rep.class_side_px[box.cls].append(min(wpx, hpx))
            rep.box_sides_px.append(min(wpx, hpx))


_SIDE_CACHE: dict[tuple, int] = {}


def _image_side(root: Path, split: str, stem: str) -> int:
    """Square patch side in pixels; the release is uniformly 300x300."""
    key = (str(root), split)
    if key in _SIDE_CACHE:
        return _SIDE_CACHE[key]
    images = _image_paths(root, split)
    if stem in images:
        sz = _image_size(images[stem])
        if sz:
            _SIDE_CACHE[key] = max(sz)
            return max(sz)
    _SIDE_CACHE[key] = 300
    return 300


def audit_dataset(root: Path) -> AuditReport:
    root = Path(root)
    rep = AuditReport(root=root)
    for split in SPLITS:
        audit_split(root, split, rep)
    _check_duplicates(root, rep)
    return rep


def _check_duplicates(root: Path, rep: AuditReport) -> None:
    """Hash image bytes; identical files across splits are silent leakage."""
    seen: dict[str, list[str]] = defaultdict(list)
    for split in SPLITS:
        for stem, p in _image_paths(root, split).items():
            try:
                seen[hashlib.md5(p.read_bytes()).hexdigest()].append(f"{split}/{p.name}")
            except OSError:
                continue
    dup = {h: v for h, v in seen.items() if len({x.split('/')[0] for x in v}) > 1}
    rep.duplicate_images_across_splits = len(dup)
    rep.duplicate_image_examples = list(dup.values())[:10]


def render_markdown(rep: AuditReport, source_note: str = "") -> str:
    q = rep.size_quantiles()
    lines: list[str] = []
    a = lines.append
    a("# 数据审计报告\n")
    if source_note:
        a(source_note + "\n")

    a("## 1. 规格\n")
    a("| 项 | 值 |\n|---|---|")
    a(f"| 数据集根目录 | `{rep.root}` |")
    a(f"| 图片尺寸 | {', '.join(f'{w}×{h}' for (w, h), _ in rep.image_size.most_common())} |")
    for split in SPLITS:
        a(f"| {split} | {rep.split_images[split]} 张图 / {rep.split_boxes[split]} 个框 |")
    a(f"| **合计** | **{sum(rep.split_images.values())} 张图 / {rep.total_boxes} 个框** |")
    a(f"| 平均框密度 | {rep.total_boxes / max(1, sum(rep.split_images.values())):.2f} 框/图 |\n")

    a("## 2. 完整性\n")
    a("| 检查项 | 结果 |\n|---|---|")
    a(f"| 有图无标签 | {len(rep.missing_labels)} |")
    a(f"| 有标签无图 | {len(rep.orphan_labels)} |")
    a(f"| 空标签文件（hard negative） | {len(rep.empty_labels)} |")
    a(f"| 跨 split 重复图片（md5） | **{rep.duplicate_images_across_splits}** |\n")
    if rep.duplicate_image_examples:
        a("重复样例：")
        for grp in rep.duplicate_image_examples:
            a(f"- {', '.join(grp)}")
        a("")
    if rep.missing_labels:
        a("<details><summary>有图无标签清单</summary>\n")
        for p in rep.missing_labels[:50]:
            a(f"- `{p}`")
        a("\n</details>\n")

    a("## 3. 标注问题\n")
    if not rep.issues:
        a("无。\n")
    else:
        a("| 类型 | 数量 |\n|---|---|")
        for kind, n in rep.issue_kinds.most_common():
            a(f"| `{kind}` | {n} |")
        a("")
        a("<details><summary>逐条明细</summary>\n")
        for i in rep.issues:
            a(f"- `{i.path}` 第 {i.line} 行 — **{i.kind}**：{i.detail}")
        a("\n</details>\n")

    a("## 4. 类别分布\n")
    a("| 类 | id | 框数 | 占比 | train | val | test |")
    a("|---|---|---|---|---|---|---|")
    total = max(1, rep.total_boxes)
    for cid, name in enumerate(CLASSES):
        n = rep.class_boxes_total.get(cid, 0)
        tr = rep.class_boxes.get(("train", cid), 0)
        va = rep.class_boxes.get(("val", cid), 0)
        te = rep.class_boxes.get(("test", cid), 0)
        a(f"| {name} | {cid} | {n} | {n / total * 100:.1f}% | {tr} | {va} | {te} |")
    a(f"| **合计** | | **{rep.total_boxes}** | 100% | "
      f"{rep.split_boxes['train']} | {rep.split_boxes['val']} | {rep.split_boxes['test']} |\n")

    counts = [rep.class_boxes_total.get(c, 0) for c in range(len(CLASSES))]
    if min(counts) > 0 and max(counts) > 0:
        a(f"**不平衡比（最多/最少）：{max(counts) / min(counts):.2f} : 1**"
          f"（{CLASSES[counts.index(max(counts))]} {max(counts)} vs "
          f"{CLASSES[counts.index(min(counts))]} {min(counts)}）\n")
        a("```")
        width = 40
        for cid, name in enumerate(CLASSES):
            n = counts[cid]
            bar = "█" * max(1, round(n / max(counts) * width))
            a(f"{name:<16}{n:>5}  {bar}")
        a("```\n")

    a("## 5. 框尺度\n")
    if q:
        a("| 统计量 | 等效边长 (px) |\n|---|---|")
        for k in ("min", "p10", "p25", "p50", "p75", "p90", "max"):
            a(f"| {k} | {q[k]} |")
        a("")
        small32 = sum(1 for s in rep.box_sides_px if s < 32)
        small16 = sum(1 for s in rep.box_sides_px if s < 16)
        a(f"- 等效边长 < 32px 的框：**{small32} / {len(rep.box_sides_px)} = "
          f"{small32 / len(rep.box_sides_px) * 100:.1f}%**")
        a(f"- 等效边长 < 16px 的框：**{small16} / {len(rep.box_sides_px)} = "
          f"{small16 / len(rep.box_sides_px) * 100:.1f}%**\n")

        a("各类中位等效边长：\n")
        a("| 类 | 中位边长 (px) | 最小 (px) | 框数 |")
        a("|---|---|---|---|")
        rows = []
        for cid, sides in rep.class_side_px.items():
            if not sides:
                continue
            s = sorted(sides)
            rows.append((s[len(s) // 2], CLASSES[cid], s[0], len(s)))
        for med, name, lo, n in sorted(rows, reverse=True):
            a(f"| {name} | {med:.1f} | {lo:.1f} | {n} |")
        a("")

    if rep.empty_labels:
        a("## 6. 待人工抽查的空标签\n")
        a(f"共 {len(rep.empty_labels)} 个。官方 README 说明数据含 hard negative，"
          "但需确认这些不是漏标。\n")
        a("<details><summary>清单</summary>\n")
        for p in rep.empty_labels:
            a(f"- `{p}`")
        a("\n</details>\n")

    return "\n".join(lines)


def write_reports(rep: AuditReport, out_dir: Path, source_note: str = "") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "data_audit.md"
    js = out_dir / "data_audit.json"
    md.write_text(render_markdown(rep, source_note), encoding="utf-8")
    js.write_text(json.dumps(rep.to_json(), ensure_ascii=False, indent=2), encoding="utf-8")

    csv = out_dir / "empty_label_review.csv"
    with csv.open("w", encoding="utf-8", newline="") as fh:
        fh.write("split,file,verdict\n")
        for p in rep.empty_labels:
            split = p.split("/")[1]
            stem = Path(p).stem
            fh.write(f"{split},{stem},\n")
    return md, js
