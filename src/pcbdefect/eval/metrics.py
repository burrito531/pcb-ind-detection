"""Detection metrics on slices the trainer never reports.

`ultralytics` prints one mAP per run. That number cannot answer the questions
this project asks: does a change help *small* defects, and are the remaining
errors localization failures or class confusion? Both need the same AP
machinery applied to a filtered subset, which is what lives here.

Two deliberate choices, both about not fooling ourselves:

1. Matching is greedy-by-confidence with one GT per prediction. Ultralytics'
   own matcher lets several predictions claim the same GT, which flatters
   dense scenes. Numbers here can therefore sit a little below the training
   log; `tests/test_eval.py` pins the intended behaviour instead of chasing
   the trainer's exact value.
2. Size buckets follow the COCO rule: a prediction matched to an out-of-range
   GT is *ignored* for that range, not counted as a false positive. Without
   that rule every large defect matched by a big box becomes an FP in the
   "tiny" bucket and AP_tiny collapses for the wrong reason.

Coordinates are xyxy in original image pixels throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

# IoU 0.50:0.05:0.95, matching what mAP@0.5:0.95 means everywhere else.
IOU_THRESHOLDS = np.round(np.arange(0.5, 1.0, 0.05), 2)

# Bucket edges on the equivalent side length sqrt(w*h), in original pixels.
# 16px is the point below which a 300x300 AOI patch has nothing left after
# being letterboxed into a 640 input; 32px is where the P3 stride stops having
# enough cells per object. Both edges come from the audit, not from COCO.
SIZE_EDGES = (16.0, 32.0, 64.0)
SIZE_LABELS = ("tiny:<16px", "small:16-32", "medium:32-64", "large:>=64")
SIZE_RANGES = tuple(
    (SIZE_EDGES[i - 1] if i else 0.0, SIZE_EDGES[i] if i < len(SIZE_EDGES) else np.inf)
    for i in range(len(SIZE_LABELS))
)


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of xyxy boxes. Returns an empty array for an empty input."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def side_px(boxes: np.ndarray) -> np.ndarray:
    """Equivalent side length sqrt(w*h) in pixels.

    Used instead of area for bucketing so the thresholds read as pixels. For
    the elongated `scratch` boxes this is the geometric mean, which is the
    point: a 300x10 scratch is not a "large object" in the sense that matters.
    """
    return np.sqrt(box_area(boxes))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between xyxy boxes, shape (len(a), len(b))."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def size_bucket(boxes: np.ndarray) -> np.ndarray:
    """Index into SIZE_LABELS for each box.

    `side="right"` makes the edges half-open exactly like SIZE_RANGES, so a box
    whose side is precisely 16 px lands in `small`, not in `tiny`.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.size and boxes.reshape(-1, 4).shape[0] * 4 != boxes.size:
        raise ValueError(f"size_bucket expects (n,4) boxes, got shape {boxes.shape}")
    s = side_px(boxes)
    idx = np.searchsorted(np.array(SIZE_EDGES), s, side="right")
    return idx.astype(np.int64)


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #
def match_boxes(
    iou: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    gt_cls: np.ndarray,
    thr: float,
    allow: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy one-to-one matching at a single IoU threshold.

    Predictions are consumed highest-confidence-first; each takes the best
    still-unclaimed ground truth, and only if the classes agree.

    Args:
        iou: (n_pred, n_gt) IoU matrix.
        conf: (n_pred,) confidences, decides the order.
        pred_cls: (n_pred,) predicted class ids.
        gt_cls: (n_gt,) ground-truth class ids.
        thr: IoU threshold.
        allow: optional (n_pred, n_gt) bool mask of which pairs may match.

    Returns:
        (n_pred,) int array of matched GT indices, -1 where unmatched.
    """
    n_pred, n_gt = iou.shape
    match = np.full(n_pred, -1, dtype=np.int64)
    if n_pred == 0 or n_gt == 0:
        return match
    taken = np.zeros(n_gt, dtype=bool)
    for i in np.argsort(-np.asarray(conf, dtype=np.float64), kind="stable"):
        cand = np.where(taken, -1.0, iou[i])
        if allow is not None:
            cand = np.where(allow[i] & ~taken, cand, -1.0)
        if cand.size == 0:
            continue
        j = int(np.argmax(cand))
        if cand[j] >= thr and pred_cls[i] == gt_cls[j]:
            match[i] = j
            taken[j] = True
    return match


def _flatten(preds: Sequence[dict], gts: Sequence[dict]):
    """Concatenate per-image arrays into one array plus an image index."""
    p_box, p_cls, p_conf, p_img = [], [], [], []
    g_box, g_cls, g_img = [], [], []
    for k, (p, g) in enumerate(zip(preds, gts)):
        b = np.asarray(p.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        c = np.asarray(p.get("cls", np.zeros(0)), dtype=np.int64).reshape(-1)
        s = np.asarray(p.get("conf", np.zeros(0)), dtype=np.float64).reshape(-1)
        p_box.append(b)
        p_cls.append(c)
        p_conf.append(s)
        p_img.append(np.full(len(b), k))
        gb = np.asarray(g.get("boxes", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        gc = np.asarray(g.get("cls", np.zeros(0)), dtype=np.int64).reshape(-1)
        g_box.append(gb)
        g_cls.append(gc)
        g_img.append(np.full(len(gb), k))
    cat = lambda xs, w=0: np.concatenate(xs) if xs else np.zeros((0, w))
    return (
        cat(p_box, 4),
        cat(p_cls),
        cat(p_conf),
        cat(p_img),
        cat(g_box, 4),
        cat(g_cls),
        cat(g_img),
    )


def _tp_matrix(
    p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img, iou_thrs, bucket: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """True-positive matrix (n_pred, n_thr) plus an 'ignored' mask.

    When `bucket` is given, ground truths outside the size range never serve as
    targets, and a prediction that would have matched one is flagged ignored
    instead of false positive -- the COCO area-range rule.
    """
    n_pred = len(p_box)
    tp = np.zeros((n_pred, len(iou_thrs)), dtype=bool)
    ignored = np.zeros(n_pred, dtype=bool)
    for k in np.unique(p_img) if n_pred else []:
        pm = p_img == k
        gm = g_img == k
        if not gm.any():
            continue
        iou = box_iou(p_box[pm], g_box[gm])
        if bucket is not None:
            side = side_px(g_box[gm])
            inside = (side >= bucket[0]) & (side < bucket[1])
        else:
            inside = np.ones(gm.sum(), dtype=bool)
        # allow must be (n_pred_in_image, n_gt_in_image); broadcast the per-GT
        # size mask across every prediction row.
        allow_inside = np.broadcast_to(inside[None, :], iou.shape)
        allow_outside = np.broadcast_to((~inside)[None, :], iou.shape)
        for t, thr in enumerate(iou_thrs):
            m = match_boxes(iou, p_conf[pm], p_cls[pm], g_cls[gm], thr, allow=allow_inside)
            tp[np.flatnonzero(pm)[m >= 0], t] = True
        if bucket is not None and not inside.all():
            m_out = match_boxes(iou, p_conf[pm], p_cls[pm], g_cls[gm], iou_thrs[0], allow=allow_outside)
            unmatched = ~tp[pm, 0]
            ignored[np.flatnonzero(pm)[unmatched & (m_out >= 0)]] = True
    return tp, ignored


# --------------------------------------------------------------------------- #
# AP
# --------------------------------------------------------------------------- #
@dataclass
class APResult:
    """Per-class AP at max-F1 operating point, plus aggregate scalars."""

    classes: np.ndarray
    ap: np.ndarray            # (n_cls, n_thr)
    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    n_pos: np.ndarray
    scales: np.ndarray        # (n_cls, n_thr)
    map50: float = 0.0
    map50_95: float = 0.0
    extra: dict = field(default_factory=dict)


def ap_per_class(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    nc: int = 8,
) -> APResult:
    """AP per class, delegating the curve integration to ultralytics.

    Delegating rather than reimplementing keeps these numbers comparable with
    the training log: same 101-point interpolation, same max-F1 operating
    point. If the import ever breaks, `_ap_per_class_numpy` produces the same
    shape of result.
    """
    tp = np.asarray(tp)
    if tp.ndim == 1:
        tp = tp[:, None]
    conf = np.asarray(conf, dtype=np.float64)
    pred_cls = np.asarray(pred_cls, dtype=np.int64)
    target_cls = np.asarray(target_cls, dtype=np.int64)

    if len(conf) == 0:
        # No predictions at all: every present class scores zero, but the
        # classes and their GT counts still have to be reported, otherwise a
        # run that predicts nothing looks like an empty table instead of a
        # total failure.
        classes = np.unique(target_cls).astype(np.int64)
        n_thr = tp.shape[1] if tp.ndim == 2 else 1
        zeros = np.zeros((len(classes), n_thr))
        return APResult(
            classes=classes,
            ap=zeros,
            precision=np.zeros(len(classes)),
            recall=np.zeros(len(classes)),
            f1=np.zeros(len(classes)),
            n_pos=np.array([(target_cls == c).sum() for c in classes], dtype=np.int64),
            scales=zeros,
        )

    try:
        from ultralytics.utils.metrics import ap_per_class as _uapi

        # Only the first seven returns are stable across ultralytics versions
        # (the rest are plot curves); pinning those keeps this working after an
        # upgrade.
        out = _uapi(tp, conf, pred_cls, target_cls, plot=False, names={i: str(i) for i in range(nc)})
        _tp, _fp, p, r, f1, ap, classes = out[:7]
    except Exception:  # pragma: no cover - only on a broken ultralytics install
        classes, ap, p, r, f1 = _ap_per_class_numpy(tp, conf, pred_cls, target_cls)

    n_pos = np.array([(target_cls == c).sum() for c in classes], dtype=np.int64)
    res = APResult(
        classes=np.asarray(classes, dtype=np.int64),
        ap=np.asarray(ap, dtype=np.float64).reshape(len(classes), -1),
        precision=np.asarray(p, dtype=np.float64),
        recall=np.asarray(r, dtype=np.float64),
        f1=np.asarray(f1, dtype=np.float64),
        n_pos=n_pos,
        scales=np.zeros((len(classes), len(ap[0]) if len(classes) else 0)),
    )
    if res.ap.size:
        res.map50 = float(res.ap[:, 0].mean())
        res.map50_95 = float(res.ap.mean(axis=1).mean())
    return res


def _ap_per_class_numpy(tp, conf, pred_cls, target_cls):
    """Fallback AP: 101-point interpolation at 0.5:0.95."""
    classes = np.unique(pred_cls) if len(pred_cls) else np.zeros(0, int)
    classes = np.unique(np.concatenate([classes, np.unique(target_cls)]))
    n_thr = tp.shape[1]
    ap = np.zeros((len(classes), n_thr))
    p_out = np.zeros(len(classes))
    r_out = np.zeros(len(classes))
    f1_out = np.zeros(len(classes))
    for ci, c in enumerate(classes):
        npos = int((target_cls == c).sum())
        for t in range(n_thr):
            m = pred_cls == c
            if not m.any() or npos == 0:
                continue
            order = np.argsort(-conf[m])
            tpc = np.cumsum(tp[m, t][order])
            fpc = np.cumsum(~tp[m, t][order])
            recall = tpc / (npos + 1e-16)
            precision = tpc / np.maximum(tpc + fpc, 1e-16)
            # monotone precision envelope then 101-point sampling
            precision = np.flip(np.maximum.accumulate(np.flip(precision)))
            xs = np.linspace(0, 1, 101)
            idx = np.clip(np.searchsorted(recall, xs, side="left"), 0, len(precision) - 1)
            ap[ci, t] = float(np.mean(precision[idx]))
            if t == 0:
                p_out[ci], r_out[ci] = precision[-1], recall[-1]
                f1_out[ci] = 2 * precision[-1] * recall[-1] / max(precision[-1] + recall[-1], 1e-16)
    return classes, ap, p_out, r_out, f1_out


def evaluate(
    preds: Sequence[dict],
    gts: Sequence[dict],
    nc: int = 8,
    iou_thrs: Sequence[float] = IOU_THRESHOLDS,
    by_size: bool = True,
) -> dict:
    """Full evaluation: overall AP, per-class AP, per-size-bucket AP.

    Args:
        preds: per-image dict with `boxes` (xyxy px), `cls`, `conf`.
        gts: per-image dict with `boxes`, `cls`.
        nc: number of classes, so absent classes are reported explicitly.
        iou_thrs: IoU thresholds for the 0.5:0.95 sweep.
        by_size: also evaluate the four size buckets.

    Returns:
        dict with `overall` (APResult), `per_class` (list of rows) and
        `by_size` (bucket label -> APResult or None when the bucket has no GT).
    """
    iou_thrs = np.asarray(iou_thrs, dtype=np.float64)
    p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img = _flatten(preds, gts)

    tp, _ = _tp_matrix(p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img, iou_thrs)
    overall = ap_per_class(tp, p_conf, p_cls, g_cls, nc=nc)

    per_class = []
    for i, c in enumerate(overall.classes):
        per_class.append(
            dict(
                cls=int(c),
                n_gt=int(overall.n_pos[i]),
                ap50=float(overall.ap[i, 0]),
                ap=float(overall.ap[i].mean()),
                precision=float(overall.precision[i]),
                recall=float(overall.recall[i]),
                f1=float(overall.f1[i]),
            )
        )

    buckets: dict[str, APResult | None] = {}
    if by_size:
        for label, rng in zip(SIZE_LABELS, SIZE_RANGES):
            tp_b, ignored = _tp_matrix(p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img, iou_thrs, bucket=rng)
            keep = ~ignored
            side = side_px(g_box)
            in_range = (side >= rng[0]) & (side < rng[1])
            if in_range.sum() == 0 or keep.sum() == 0:
                buckets[label] = None
                continue
            buckets[label] = ap_per_class(tp_b[keep], p_conf[keep], p_cls[keep], g_cls[in_range], nc=nc)

    return dict(overall=overall, per_class=per_class, by_size=buckets, n_pred=int(len(p_conf)), n_gt=int(len(g_cls)))


# --------------------------------------------------------------------------- #
# bootstrap confidence intervals
# --------------------------------------------------------------------------- #
def _ap_from_curve(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP, byte-for-byte the ultralytics convention.

    The main path delegates to ``ultralytics.utils.metrics.ap_per_class``, so this
    helper has to reproduce its AP *exactly*: a CI must bracket this estimator,
    otherwise the interval and the point estimate disagree for a reason that has
    nothing to do with sampling noise.

    The sentinel layout is the part that is easy to get wrong. 8.4.x appends
    ``recall[-1]`` **twice** -- once as a repeat point with precision 0 and once
    at recall 1.0 -- which is what makes a perfect single-box match score 0.995
    rather than 1.000. Dropping that repeated point (the older convention) gave
    +0.011 on this dataset and made the bootstrap point absurdly disagree with
    the main path, so `tests/test_eval.py` pins equality against ultralytics.
    """
    if recall.size == 0:
        return 0.0
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    mrec = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    # numpy 2.x removed np.trapz in favour of np.trapezoid; keep both working.
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.interp(x, mrec, mpre), x))


def bootstrap_ci(
    preds: Sequence[dict],
    gts: Sequence[dict],
    nc: int = 8,
    iou_thrs: Sequence[float] = IOU_THRESHOLDS,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Image-level bootstrap CI for overall and per-class AP.

    Why resample *images* and not detections: the val boxes are not independent
    -- one image brings all of its defects, and neighbouring frames of the same
    board carry the same physical defect. Resampling detections would pretend
    each box is an independent draw and produce intervals that are far too
    narrow. Resampling images keeps within-image correlation intact.

    Implementation note: matching is per-image and per-class, so it is computed
    once. Each bootstrap replicate then only reweights the fixed, conf-sorted
    detection lists by how many times each image was drawn. That turns 1000
    replicates into 1000 weighted cumulative sums instead of 1000 re-matches.
    """
    iou_thrs = np.asarray(iou_thrs, dtype=np.float64)
    p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img = _flatten(preds, gts)
    n_img = len(gts)
    if n_img == 0 or len(p_conf) == 0:
        return dict(n_boot=0, alpha=alpha, n_images=n_img, note="no predictions", overall={}, per_class={})

    tp, _ = _tp_matrix(p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img, iou_thrs)
    n_thr = tp.shape[1]

    # GT counts per image per class, as a dense (n_img, nc) matrix: it is
    # multiplied by the bootstrap multiplicities later.
    gt_count = np.zeros((n_img, nc), dtype=np.float64)
    for k, g in zip(g_img, g_cls):
        if 0 <= int(g) < nc:
            gt_count[int(k), int(g)] += 1.0

    rng = np.random.default_rng(seed)
    # weights[i, b] = how many times image i was drawn in replicate b
    idx = rng.integers(0, n_img, size=(n_boot, n_img))
    weights = np.zeros((n_boot, n_img), dtype=np.float64)
    for b in range(n_boot):
        weights[b] = np.bincount(idx[b], minlength=n_img)

    # Per-class, conf-sorted detection tables, built once.
    tables = []
    for c in range(nc):
        mask = p_cls == c
        if not mask.any():
            tables.append(None)
            continue
        order = np.argsort(-p_conf[mask], kind="stable")
        tables.append((tp[mask][order].astype(np.float64), p_img[mask][order]))

    def _ap_for(weight_row: np.ndarray) -> np.ndarray:
        """(nc, n_thr) AP matrix for one set of image multiplicities."""
        out = np.zeros((nc, n_thr), dtype=np.float64)
        for c, table in enumerate(tables):
            if table is None:
                continue
            tp_c, img_c = table
            npos = float(weight_row @ gt_count[:, c])
            if npos <= 0:
                continue
            wd = weight_row[img_c]
            cw = np.cumsum(wd)
            tp_cum = np.cumsum(tp_c * wd[:, None], axis=0)
            for t in range(n_thr):
                precision = tp_cum[:, t] / np.maximum(cw, 1e-16)
                if not tp_cum[:, t].any():
                    continue
                recall = tp_cum[:, t] / (npos + 1e-16)
                out[c, t] = _ap_from_curve(recall, precision)
        return out

    # Which classes count toward the mAP: those with at least one GT somewhere.
    present = gt_count.sum(axis=0) > 0

    # The point estimate is the *full sample* (all image weights 1), not the mean
    # over replicates: the bootstrap distribution of a non-linear statistic is
    # not centred on the estimate it is supposed to bracket, so averaging
    # replicates shifts the number by ~0.01 here and makes the CI table
    # disagree with the headline table.
    ap_point = _ap_for(np.ones(n_img, dtype=np.float64))
    ap_boot = np.zeros((nc, n_thr, n_boot), dtype=np.float64)
    for b in range(n_boot):
        ap_boot[:, :, b] = _ap_for(weights[b])

    map50_point = float(ap_point[present, 0].mean()) if present.any() else 0.0
    map95_point = float(ap_point[present, :].mean()) if present.any() else 0.0
    map50_b = np.array([
        ap_boot[present, 0, b].mean() if present.any() else 0.0 for b in range(n_boot)
    ])
    map95_b = np.array([
        ap_boot[present, :, b].mean() if present.any() else 0.0 for b in range(n_boot)
    ])

    def _ci(samples: np.ndarray) -> list[float]:
        lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
        return [round(float(lo), 4), round(float(hi), 4)]

    per_class = {}
    for c in np.flatnonzero(present):
        per_class[int(c)] = dict(
            ap50_point=round(float(ap_point[c, 0]), 4),
            ap50_ci=_ci(ap_boot[c, 0]),
            ap50_95_point=round(float(ap_point[c, :].mean()), 4),
            ap50_95_ci=_ci(ap_boot[c, :].mean(axis=0)),
            n_gt=int(gt_count[:, c].sum()),
        )

    return dict(
        n_boot=int(n_boot),
        alpha=float(alpha),
        n_images=int(n_img),
        iou_thrs=[float(t) for t in iou_thrs],
        overall=dict(
            map50_point=round(float(map50_point), 4),
            map50_ci=_ci(map50_b),
            map50_95_point=round(float(map95_point), 4),
            map50_95_ci=_ci(map95_b),
        ),
        per_class=per_class,
    )


# --------------------------------------------------------------------------- #
# confusion + error typology
# --------------------------------------------------------------------------- #
BACKGROUND = -1
MISSED = -2


def confusion_matrix(preds: Sequence[dict], gts: Sequence[dict], nc: int = 8, iou_thr: float = 0.5) -> np.ndarray:
    """(nc+1) x (nc+1) confusion matrix at one IoU threshold.

    Rows are ground truth (plus a `background` row for pure false alarms),
    columns are predictions (plus a `missed` column for undetected GT).
    """
    p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img = _flatten(preds, gts)
    cm = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    for k in range(max(len(preds), len(gts))):
        pm = p_img == k
        gm = g_img == k
        if not pm.any() and not gm.any():
            continue
        iou = box_iou(p_box[pm], g_box[gm])
        m = match_boxes(iou, p_conf[pm], p_cls[pm], g_cls[gm], iou_thr)
        pidx = np.flatnonzero(pm)
        for local, gi in enumerate(m):
            if gi >= 0:
                cm[g_cls[gm][gi], p_cls[pidx[local]]] += 1
            else:
                cm[nc, p_cls[pidx[local]]] += 1  # background -> class: false alarm
        for local in np.flatnonzero(~np.isin(np.arange(int(gm.sum())), m)):
            cm[g_cls[gm][local], nc] += 1  # class -> missed
    return cm


def error_typology(preds: Sequence[dict], gts: Sequence[dict], iou_thr: float = 0.5) -> dict:
    """Split every false positive into background / localization / class confusions.

    The point is to know whether a bad number is an *alarm* problem (nothing
    there), a *box* problem (found it, drew it wrong) or a *label* problem
    (found it, called it the wrong class) -- three different fixes.
    """
    p_box, p_cls, p_conf, p_img, g_box, g_cls, g_img = _flatten(preds, gts)
    counts = {"background": 0, "localization": 0, "class_confusion": 0, "total_fp": 0}
    pairs: dict[tuple[int, int], int] = {}
    for k in range(len(preds)):
        pm = p_img == k
        gm = g_img == k
        if not pm.any():
            continue
        iou = box_iou(p_box[pm], g_box[gm])
        m = match_boxes(iou, p_conf[pm], p_cls[pm], g_cls[gm], iou_thr)
        for local in np.flatnonzero(m < 0):
            counts["total_fp"] += 1
            if not gm.any():
                counts["background"] += 1
                continue
            best = int(np.argmax(iou[local]))
            biou = float(iou[local, best])
            bcls = int(g_cls[gm][best])
            if biou >= iou_thr:
                counts["class_confusion"] += 1
                pairs[(bcls, int(p_cls[pm][local]))] = pairs.get((bcls, int(p_cls[pm][local])), 0) + 1
            elif biou >= 0.1:
                counts["localization"] += 1
            else:
                counts["background"] += 1
    counts["pairs"] = pairs
    return counts


# --------------------------------------------------------------------------- #
# image-level operating curve (the AOI language)
# --------------------------------------------------------------------------- #
def image_level_curve(
    preds: Sequence[dict],
    gts: Sequence[dict],
    thresholds: Iterable[float] = (0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict]:
    """False-call / escape behaviour per confidence threshold.

    A patch is *called* when any prediction exceeds tau. That is how an AOI
    station sees it: one alert per ROI, not one per box, so the numbers that
    matter are how often a clean patch gets called (false call) and how often
    a defective patch slips through (escape).
    """

    def has_gt(g):
        return len(np.asarray(g.get("cls", np.zeros(0)))) > 0

    n_clean = sum(1 for g in gts if not has_gt(g))
    n_defect = len(gts) - n_clean
    rows = []
    for tau in thresholds:
        false_call = escape = clean_called = defect_called = 0
        for p, g in zip(preds, gts):
            conf = np.asarray(p.get("conf", np.zeros(0)), dtype=np.float64)
            called = bool(conf.size and conf.max() >= tau)
            if has_gt(g):
                defect_called += called
                escape += not called
            else:
                clean_called += called
                false_call += called
        rows.append(
            dict(
                tau=float(tau),
                false_call_rate=false_call / max(n_clean, 1),
                escape_rate=escape / max(n_defect, 1),
                recall_defect_patch=defect_called / max(n_defect, 1),
                n_clean=n_clean,
                n_defect=n_defect,
            )
        )
    return rows
