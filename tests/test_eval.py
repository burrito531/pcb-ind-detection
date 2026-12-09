"""Tests for the evaluation metrics.

These pin behaviour on hand-built cases where the right answer is obvious by
inspection -- one GT and one perfect box is AP 1.0, one GT and two boxes is
AP 0.5. If a refactor breaks the matching rule, these fail before a run wastes
three hours.

Run with either:  python -m pytest tests -q
                  python tests/test_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcbdefect.eval import metrics as M  # noqa: E402


def _img(boxes, cls, conf=None):
    p = {"boxes": np.asarray(boxes, dtype=float).reshape(-1, 4), "cls": np.asarray(cls, dtype=int)}
    p["conf"] = np.asarray(conf if conf is not None else np.full(len(p["cls"]), 0.9), dtype=float)
    return p


def _gt(boxes, cls):
    return {"boxes": np.asarray(boxes, dtype=float).reshape(-1, 4), "cls": np.asarray(cls, dtype=int)}


def test_iou_identity_and_disjoint():
    a = [[0, 0, 10, 10]]
    assert abs(M.box_iou(a, a)[0, 0] - 1.0) < 1e-9
    assert M.box_iou(a, [[20, 20, 30, 30]])[0, 0] == 0.0


def test_iou_half_overlap():
    # two 10x10 boxes offset by 5 in x: inter 50, union 150
    iou = M.box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0]
    assert abs(iou - 1 / 3) < 1e-6


def test_size_bucket_is_half_open_at_16():
    boxes = [[0, 0, 10, 10], [0, 0, 16, 16], [0, 0, 20, 20], [0, 0, 40, 40], [0, 0, 200, 200]]
    got = M.size_bucket(boxes).tolist()
    assert got == [0, 1, 1, 2, 3], got


def test_matching_is_one_to_one_and_conf_ordered():
    iou = np.array([[0.9], [0.95]])  # two predictions, one GT
    match = M.match_boxes(iou, np.array([0.2, 0.8]), np.array([1, 1]), np.array([1]), 0.5)
    assert match.tolist() == [-1, 0], "the lower-confidence duplicate must lose"


def test_matching_requires_class_agreement():
    match = M.match_boxes(np.array([[0.99]]), np.array([0.9]), np.array([1]), np.array([7]), 0.5)
    assert match.tolist() == [-1]


def test_perfect_single_box_gives_ap_near_one():
    # 0.995 rather than 1.000, and that is not a bug: AP is the trapezoid area
    # of the interpolated PR curve, and the curve is closed with precision 0 at
    # recall 1, shaving the last slice. Any value below ~0.99 means matching
    # broke.
    preds = [_img([[0, 0, 20, 20]], [1], [0.9])]
    gts = [_gt([[0, 0, 20, 20]], [1])]
    r = M.evaluate(preds, gts, nc=8)
    assert r["overall"].map50 > 0.99, r["overall"].map50
    assert r["overall"].map50_95 > 0.99


def test_duplicate_box_barely_moves_ap_but_shows_as_fp():
    # Worth pinning because it shapes how the report is read: AP integrates
    # precision over recall, and a duplicate next to a matched box costs almost
    # nothing (0.995 here). A run that doubles its false alarms can keep a
    # healthy mAP, which is exactly why the report also carries precision at
    # the max-F1 point and the FP typology.
    preds = [_img([[0, 0, 20, 20], [0, 0, 20, 20]], [1, 1], [0.9, 0.8])]
    gts = [_gt([[0, 0, 20, 20]], [1])]
    r = M.evaluate(preds, gts, nc=8)
    assert 0.99 < r["overall"].map50 < 1.0, r["overall"].map50
    assert r["overall"].precision[0] < 1.0, "precision must reveal the duplicate"
    t = M.error_typology(preds, gts)
    assert t["total_fp"] == 1 and t["class_confusion"] == 1


def test_missed_gt_gives_zero_ap():
    preds = [_img(np.zeros((0, 4)), [], [])]
    gts = [_gt([[0, 0, 20, 20]], [2])]
    r = M.evaluate(preds, gts, nc=8)
    assert r["overall"].map50 == 0.0
    assert r["per_class"][0]["n_gt"] == 1


def test_loose_box_at_iou_below_threshold_is_a_miss():
    preds = [_img([[10, 0, 30, 20]], [1], [0.9])]  # IoU 1/3 with the GT
    gts = [_gt([[0, 0, 20, 20]], [1])]
    r = M.evaluate(preds, gts, nc=8)
    assert r["overall"].map50 == 0.0


def test_size_bucket_evaluation_ignores_matches_to_other_sizes():
    # One large GT, matched by a prediction. For the tiny bucket that pair must
    # be ignored rather than counted, leaving the bucket undefined.
    preds = [_img([[0, 0, 200, 200]], [1], [0.9])]
    gts = [_gt([[0, 0, 200, 200]], [1])]
    r = M.evaluate(preds, gts, nc=8)
    assert r["by_size"]["tiny:<16px"] is None
    assert r["by_size"]["large:>=64"].map50 > 0.99


def test_confusion_matrix_has_background_and_missed_margins():
    preds = [_img([[0, 0, 20, 20], [100, 100, 120, 120]], [1, 3], [0.9, 0.8])]
    gts = [_gt([[0, 0, 20, 20]], [1])]
    cm = M.confusion_matrix(preds, gts, nc=8)
    assert cm[1, 1] == 1           # true positive
    assert cm[8, 3] == 1           # background row: false alarm of class 3
    assert cm.sum() == 2


def test_confusion_matrix_records_missed_gt():
    preds = [_img(np.zeros((0, 4)), [], [])]
    gts = [_gt([[0, 0, 20, 20]], [2])]
    cm = M.confusion_matrix(preds, gts, nc=8)
    assert cm[2, 8] == 1           # class 2 -> missed column


def test_error_typology_separates_three_failure_modes():
    preds = [
        _img([[0, 0, 20, 20]], [1], [0.9]),          # TP
        _img([[8, 0, 28, 20]], [1], [0.9]),          # IoU 0.33 -> localization
        _img([[0, 0, 20, 20]], [4], [0.9]),          # same box, wrong class
        _img([[500, 500, 520, 520]], [2], [0.9]),    # empty area -> background
    ]
    gts = [_gt([[0, 0, 20, 20]], [1]), _gt([[0, 0, 20, 20]], [1]), _gt([[0, 0, 20, 20]], [1]), _gt(np.zeros((0, 4)), [])]
    t = M.error_typology(preds, gts)
    assert t["total_fp"] == 3
    assert t["localization"] == 1
    assert t["class_confusion"] == 1
    assert t["background"] == 1
    assert t["pairs"] == {(1, 4): 1}


def test_image_level_curve_reports_false_calls_and_escapes():
    preds = [_img([[0, 0, 20, 20]], [1], [0.95]), _img([[0, 0, 20, 20]], [1], [0.2])]
    gts = [_gt([[0, 0, 20, 20]], [1]), _gt(np.zeros((0, 4)), [])]
    rows = {r["tau"]: r for r in M.image_level_curve(preds, gts, thresholds=(0.5, 0.1))}
    assert rows[0.5]["false_call_rate"] == 0.0
    assert rows[0.5]["escape_rate"] == 0.0
    assert rows[0.1]["false_call_rate"] == 1.0   # clean patch alerted at low tau


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\n{len(tests)} passed")
