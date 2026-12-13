# -*- coding: utf-8 -*-
"""Unit tests for the E4b class-weighted loss.

Run directly (no pytest needed):  python tests/test_loss.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pcbdefect.train.loss import (  # noqa: E402
    _ClassWeightedBCE,
    class_frequencies,
    inverse_sqrt_weights,
)


def test_inverse_sqrt_weights_shape_and_normalisation():
    counts = np.array([1000.0, 250.0, 40.0, 0.0])
    w = inverse_sqrt_weights(counts)
    assert w.shape == counts.shape
    # mean over *present* classes is 1, so the weighting does not change the
    # overall scale of the classification loss (keeps it a single-variable test).
    assert abs(w[[0, 1, 2]].mean() - 1.0) < 1e-9, w
    # absent class must not be up-weighted to infinity
    assert w[3] == 1.0


def test_inverse_sqrt_weights_is_monotone():
    counts = np.array([1000.0, 100.0, 10.0])
    w = inverse_sqrt_weights(counts)
    assert w[0] < w[1] < w[2], w


def test_weighted_bce_equals_scaled_reference():
    torch.manual_seed(0)
    pred = torch.randn(2, 5, 3)  # batch, anchors, classes  (ultralytics score layout)
    target = (torch.rand(2, 5, 3) > 0.7).float()
    w = torch.tensor([0.5, 1.0, 2.0])
    got = _ClassWeightedBCE(w)(pred, target)
    ref = F.binary_cross_entropy_with_logits(pred, target, reduction="none") * w
    assert torch.allclose(got, ref, atol=1e-6), (got, ref)
    assert got.shape == pred.shape


def test_weighted_bce_actually_changes_the_sum():
    torch.manual_seed(1)
    pred = torch.zeros(1, 1, 4)
    target = torch.tensor([[[0.0, 0.0, 1.0, 1.0]]])  # rare class sits on the last two anchors
    plain = F.binary_cross_entropy_with_logits(pred, target, reduction="none").sum()
    weighted = _ClassWeightedBCE(torch.tensor([0.2, 1.0, 5.0, 5.0]))(pred, target).sum()
    assert not torch.isclose(plain, weighted), (plain, weighted)


def test_class_frequencies_counts_every_row():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n2 0.2 0.2 0.1 0.1\n", encoding="utf-8")
        (d / "b.txt").write_text("2 0.3 0.3 0.1 0.1\n", encoding="utf-8")
        (d / "empty.txt").write_text("", encoding="utf-8")
        counts = class_frequencies(d, 4)
        assert counts.tolist() == [1.0, 0.0, 2.0, 0.0], counts


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{len([n for n in globals() if n.startswith('test_')]) - failures} passed, {failures} failed")
    raise SystemExit(1 if failures else 0)
