# -*- coding: utf-8 -*-
"""Class-frequency rebalancing for the loss (E4b).

Why this lives here and not in a config flag
--------------------------------------------
Ultralytics builds the detection loss inside ``BaseTrainer._setup_train``::

    unwrap_model(self.model).criterion = unwrap_model(self.model).init_criterion()

and ``v8DetectionLoss`` hardcodes::

    self.bce = nn.BCEWithLogitsLoss(reduction="none")

There is no argument to pass class weights through ``model.train()``. So we
subclass the trainer and swap that one attribute *after* the parent has built
the criterion. Everything else (task-aligned assignment, box/dfl loss, the
normalisation by ``target_scores_sum``) is left exactly as upstream, which
keeps the comparison against E0 honest: only the per-class weighting of the
classification term changes.

Form of the weight
------------------
``w_c = mean(freq) / freq_c`` would be full inverse frequency and over-corrects
rare classes that are also visually ambiguous (``open`` vs ``short`` differ by a
single thin bridge; up-weighting those mistakes trains the model to be
confident about the wrong thing). ``w_c = 1 / sqrt(freq_c)`` is the compromise
used in most long-tail detection work, and we normalise it so the mean weight is
1 -- otherwise changing the weights also changes the effective learning rate of
the classification loss and the experiment stops being a single-variable test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def class_frequencies(labels_dir: str | Path, nc: int) -> np.ndarray:
    """Count GT boxes per class over every label file in ``labels_dir``."""
    counts = np.zeros(nc, dtype=np.float64)
    for path in Path(labels_dir).glob("*.txt"):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c = int(float(parts[0]))
            if 0 <= c < nc:
                counts[c] += 1
    return counts


def inverse_sqrt_weights(counts: np.ndarray, normalize: bool = True) -> np.ndarray:
    """``w_c ∝ 1 / sqrt(freq_c)`` with mean weight 1 (classes with 0 GT get 1)."""
    counts = np.asarray(counts, dtype=np.float64)
    w = np.ones_like(counts)
    present = counts > 0
    w[present] = 1.0 / np.sqrt(counts[present])
    if normalize and present.any():
        w[present] *= present.sum() / w[present].sum()
    return w


class _ClassWeightedBCE:
    """Drop-in replacement for ``nn.BCEWithLogitsLoss(reduction='none')``.

    ``v8DetectionLoss`` calls ``self.bce(pred_scores, target_scores).sum()``, so
    returning per-element loss is all that is required. The weight vector
    broadcasts over the class dimension (the last axis of the score tensor).
    """

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        return loss * self.weight.to(device=loss.device, dtype=loss.dtype)

    # keep a repr that shows up in logs / tracebacks
    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"_ClassWeightedBCE(w={self.weight.detach().cpu().numpy().round(3).tolist()})"


def make_weighted_trainer(weight: np.ndarray):
    """Return a DetectionTrainer subclass whose cls loss is class-weighted."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    w = torch.as_tensor(weight, dtype=torch.float32)

    class _ClassWeightedTrainer(DetectionTrainer):
        def _setup_train(self):  # upstream signature takes no args in 8.4.x
            super()._setup_train()
            model = unwrap_model(self.model)
            # 8.4.x builds the criterion lazily inside ``DetectionModel.loss()``
            # (``if self.criterion is None: self.criterion = self.init_criterion()``),
            # so we materialise it here and also wrap ``init_criterion`` in case a
            # resume/EMA path recreates it later. BCEWithLogitsLoss exposes no
            # per-class weight, so only that one attribute is replaced; the
            # surrounding ``.sum() / target_scores_sum`` is untouched.
            orig_init = model.init_criterion

            def _patched_init(*args, **kwargs):
                crit = orig_init(*args, **kwargs)
                crit.bce = _ClassWeightedBCE(w)
                return crit

            model.init_criterion = _patched_init
            model.criterion = _patched_init()
            try:
                import json

                (Path(self.save_dir) / "cls_weight.json").write_text(
                    json.dumps({"weight": [float(x) for x in w]}, indent=2), encoding="utf-8"
                )
            except Exception:  # pragma: no cover - never fail a run over bookkeeping
                pass

    return _ClassWeightedTrainer
