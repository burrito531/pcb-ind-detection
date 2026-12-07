"""PCB-IND dataset audit and cleaning.

The 4.8k-image release ships with a handful of unusable annotations (degenerate
boxes, out-of-bounds centres).  Everything here is non-destructive: we only ever
read the release directory and write a cleaned mirror under ``data/clean``.
"""
from .audit import CLASSES, SPLITS, AuditReport, audit_split, audit_dataset
from .clean import clean_dataset, CleanReport

__all__ = [
    "CLASSES",
    "SPLITS",
    "AuditReport",
    "CleanReport",
    "audit_split",
    "audit_dataset",
    "clean_dataset",
]
