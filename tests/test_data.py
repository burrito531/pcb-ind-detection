"""Sanity tests for the data pipeline.

Run with either:  python -m pytest tests -q
                  python tests/test_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcbdefect.data import CLASSES  # noqa: E402
from pcbdefect.data.audit import _parse_line  # noqa: E402


def test_label_map_is_the_official_one():
    assert len(CLASSES) == 8
    assert CLASSES[0] == "mouse_bite"
    assert CLASSES[7] == "open"


def test_parse_rejects_short_rows():
    box, err = _parse_line("1 0.5 0.5 0.1")
    assert box is None and "expected 5 fields" in err


def test_parse_rejects_non_numeric():
    box, err = _parse_line("1 0.5 a 0.1 0.2")
    assert box is None and err == "non-numeric field"


def test_parse_accepts_valid_row():
    box, err = _parse_line("3 0.5 0.5 0.2 0.2")
    assert err is None and box.cls == 3 and box.w == 0.2


if __name__ == "__main__":
    # Runs without pytest installed so the repo works on a bare interpreter.
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"\n{len(tests)} passed")
