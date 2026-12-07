"""Run one experiment from ``configs/``.

    python scripts/run.py e0_baseline_s                 # full 3-seed run
    python scripts/run.py e2_scale_320 --quick          # 2 epochs, 8% of data
    python scripts/run.py e1_b_layerwise --dry-run      # show the resolved args
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Config files carry Chinese experiment notes; the default Windows console
# codepage would mangle them.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pcbdefect.train.runner import load_config, run_experiment  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="config name without .yaml, e.g. e0_baseline_s")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the seed list")
    parser.add_argument("--epochs", type=int, help="override epoch count")
    parser.add_argument("--fraction", type=float, help="train on this fraction of the split (debugging)")
    parser.add_argument("--quick", action="store_true", help="2 epochs, 8%% of data, single seed")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps(load_config(args.config), indent=2, ensure_ascii=False))
        return 0

    run_experiment(
        args.config,
        seeds=args.seeds,
        epochs=args.epochs,
        fraction=args.fraction,
        quick=args.quick,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
