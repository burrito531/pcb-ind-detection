"""pcbdefect: PCB surface-defect detection as an AOI candidate-verification module.

Layout
------
data/     dataset audit + cleaning (release is never mutated)
train/    config-driven training runs with seed control
eval/     size-bucketed AP, confusion matrices, error analysis
deploy/   ONNX / TensorRT export and end-to-end latency benchmarking
service/  the thin inference service that wraps a deployed engine
"""

__version__ = "0.1.0"

import os as _os

# On this 6 GB laptop GPU the default caching allocator fragments badly: a
# 20 MB allocation fails while 4.3 GB is reported free, and the trainer dies
# with "CUDA error: invalid resource handle" after ultralytics falls back to a
# CPU task-aligned assigner mid-step. Measured twice before the fix, zero
# failures after. Must be set before torch initialises CUDA, hence the package
# __init__ rather than a training script.
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
