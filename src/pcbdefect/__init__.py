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

# 6 GB card plus a Windows desktop that reserves ~1.7 GB. The caching allocator
# fragmented badly enough that a 20 MB allocation failed while 4.3 GB was
# reported free, and the step then died with "CUDA error: invalid resource
# handle" after ultralytics retried the task-aligned assigner on CPU.
#
# Caveat worth keeping visible: the first attempt was expandable_segments, and
# PyTorch on Windows does not support it --
# "expandable_segments not supported on this platform". The runs that passed
# afterwards were luck, not a fix. max_split_size_mb works everywhere and caps
# how aggressively cached blocks get split; that is the mitigation actually in
# force. If the crash returns, drop batch size before blaming the model.
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
