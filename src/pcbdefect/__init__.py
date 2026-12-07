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
