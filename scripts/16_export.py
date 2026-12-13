"""导出部署产物：PyTorch `.pt` → ONNX（→ TensorRT `engine`，需要 GPU）。

设计要点
--------
1. **导出即验证**：导出后立刻用同一个 importer 跑一遍 ONNX，和 `.pt` 的输出逐元素对齐
   （检测头输出是 (bs, 4+nc, anchors) 的原始张量，比较它而不是比较 NMS 后的框，
   因为 NMS 有排序与并列不确定性）。不一致就报错退出——不然"导出了但算错"会一路带到
   部署计时里，那个错还没人发现。
2. **FP16 只在 TensorRT 段做**（`--engine`）。ONNX 保持 FP32：ORT 在 CPU 上跑 FP16 要么慢
   要么不支持，而 CPU ORT 是我们唯一能在白天不占卡测出来的档位。
3. 引擎文件写进 `deploy/`，已被 `.gitignore` 忽略（体积大且与机器绑定），只提交
   `reports/deploy_*` 里的数字。

用法
----
    python scripts/16_export.py                         # E0 best.pt → ONNX(640, fp32)
    python scripts/16_export.py --imgsz 320             # 另一个输入尺寸
    python scripts/16_export.py --engine --half         # 额外导 TensorRT FP16（要 GPU，慢）
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_WEIGHTS = "runs/e0_baseline_s_s0/weights/best.pt"


def _random_input(imgsz: int, batch: int = 1) -> "np.ndarray":
    rng = np.random.default_rng(0)
    return rng.random((batch, 3, imgsz, imgsz), dtype=np.float32)


def _pt_raw_output(weights: Path, imgsz: int) -> "np.ndarray":
    """取 `.pt` 的检测头原始输出（NMS 之前）。"""
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    net = model.model.float().eval()
    if getattr(net, "end2end", False):
        raise SystemExit(
            "这个 checkpoint 是 end2end 模型（导出后含 NMS），原始输出的对齐方式不同。"
            "本项目用的是 YOLO11，不应走到这里；若换了模型请改本脚本。"
        )
    x = torch.from_numpy(_random_input(imgsz))
    with torch.no_grad():
        out = net(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return out.detach().cpu().numpy()


def _onnx_raw_output(onnx_path: Path, imgsz: int) -> "np.ndarray":
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: _random_input(imgsz)})[0]
    return np.asarray(out)


def export_onnx(weights: Path, imgsz: int, opset: int, out_dir: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=True,
        dynamic=False,
        half=False,
        device="cpu",  # 与 GPU 无关的导出路径，白天可以随便跑
    )
    src = Path(path)
    dst = out_dir / f"{weights.parent.parent.name}_{imgsz}.onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def export_engine(weights: Path, imgsz: int, half: bool, out_dir: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    path = model.export(format="engine", imgsz=imgsz, half=half, device=0)
    src = Path(path)
    dst = out_dir / f"{weights.parent.parent.name}_{imgsz}_{'fp16' if half else 'fp32'}.engine"
    shutil.copy2(src, dst)
    return dst


def check_alignment(weights: Path, onnx_path: Path, imgsz: int, tol: float = 2e-3) -> dict:
    """同输入下 `.pt` 与 ONNX 的原始检测头输出必须一致。"""
    a = _pt_raw_output(weights, imgsz)
    b = _onnx_raw_output(onnx_path, imgsz)
    if a.shape != b.shape:
        raise SystemExit(f"输出形状不一致：pt={a.shape} onnx={b.shape}")
    diff = np.abs(a - b)
    rel = float(diff.max() / (np.abs(a).max() + 1e-12))
    ok = rel <= tol
    print(f"  对齐检查：shape={a.shape} max_abs_diff={diff.max():.3e} rel={rel:.3e} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"ONNX 与 PyTorch 输出偏差过大（rel={rel:.3e} > {tol}），拒绝导出")
    return {"shape": list(a.shape), "max_abs_diff": float(diff.max()), "rel": rel, "tolerance": tol}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--engine", action="store_true", help="额外导 TensorRT（需要 GPU，单卡约 1~3 分钟）")
    ap.add_argument("--half", action="store_true", help="TensorRT 用 FP16（仅 --engine 时有意义）")
    ap.add_argument("--out-dir", default="deploy")
    ap.add_argument("--skip-align", action="store_true")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = REPO_ROOT / weights
    if not weights.exists():
        raise SystemExit(f"权重不存在：{weights}")
    out_dir = REPO_ROOT / args.out_dir

    print(f"== 导出 {weights} (imgsz={args.imgsz}, opset={args.opset})")
    t0 = time.perf_counter()
    onnx_path = export_onnx(weights, args.imgsz, args.opset, out_dir)
    dt = time.perf_counter() - t0
    size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"  ONNX -> {onnx_path}  ({size_mb:.1f} MB, {dt:.1f}s)")

    result = {"weights": str(weights.relative_to(REPO_ROOT)), "imgsz": args.imgsz, "onnx": str(onnx_path.relative_to(REPO_ROOT)), "onnx_mb": round(size_mb, 2)}
    if not args.skip_align:
        result["alignment"] = check_alignment(weights, onnx_path, args.imgsz)

    if args.engine:
        print(f"== 导出 TensorRT（half={args.half}，需要 GPU）")
        t0 = time.perf_counter()
        engine = export_engine(weights, args.imgsz, args.half, out_dir)
        print(f"  engine -> {engine}  ({engine.stat().st_size / 1024 / 1024:.1f} MB, {time.perf_counter() - t0:.1f}s)")
        result["engine"] = str(engine.relative_to(REPO_ROOT))

    import json

    meta = REPO_ROOT / "reports" / f"deploy_meta_{args.imgsz}.json"
    meta.parent.mkdir(exist_ok=True)
    meta.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"== 元数据写入 {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
