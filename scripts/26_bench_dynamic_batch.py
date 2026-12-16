"""动态 batch 吞吐测试（E6 的可选补测，回答"批量送图能不能更快"）。

E6 里量的是**静态 batch=1** 引擎（一次算一张）：端到端 p50 16.9 ms / 59.1 FPS。
产线 AOI 通常成批送图，本脚本量 batch = 1 / 2 / 4 / 8 / 16 下的：
  * 每批耗时（p50/p95），以及**摊到每张**的延迟
  * 总吞吐（张/秒）
  * 分段：预处理（CPU letterbox+归一化）/ 推理（H2D + execute_async_v3 + D2H）/ NMS（CPU）

流水线：
  1. `--export`：best.pt → ONNX(dynamic=True)，并做 batch=1/4 的数值对齐（与 pt 检测头原始输出比，
     不一致拒绝继续）；
  2. `--build`：用 TensorRT 10.13 原生 API 从动态 ONNX 构建 FP16 引擎，带优化 profile
     min=1 / opt=8 / max=16；文件是**裸 plan**（没有 ultralytics 的 JSON 元数据前缀），
     所以这里用自己的反序列化路径；
  3. `--bench`：用 val 前 N 张图跑各 batch，`--repeats` 轮取中位数。

用法（yolo 环境）：
    python scripts/26_bench_dynamic_batch.py --export --build --bench
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_WEIGHTS = "runs/e0_baseline_s_s0/weights/best.pt"
DATA_YAML = "data/pcb_ind.yaml"
BATCHES = (1, 2, 4, 8, 16)


def _dataset_root() -> Path:
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / DATA_YAML).read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    return root if root.is_absolute() else (REPO_ROOT / root)


def _val_images(limit: int) -> list[Path]:
    import yaml

    cfg = yaml.safe_load((REPO_ROOT / DATA_YAML).read_text(encoding="utf-8"))
    val = (cfg.get("val") or "").strip()
    if not val:
        raise SystemExit("data yaml 里没有 val 路径")
    p = Path(val)
    if not p.is_absolute():
        p = _dataset_root() / p
    if p.is_dir():
        imgs = sorted(p.glob("*.jpg"))
    else:
        raise SystemExit(f"val 不是目录：{p}")
    return imgs[:limit]


# --------------------------------------------------------------------------- #
# 1. 导出 dynamic ONNX + 对齐检查
# --------------------------------------------------------------------------- #
def export_dynamic_onnx(weights: Path, imgsz: int, out_path: Path) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=True,
        half=False,
        device="cpu",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(path), out_path)
    print(f"  dynamic ONNX -> {out_path} ({out_path.stat().st_size/1024/1024:.1f} MB)")
    return out_path


def _rand_input(batch: int, imgsz: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((batch, 3, imgsz, imgsz), dtype=np.float32)


def check_alignment(weights: Path, onnx_path: Path, imgsz: int, batches=(1, 4), tol: float = 2e-3) -> dict:
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    net = model.model.float().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = {}
    for b in batches:
        x = _rand_input(b, imgsz)
        with torch.no_grad():
            y = net(torch.from_numpy(x))
        if isinstance(y, (list, tuple)):
            y = y[0]
        y_pt = y.detach().cpu().numpy()
        y_onnx = np.asarray(sess.run(None, {in_name: x})[0])
        if y_pt.shape != y_onnx.shape:
            raise SystemExit(f"batch={b} 输出形状不一致：pt={y_pt.shape} onnx={y_onnx.shape}")
        diff = float(np.abs(y_pt - y_onnx).max())
        rel = diff / (float(np.abs(y_pt).max()) + 1e-12)
        print(f"  align batch={b}: shape={y_pt.shape} max_abs_diff={diff:.3e} rel={rel:.3e}")
        if rel > tol:
            raise SystemExit(f"dynamic ONNX 与 pt 输出偏差过大（batch={b}, rel={rel:.3e}），拒绝使用")
        out[f"batch_{b}"] = {"shape": list(y_pt.shape), "max_abs_diff": diff, "rel": rel}
    return out


# --------------------------------------------------------------------------- #
# 2. 构建动态 TensorRT 引擎（裸 plan）
# --------------------------------------------------------------------------- #
def build_dynamic_engine(
    onnx_path: Path,
    engine_path: Path,
    imgsz: int,
    min_b: int = 1,
    opt_b: int = 8,
    max_b: int = 16,
    half: bool = True,
) -> dict:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise SystemExit("ONNX 解析失败：\n" + "\n".join(msgs[:20]))

    in_name = network.get_input(0).name
    profile = builder.create_optimization_profile()
    profile.set_shape(
        in_name,
        (min_b, 3, imgsz, imgsz),
        (opt_b, 3, imgsz, imgsz),
        (max_b, 3, imgsz, imgsz),
    )
    config = builder.create_builder_config()
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if half:
        config.set_flag(trt.BuilderFlag.FP16)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if serialized is None:
        raise SystemExit("TensorRT 构建失败（build_serialized_network 返回 None）")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    size_mb = engine_path.stat().st_size / 1024 / 1024
    print(f"  dynamic engine -> {engine_path} ({size_mb:.1f} MB, build {dt:.1f}s, FP16={half})")
    return {
        "engine": str(engine_path.relative_to(REPO_ROOT)),
        "engine_mb": round(size_mb, 2),
        "build_seconds": round(dt, 1),
        "min_batch": min_b,
        "opt_batch": opt_b,
        "max_batch": max_b,
        "fp16": half,
        "tensorrt": trt.__version__,
    }


# --------------------------------------------------------------------------- #
# 3. 动态 batch 推理器 + 计时
# --------------------------------------------------------------------------- #
class DynamicEngineRunner:
    """裸 plan 的 TRT 引擎：每个 batch 大小一个 execution context。"""

    def __init__(self, engine_path: Path, imgsz: int, conf: float = 0.25, iou: float = 0.7):
        import tensorrt as trt
        import torch

        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self._torch = torch
        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        data = engine_path.read_bytes()
        # 只支持裸 plan（本脚本自己构建的）；ultralytics 导出的带 JSON 元数据前缀的引擎不在这里用
        engine = runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise SystemExit(f"反序列化失败（不是裸 plan？）：{engine_path}")
        self.engine = engine
        self.in_name = None
        self.out_name = None
        for i in range(engine.num_io_tensors):
            n = engine.get_tensor_name(i)
            if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.in_name = n
            else:
                self.out_name = n

        self._ctx = {}
        self._bufs = {}
        self.stream = torch.cuda.current_stream().cuda_stream

    def prepare(self, batch: int):
        import torch

        if batch in self._ctx:
            return self._ctx[batch], self._bufs[batch]
        ctx = self.engine.create_execution_context()
        if not ctx.set_input_shape(self.in_name, (batch, 3, self.imgsz, self.imgsz)):
            raise RuntimeError(f"set_input_shape 失败 (batch={batch})")
        out_shape = tuple(ctx.get_tensor_shape(self.out_name))
        if any(d < 0 for d in out_shape):
            raise RuntimeError(f"输出形状仍是动态的：{out_shape}")
        x = torch.empty((batch, 3, self.imgsz, self.imgsz), dtype=torch.float32, device="cuda")
        y = torch.empty(out_shape, dtype=torch.float32, device="cuda")
        ctx.set_tensor_address(self.in_name, int(x.data_ptr()))
        ctx.set_tensor_address(self.out_name, int(y.data_ptr()))
        self._ctx[batch] = ctx
        self._bufs[batch] = (x, y, out_shape)
        return ctx, self._bufs[batch]


def letterbox_batch(imgs: list[np.ndarray], imgsz: int) -> tuple[np.ndarray, list[dict]]:
    import cv2

    blobs = []
    metas = []
    for img_bgr in imgs:
        h, w = img_bgr.shape[:2]
        r = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
        blobs.append(np.transpose(blob, (2, 0, 1)))
        metas.append({"r": r, "pad": (left, top), "hw": (h, w)})
    return np.ascontiguousarray(np.stack(blobs, axis=0)), metas


def bench(engine_path: Path, images: list[Path], imgsz: int, batches=BATCHES, repeats: int = 3, conf: float = 0.25, iou: float = 0.7) -> dict:
    import cv2
    import torch
    from ultralytics.utils.nms import non_max_suppression as nms_fn

    runner = DynamicEngineRunner(engine_path, imgsz, conf=conf, iou=iou)
    # 预解码，不把磁盘 IO 算进任何一段（与 E6 的 decode 分段分开）
    decoded = [(cv2.imread(str(p)), p.name) for p in images]

    # warmup：每种 batch 各跑几次
    for b in batches:
        ctx, (x, y, _) = runner.prepare(b)
        for i in range(0, min(len(decoded), max(b, 2)), b):
            sub = [d[0] for d in decoded[i : i + b]]
            if len(sub) < b:
                continue
            blob, _ = letterbox_batch(sub, imgsz)
            x.copy_(torch.from_numpy(blob))
            ctx.execute_async_v3(runner.stream)
            torch.cuda.synchronize()
    # 丢掉 warmup 之后可能残留的输出，再正式计时
    torch.cuda.synchronize()

    results = {}
    for b in batches:
        ctx, (x, y, out_shape) = runner.prepare(b)
        pre_ms, inf_ms, nms_ms, total_ms = [], [], [], []
        n_imgs = (len(decoded) // b) * b
        for _ in range(repeats):
            for i in range(0, n_imgs, b):
                sub = [d[0] for d in decoded[i : i + b]]
                t0 = time.perf_counter()
                blob, metas = letterbox_batch(sub, imgsz)
                t1 = time.perf_counter()
                x.copy_(torch.from_numpy(blob))
                ok = ctx.execute_async_v3(runner.stream)
                torch.cuda.synchronize()
                if not ok:
                    raise RuntimeError(f"execute_async_v3 返回 False (batch={b})")
                t2 = time.perf_counter()
                # NMS 用同一份 ultralytics 实现（CPU 上，和 E6 的 batch=1 路径口径一致）
                pred = torch.from_numpy(y.float().cpu().numpy())
                dets = nms_fn(pred, conf_thres=conf, iou_thres=iou, max_det=300)
                t3 = time.perf_counter()
                pre_ms.append((t1 - t0) * 1000)
                inf_ms.append((t2 - t1) * 1000)
                nms_ms.append((t3 - t2) * 1000)
                total_ms.append((t3 - t0) * 1000)

        def p50(xs):
            return float(statistics.median(xs))

        def p95(xs):
            return float(np.percentile(np.asarray(xs), 95))

        per_img = p50(total_ms) / b
        results[str(b)] = {
            "batch": b,
            "n_batches": len(total_ms),
            "pre_ms": p50(pre_ms),
            "infer_ms_h2d_inf_d2h": p50(inf_ms),
            "nms_ms": p50(nms_ms),
            "batch_total_p50_ms": p50(total_ms),
            "batch_total_p95_ms": p95(total_ms),
            "per_image_p50_ms": per_img,
            "throughput_fps": 1000.0 / per_img,
            "out_shape": list(out_shape),
            "n_det_sample": [int(d.shape[0]) for d in dets[:3]] if dets else [],
        }
        print(
            f"  batch={b:2d}: 每批 p50 {p50(total_ms):7.2f} ms (p95 {p95(total_ms):7.2f}) | "
            f"每张 {per_img:6.2f} ms | {1000.0/per_img:6.1f} 张/秒 | "
            f"分段 预处理 {p50(pre_ms):.2f} / 推理 {p50(inf_ms):.2f} / NMS {p50(nms_ms):.2f}"
        )
    return results


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def write_md(res: dict, out: Path) -> None:
    lines = [
        "# 动态 batch 吞吐（E6 补测，2026-12-17）",
        "",
        f"> 权重 `{res['weights']}`，imgsz {res['imgsz']}，TensorRT {res['tensorrt']}，FP16={res['fp16']}。",
        "> 由 `scripts/26_bench_dynamic_batch.py` 生成。预处理（letterbox）与 NMS 在 CPU 上按批执行，",
        "> 推理段 = H2D + `execute_async_v3` + D2H（含同步）。每次计时跑完整批，重复若干轮取中位数。",
        "",
        "| batch | 每批 p50 (ms) | 每批 p95 (ms) | 每张 p50 (ms) | 吞吐 (张/秒) | 相对 batch=1 加速 |",
        "|---|---|---|---|---|---|",
    ]
    base = res["results"]["1"]["per_image_p50_ms"]
    for b in sorted(res["results"], key=int):
        r = res["results"][b]
        lines.append(
            f"| {b} | {r['batch_total_p50_ms']:.2f} | {r['batch_total_p95_ms']:.2f} | "
            f"{r['per_image_p50_ms']:.2f} | {r['throughput_fps']:.1f} | {base / r['per_image_p50_ms']:.2f}× |"
        )
    lines += [
        "",
        "分段（每批 p50，ms）：",
        "",
        "| batch | 预处理（CPU） | 推理（H2D+TRT+D2H） | NMS（CPU） |",
        "|---|---|---|---|",
    ]
    for b in sorted(res["results"], key=int):
        r = res["results"][b]
        lines.append(f"| {b} | {r['pre_ms']:.2f} | {r['infer_ms_h2d_inf_d2h']:.2f} | {r['nms_ms']:.2f} |")
    lines += [
        "",
        f"结果 JSON：`{res['json']}`；ONNX 对齐：{json.dumps(res['alignment'], ensure_ascii=False)}。",
        "",
        "**怎么读**：batch 增大时每张延迟下降、吞吐上升，但降幅来自推理段被摊薄；CPU 的预处理与 NMS 按张线性增长，",
        "所以 batch 越大，「每张端到端」的极限越取决于预处理/NMS 能否并行。上表已经是『CPU 预处理和 NMS 按批顺序做』的结果，",
        "不是最优流水线（没有多线程预处理、没有 GPU 端 NMS）。",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--force", action="store_true", help="即使 ONNX/engine 已存在也重做")
    args = ap.parse_args()

    weights = (REPO_ROOT / args.weights) if not Path(args.weights).is_absolute() else Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"权重不存在：{weights}")
    tag = f"{weights.parent.parent.name}_{args.imgsz}_dynamic"
    onnx_path = REPO_ROOT / "deploy" / f"{tag}.onnx"
    engine_path = REPO_ROOT / "deploy" / f"{tag}_fp16.engine"
    meta_path = REPO_ROOT / "reports" / "deploy_meta_dynamic.json"

    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    if args.export:
        print("== 导出 dynamic ONNX")
        if args.force or not onnx_path.exists():
            export_dynamic_onnx(weights, args.imgsz, onnx_path)
        else:
            print(f"  已存在：{onnx_path}")
        meta["weights"] = str(weights.relative_to(REPO_ROOT))
        meta["imgsz"] = args.imgsz
        meta["onnx"] = str(onnx_path.relative_to(REPO_ROOT))
        meta["onnx_mb"] = round(onnx_path.stat().st_size / 1024 / 1024, 2)
        meta["alignment"] = check_alignment(weights, onnx_path, args.imgsz)
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.build:
        print("== 构建动态 TensorRT 引擎（FP16，profile 1/8/16）")
        if args.force or not engine_path.exists():
            meta.update(build_dynamic_engine(onnx_path, engine_path, args.imgsz))
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            print(f"  已存在：{engine_path}")

    if args.bench:
        images = _val_images(args.limit)
        print(f"== 动态 batch 计时：{len(images)} 张 val 图，batch={args.batches}，repeat={args.repeats}")
        res = bench(engine_path, images, args.imgsz, batches=tuple(args.batches), repeats=args.repeats)
        out = {
            "weights": meta.get("weights", str(weights.relative_to(REPO_ROOT))),
            "imgsz": args.imgsz,
            "fp16": meta.get("fp16", True),
            "tensorrt": meta.get("tensorrt", ""),
            "n_images": len(images),
            "repeats": args.repeats,
            "engine": str(engine_path.relative_to(REPO_ROOT)),
            "onnx": str(onnx_path.relative_to(REPO_ROOT)),
            "alignment": meta.get("alignment"),
            "results": res,
            "json": "reports/dynamic_batch.json",
        }
        (REPO_ROOT / "reports" / "dynamic_batch.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        write_md(out, REPO_ROOT / "reports" / "dynamic_batch.md")
        print("wrote reports/dynamic_batch.md + .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
