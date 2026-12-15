"""端到端分段计时 + 工作点（τ）扫描。

为什么不像论文那样只报"单张推理 ms"
------------------------------------
AOI 工位的时间预算里，模型推理只是其中一段。真正的节拍是：

    解码 → 预处理(letterbox/归一化) → 推理 → NMS → 阈值判定

在 300×300 的源图上，**预处理与 NMS 的占比并不小**（letterbox 放大到 640、8400 个候选框的
NMS），只报推理时间会把真实节拍说小一半。所以本脚本按段计时，并同时给 p50 与 p95——
产线关心的是"最慢那几张会不会堵线"，平均值骗人。

第二个产物是 τ 扫描：AOI 不是每张图都要 mAP，它要的是
"给一个误报率上限，能抓到多少真缺陷"。所以按 patch 级（一张 ROI 只要有一个框超阈值就算报警）
输出 false_call_rate / escape_rate / recall_defect_patch，直接对应产线的双阈值设计：

    conf > τ_high  → 自动判定
    conf < τ_low   → 转人工

用法
----
    python scripts/17_bench_deploy.py --backend onnx --imgsz 640 --n 60
    python scripts/17_bench_deploy.py --backend pt --device 0 --n 100     # 需要 GPU
    python scripts/17_bench_deploy.py --backend engine --device 0 --n 100  # 需要 GPU + 已导 engine
    python scripts/17_bench_deploy.py --backend onnx --tau-sweep          # 全 val 扫描
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcbdefect.eval.metrics import image_level_curve  # noqa: E402


# --------------------------------------------------------------------------- #
# 图像列表
# --------------------------------------------------------------------------- #
def _val_images(dataset_yaml: Path, split: str, limit: int | None) -> list[Path]:
    from pcbdefect.eval.analyze import list_split, load_dataset_yaml

    ds = load_dataset_yaml(dataset_yaml)
    imgs = list_split(ds, split)
    imgs = sorted(imgs)
    return imgs[:limit] if limit else imgs


# --------------------------------------------------------------------------- #
# 两种后端的"一步推理"，返回 (boxes, scores, classes) 的 numpy
# --------------------------------------------------------------------------- #
def _make_pt_runner(weights: Path, imgsz: int, device: str, conf: float, iou: float):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    torch.cuda.synchronize() if device != "cpu" and torch.cuda.is_available() else None

    def run(img_bgr):
        res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)[0]
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        return res.boxes.data.cpu().numpy()

    return run


def _make_onnx_runner(onnx_path: Path, imgsz: int, conf: float, iou: float):
    """自己实现 letterbox + ORT + 解码 + NMS，这样每一段都能单独计时。"""
    import cv2
    import onnxruntime as ort
    from ultralytics.utils.nms import non_max_suppression as nms_fn

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def preprocess(img_bgr):
        h, w = img_bgr.shape[:2]
        r = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))[None]
        return np.ascontiguousarray(x), r, (left, top)

    def postprocess(raw, r, pad, shape_hw):
        import torch

        pred = torch.from_numpy(np.asarray(raw))
        out = nms_fn(pred, conf_thres=conf, iou_thres=iou, max_det=300)[0]
        if out is None or out.numel() == 0:
            return np.zeros((0, 6), dtype=np.float32)
        det = out.cpu().numpy()
        det[:, [0, 2]] = (det[:, [0, 2]] - pad[0]) / r
        det[:, [1, 3]] = (det[:, [1, 3]] - pad[1]) / r
        h, w = shape_hw
        det[:, [0, 2]] = det[:, [0, 2]].clip(0, w)
        det[:, [1, 3]] = det[:, [1, 3]].clip(0, h)
        return det

    def run_stages(img_bgr):
        t0 = time.perf_counter()
        x, r, pad = preprocess(img_bgr)
        t1 = time.perf_counter()
        raw = sess.run(None, {in_name: x})[0]
        t2 = time.perf_counter()
        det = postprocess(raw, r, pad, img_bgr.shape[:2])
        t3 = time.perf_counter()
        return det, (t1 - t0, t2 - t1, t3 - t2)

    return run_stages


def _make_engine_runner(engine_path: Path, imgsz: int, conf: float, iou: float):
    """TensorRT engine：用 trt 原生 API 跑 ``execute_async_v3``，分段计时。

    TensorRT 只在推理段替换 ONNX Runtime，letterbox 与 NMS 用与 ONNX 路径完全相同的实现，
    这样两边的 ``preprocess`` 与 ``postprocess_nms`` 才有可比性。输入/输出 dtype 从引擎
    元数据读出来（FP16 引擎可能输入仍是 FP32，不能写死）。
    """
    import cv2
    import tensorrt as trt
    import torch
    from ultralytics.utils.nms import non_max_suppression as nms_fn

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        # ultralytics 8.4.x 在 .engine 前面加了 4 字节长度 + JSON 元数据（names/imgsz/args），
        # 直接 deserialize 整文件会报 header.magicTag 不匹配，必须先跳过这段。
        meta_len = int.from_bytes(f.read(4), byteorder="little")
        head = f.read(meta_len)
        if not head.startswith(b"{"):
            f.seek(0)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise SystemExit(f"反序列化 engine 失败：{engine_path}（换机器/换 TRT 版本必须重导）")
    context = engine.create_execution_context()
    in_name = next(engine.get_tensor_name(i) for i in range(engine.num_io_tensors) if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT)
    out_name = next(engine.get_tensor_name(i) for i in range(engine.num_io_tensors) if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT)
    in_dtype = engine.get_tensor_dtype(in_name)
    out_dtype = engine.get_tensor_dtype(out_name)
    out_shape = tuple(engine.get_tensor_shape(out_name))
    x = torch.empty((1, 3, imgsz, imgsz), dtype=torch.float16 if in_dtype == trt.float16 else torch.float32, device="cuda")
    y = torch.empty(out_shape if out_shape[0] > 0 else (1, 12, 8400), dtype=torch.float16 if out_dtype == trt.float16 else torch.float32, device="cuda")
    context.set_tensor_address(in_name, int(x.data_ptr()))
    context.set_tensor_address(out_name, int(y.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream

    def preprocess(img_bgr):
        h, w = img_bgr.shape[:2]
        r = min(imgsz / h, imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        return canvas, r, (left, top)

    def postprocess(y_np, r, pad, shape_hw):
        pred = torch.from_numpy(np.asarray(y_np).astype(np.float32))
        out = nms_fn(pred, conf_thres=conf, iou_thres=iou, max_det=300)[0]
        if out is None or out.numel() == 0:
            return np.zeros((0, 6), dtype=np.float32)
        det = out.cpu().numpy()
        det[:, [0, 2]] = (det[:, [0, 2]] - pad[0]) / r
        det[:, [1, 3]] = (det[:, [1, 3]] - pad[1]) / r
        h, w = shape_hw
        det[:, [0, 2]] = det[:, [0, 2]].clip(0, w)
        det[:, [1, 3]] = det[:, [1, 3]].clip(0, h)
        return det

    def run_stages(img_bgr):
        t0 = time.perf_counter()
        canvas, r, pad = preprocess(img_bgr)
        blob = canvas[:, :, ::-1].astype(np.float32) / 255.0  # BGR→RGB
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None])
        x.copy_(torch.from_numpy(blob).to(x.dtype))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ok = context.execute_async_v3(stream)
        torch.cuda.synchronize()
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 返回 False")
        t2 = time.perf_counter()
        det = postprocess(y.float().cpu().numpy(), r, pad, img_bgr.shape[:2])
        t3 = time.perf_counter()
        return det, (t1 - t0, t2 - t1, t3 - t2)

    return run_stages


# --------------------------------------------------------------------------- #
# 计时主循环
# --------------------------------------------------------------------------- #
def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs), q)) if xs else float("nan")


def bench_stages(images: list[Path], runner, warmup: int, repeat: int, is_staged: bool) -> dict:
    import cv2

    # 预热（第一次调用含 ORT 图优化 / CUDA kernel 编译，不能计入）
    for p in images[:warmup]:
        img = cv2.imread(str(p))
        runner(img)

    rows = []
    for _ in range(repeat):
        for p in images:
            t0 = time.perf_counter()
            img = cv2.imread(str(p))
            t1 = time.perf_counter()
            if is_staged:
                det, (tp, ti, tn) = runner(img)
            else:
                det = runner(img)
                # pt 路径无法分层：推理+nms 一起算，预处理只含 imread
                tp = ti = tn = float("nan")
            t4 = time.perf_counter()
            rows.append(
                dict(
                    decode=(t1 - t0) * 1000,
                    pre=(tp * 1000) if tp == tp else float("nan"),
                    infer=(ti * 1000) if ti == ti else float("nan"),
                    post=(tn * 1000) if tn == tn else float("nan"),
                    total=(t4 - t0) * 1000,
                )
            )

    def agg(key):
        xs = [r[key] for r in rows if r[key] == r[key]]
        if not xs:
            return None
        return dict(
            mean=round(statistics.fmean(xs), 2),
            p50=round(_pct(xs, 50), 2),
            p95=round(_pct(xs, 95), 2),
            max=round(max(xs), 2),
        )

    return {
        "n_images": len(images),
        "n_timed": len(rows),
        "decode": agg("decode"),
        "preprocess": agg("pre"),
        "inference": agg("infer"),
        "postprocess_nms": agg("post"),
        "total": agg("total"),
        "fps_p50": round(1000.0 / _pct([r["total"] for r in rows], 50), 1),
    }


def tau_sweep(backend_weights: Path, dataset_yaml: Path, split: str, imgsz: int, device: str) -> dict:
    from pcbdefect.eval.analyze import collect

    # ONNX 是静态 batch=1，collect 的 batch 也只能是 1
    batch = 16 if backend_weights.suffix == ".pt" else 1
    preds, gts, _ = collect(
        backend_weights,
        dataset_yaml,
        split=split,
        imgsz=imgsz,
        conf=0.001,
        iou=0.7,
        batch=batch,
        device=device,
        verbose=False,
    )
    taus = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    rows = image_level_curve(preds, gts, taus)
    for r in rows:
        r.update(_fp_per_image(preds, gts, r["tau"]))
    return {"split": split, "imgsz": imgsz, "n_images": len(preds), "rows": rows}


def _fp_per_image(preds: list[dict], gts: list[dict], tau: float, iou_thr: float = 0.5) -> dict:
    """框级误报密度：每个阈值下"没有匹配上真值的框/图片"。

    为什么需要这个：这个数据集的 patch 是**围绕缺陷裁出来**的，干净 patch 只有 127 张
    （val 里只有 3 张），所以 patch 级 false-call rate 在这里没有统计意义。产线要的
    "每张图平均几个误报"仍然可测，它是 AOI 复判工作量的直接代理。
    """
    from pcbdefect.eval.metrics import box_iou

    total = 0
    fp = 0
    for p, g in zip(preds, gts):
        conf = np.asarray(p.get("conf", np.zeros(0)), dtype=np.float64)
        if conf.size == 0:
            continue
        keep = conf >= tau
        if not keep.any():
            continue
        pb = np.asarray(p["boxes"], dtype=np.float64)[keep]
        pc = np.asarray(p["cls"], dtype=np.int64)[keep]
        order = np.argsort(-conf[keep])
        pb, pc = pb[order], pc[order]
        gb = np.asarray(g.get("boxes", np.zeros((0, 4))), dtype=np.float64)
        gc = np.asarray(g.get("cls", np.zeros(0)), dtype=np.int64)
        matched = np.zeros(len(gb), dtype=bool)
        tp = 0
        for i in range(len(pb)):
            best, best_j = 0.0, -1
            for j in range(len(gb)):
                if matched[j] or gc[j] != pc[i]:
                    continue
                iou = float(box_iou(pb[i : i + 1], gb[j : j + 1])[0, 0])
                if iou > best:
                    best, best_j = iou, j
            if best >= iou_thr and best_j >= 0:
                matched[best_j] = True
                tp += 1
        total += int(keep.sum())
        fp += int(keep.sum()) - tp
    n = max(len(preds), 1)
    return {"n_box": total, "n_fp_box": fp, "fp_per_image": round(fp / n, 3), "precision_box": round((total - fp) / total, 4) if total else float("nan")}


def _md_tau(rows: list[dict]) -> str:
    head = (
        "| τ | 每张图误报框数 | 框级精确率 | 缺陷 patch 漏报率 | 缺陷 patch 召回 | 干净 patch 数 |\n"
        "|---|---|---|---|---|---|\n"
    )
    body = "".join(
        f"| {r['tau']:.2f} | {r['fp_per_image']:.3f} | {r['precision_box']:.3f} | {r['escape_rate']:.3f} "
        f"| {r['recall_defect_patch']:.3f} | {r['n_clean']} |\n"
        for r in rows
    )
    return head + body


def _md_stages(res: dict, label: str) -> str:
    def row(name, key):
        a = res[key]
        return f"| {name} | — | — | — | — |\n" if not a else f"| {name} | {a['mean']} | {a['p50']} | {a['p95']} | {a['max']} |\n"

    head = f"\n**{label}**（{res['n_images']} 张，计时 {res['n_timed']} 次，batch=1，单位 ms）\n\n"
    head += "| 阶段 | mean | p50 | p95 | max |\n|---|---|---|---|---|\n"
    body = row("解码 imread", "decode") + row("预处理 letterbox+归一化", "preprocess")
    body += row("推理", "inference") + row("NMS+解码回原图", "postprocess_nms") + row("合计", "total")
    body += f"\n→ p50 节拍 **{res['fps_p50']} FPS**（{1000 / res['fps_p50']:.1f} ms/张）\n"
    return head + body


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("pt", "onnx", "engine"), default="onnx")
    ap.add_argument("--weights", default=None, help="默认 onnx 取 deploy/ 下最新，pt 取 E0 best.pt")
    ap.add_argument("--data", default="data/pcb_ind.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=60, help="计时用的图片数")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tau-sweep", action="store_true")
    ap.add_argument("--out", default="reports/deploy_bench.md")
    args = ap.parse_args()

    data_yaml = REPO_ROOT / args.data
    images = _val_images(data_yaml, "val", max(args.n, args.warmup + 1))
    if not images:
        raise SystemExit("val 里没找到图片，检查 data/pcb_ind.yaml")

    if args.backend == "onnx":
        weights = Path(args.weights) if args.weights else REPO_ROOT / f"deploy/e0_baseline_s_s0_{args.imgsz}.onnx"
        if not weights.exists():
            raise SystemExit(f"找不到 {weights}，先跑 scripts/16_export.py --imgsz {args.imgsz}")
        runner = _make_onnx_runner(weights, args.imgsz, args.conf, args.iou)
        is_staged = True
        label = f"ONNX Runtime · CPU · FP32 · imgsz {args.imgsz}"
    elif args.backend == "engine":
        weights = Path(args.weights) if args.weights else REPO_ROOT / f"deploy/e0_baseline_s_s0_{args.imgsz}_fp16.engine"
        if not weights.exists():
            raise SystemExit(f"找不到 {weights}，先跑 scripts/16_export.py --engine --half")
        runner = _make_engine_runner(weights, args.imgsz, args.conf, args.iou)
        is_staged = True
        label = f"TensorRT · GPU · FP16 · imgsz {args.imgsz}"
    else:
        weights = Path(args.weights) if args.weights else REPO_ROOT / "runs/e0_baseline_s_s0/weights/best.pt"
        runner = _make_pt_runner(weights, args.imgsz, args.device, args.conf, args.iou)
        is_staged = False
        label = f"PyTorch · {args.device} · FP32 · imgsz {args.imgsz}"

    print(f"== 分段计时：{label}")
    stage_res = bench_stages(images, runner, args.warmup, args.repeat, is_staged)
    print(f"   p50 {stage_res['total']['p50']} ms / p95 {stage_res['total']['p95']} ms → {stage_res['fps_p50']} FPS")

    payload = {"backend": args.backend, "label": label, "weights": str(weights.relative_to(REPO_ROOT)) if weights.is_relative_to(REPO_ROOT) else str(weights), "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou, "stages": stage_res}

    md = f"# 端到端部署计时（{time.strftime('%Y-%m-%d %H:%M')}）\n"
    md += "\n> 由 `scripts/17_bench_deploy.py` 生成。batch=1，只做一次 letterbox，不计磁盘 IO 之外的调度开销。\n"
    md += _md_stages(stage_res, label)
    if args.backend == "pt":
        md += (
            "\n> ⚠️ PyTorch 路径无法把预处理/NMS 从框架内部拆出来（`model.predict` 是一个整体），"
            "所以只给合计。要分段必须走 ONNX 路径。\n"
        )

    if args.tau_sweep:
        print(f"== τ 扫描（{args.backend}，split=val）")
        t0 = time.perf_counter()
        sweep = tau_sweep(weights, data_yaml, "val", args.imgsz, args.device)
        print(f"   {sweep['n_images']} 张，用时 {time.perf_counter() - t0:.1f}s")
        payload["tau_sweep"] = sweep
        md += "\n## 工作点扫描\n\n"
        md += (
            "两个口径一起看：\n\n"
            "- **框级**：`每张图误报框数` / `框级精确率` —— 直接对应 AOI 复判工作量，全 478 张都能算。\n"
            "- **patch 级**：`漏报率` / `召回` —— 一张 ROI 只要有一个框超 τ 就算报警，对应产线"
            "「一个工位一次报警」的行为。\n\n"
            "⚠️ **patch 级 false-call rate 在这个数据集上不可用**：PCB-IND 的 patch 是围绕缺陷裁出来的，"
            "干净 patch 全库只有 127 张、val 里只有 3 张，算出来的误报率分母是 3。真实误报率必须在"
            "AOI 自己的候选流上测（那才是『大量正常 ROI』的来源）。所以这里用框级误报密度做代理。\n\n"
        )
        md += _md_tau(sweep["rows"])
        md += (
            "\n读法：产线给定「每张图最多容忍 k 个误报框」，在表里找第一个满足的 τ，"
            "对应的漏报率就是这条线的代价。双阈值设计下 τ_high 取自动判定门槛、τ_low 取转人工门槛，"
            "两者之间是人工复判区间。\n"
        )

    out = REPO_ROOT / args.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(md, encoding="utf-8")
    jout = out.with_suffix(".json")
    jout.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"== 写入 {out} 与 {jout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
