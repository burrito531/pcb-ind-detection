"""AOI 候选复判 demo（Gradio，CPU 可跑）。

业务口径（与 reports/technical_report.md §6 一致）：
  AOI 设备报出可疑 ROI → 本模块给类别 + 置信度 → 双阈值分流：
      conf >= tau_high   → 自动判定为 NG（置信度足够，直接进 MES）
      tau_low <= conf < tau_high → 转人工复判
      conf < tau_low     → 放行（判为正常）

默认工作点取 val 上扫描出来的 τ_low=0.25 / τ_high=0.5（§6.2），
这只是"在误报与漏报之间取舍"的一个示例，产线上应当用现场标注数据重扫。

用法：
    python app/demo.py                      # 默认加载 E0 baseline
    python app/demo.py --weights runs/e4b_class_weight_s0/weights/best.pt
    python app/demo.py --share              # 生成对外链接（需要联网）
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "runs" / "e0_baseline_s_s0" / "weights" / "best.pt"

TAU_LOW = 0.25
TAU_HIGH = 0.50
CONF_FLOOR = 0.05  # 低于这个不看，避免刷屏

COLORS = {
    "auto": (220, 40, 40),      # 自动判定 NG：红
    "manual": (230, 150, 20),   # 转人工：橙
}


def _tier(conf: float) -> str:
    if conf >= TAU_HIGH:
        return "auto"
    if conf >= TAU_LOW:
        return "manual"
    return "pass"


def _draw(img: Image.Image, boxes, names) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    for b in boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
        conf = float(b.conf[0])
        cls = int(b.cls[0])
        t = _tier(conf)
        if t == "pass":
            continue
        color = COLORS[t]
        d.rectangle([x1, y1, x2, y2], outline=color, width=2)
        label = f"{names[cls]} {conf:.2f}"
        d.text((x1 + 2, max(0, y1 - 12)), label, fill=color)
    return out


def make_demo(model_path: str, tau_low: float, tau_high: float) -> gr.Blocks:
    from ultralytics import YOLO  # 延迟导入，方便 --help 时不加载 torch

    model = YOLO(model_path)
    names = model.names

    def predict(img: Image.Image, low: float, high: float):
        if img is None:
            return None, "请先上传一张图。"
        res = model.predict(
            source=img, imgsz=640, conf=CONF_FLOOR, iou=0.7, device="cpu", verbose=False
        )[0]
        boxes = sorted(
            res.boxes, key=lambda b: float(b.conf[0]), reverse=True
        ) if res.boxes is not None else []

        def tier(c: float) -> str:
            if c >= high:
                return "auto"
            if c >= low:
                return "manual"
            return "pass"

        ordered = [b for b in boxes if tier(float(b.conf[0])) != "pass"]
        annotated = _draw(img, ordered, names)

        if not ordered:
            verdict = "✅ 放行（没有超过阈值的框）"
        elif any(float(b.conf[0]) >= high for b in ordered):
            verdict = "🔴 自动判定为 NG（有框超过 τ_high）"
        else:
            verdict = "🟠 转人工复判（最高框落在 τ_low ~ τ_high 之间）"

        n_auto = sum(1 for b in ordered if float(b.conf[0]) >= high)
        n_manual = len(ordered) - n_auto
        rows = [
            f"| {names[int(b.cls[0])]} | {float(b.conf[0]):.3f} | "
            f"{'自动 NG' if float(b.conf[0]) >= high else '转人工'} | "
            f"[{float(b.xyxy[0][0]):.0f}, {float(b.xyxy[0][1]):.0f}, "
            f"{float(b.xyxy[0][2]):.0f}, {float(b.xyxy[0][3]):.0f}] |"
            for b in ordered
        ]
        table = (
            f"**{verdict}**\n\n"
            f"自动 NG **{n_auto}** 个，转人工 **{n_manual}** 个，"
            f"阈值 τ_low={low:.2f} / τ_high={high:.2f}\n\n"
            + (
                "| 类别 | 置信度 | 分流 | 框 (x1,y1,x2,y2) |\n|---|---|---|---|\n"
                + "\n".join(rows)
                if rows
                else ""
            )
        )
        return annotated, table

    with gr.Blocks(title="PCB 缺陷候选复判 demo") as demo:
        gr.Markdown(
            "## PCB 缺陷候选复判（AOI 可疑 ROI → 真/伪缺陷 + 类别 + 分流）\n"
            "模型输入是 **300×300 的 ROI 裁块**（缺陷在中心），不是整块大板；"
            "所以这里只做「候选复判」，不做「整板搜索」。"
        )
        with gr.Row():
            with gr.Column():
                im = gr.Image(type="pil", label="上传 ROI 裁块（300×300）")
                low = gr.Slider(0.05, 0.9, value=TAU_LOW, step=0.05, label="τ_low（转人工下限）")
                high = gr.Slider(0.05, 0.9, value=TAU_HIGH, step=0.05, label="τ_high（自动判定阈值）")
                btn = gr.Button("开始复判", variant="primary")
            with gr.Column():
                out_img = gr.Image(type="pil", label="检测结果")
                out_md = gr.Markdown(label="判读与分流")
        btn.click(predict, inputs=[im, low, high], outputs=[out_img, out_md])
        gr.Markdown(
            "> 阈值与数字的出处：`reports/technical_report.md` §6（τ 扫描）、§4（误差结构）。"
            " 注意 val 里干净 patch 只有 3 张，**「干净图误报率」这个指标的分母不够**，"
            " 所以这里用框级误报密度 + 双阈值转人工比例来读。"
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    if not Path(args.weights).exists():
        raise SystemExit(f"weights not found: {args.weights}")

    demo = make_demo(args.weights, TAU_LOW, TAU_HIGH)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
