"""Triage the 127 empty-label images before a human looks at them.

The dataset ships 127 images with no boxes. The authors call them hard
negatives; if some of them are actually missed defects, the reported recall is
optimistic and any threshold chosen on this split is wrong. Asking a person to
stare at 127 mostly-empty 300x300 crops is a waste of attention, so this script
does the first pass with the trained model:

* an empty-label image that the model confidently calls a defect is either a
  missed label (model is right) or an informative hard negative (model is
  wrong) -- both deserve a human look;
* an empty-label image where the model is also quiet is very likely a true
  negative.

Outputs
-------
``reports/empty_review_scored.csv``  per-image model scores, one row per file
``reports/empty_review.html``        click-to-flag review page, suspects first
``reports/empty_review_crops/``      zoomed crops for the suspects

Usage
-----
    python scripts/07_review_empty.py                 # GPU if available
    python scripts/07_review_empty.py --device cpu
    python scripts/07_review_empty.py --conf 0.05 --suspect 0.30 --top 40
"""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["mouse_bite", "missing_copper", "scratch", "spurious_copper", "copper_burr", "stain", "short", "open"]


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def score(rows: list[dict], weights: Path, imgsz: int, conf: float, device: str, batch: int) -> list[dict]:
    """Run the detector on every empty-label image and keep its best prediction."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    paths = [REPO_ROOT / "data" / "clean" / "images" / r["split"] / f"{r['file']}.jpg" for r in rows]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, e.g. {missing[0]}")

    results = model.predict(
        source=[str(p) for p in paths], imgsz=imgsz, conf=conf, iou=0.7, device=device, batch=batch, verbose=False
    )
    out = []
    for row, path, res in zip(rows, paths, results):
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            best = dict(conf=0.0, cls=-1, xyxy=None, n=0)
        else:
            confs = boxes.conf.detach().cpu().numpy()
            i = int(confs.argmax())
            best = dict(
                conf=float(confs[i]),
                cls=int(boxes.cls.detach().cpu().numpy()[i]),
                xyxy=[float(v) for v in boxes.xyxy.detach().cpu().numpy()[i]],
                n=int(len(boxes)),
            )
        out.append(dict(row, **best, path=str(path)))
    return out


def save_crops(scored: list[dict], outdir: Path, zoom: float = 3.0, pad: float = 0.6) -> None:
    """Zoomed crop around the model's box, so a 6 px stain is actually visible."""
    from PIL import Image

    outdir.mkdir(parents=True, exist_ok=True)
    for s in scored:
        if s["xyxy"] is None:
            continue
        x1, y1, x2, y2 = s["xyxy"]
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(w, h) * pad
        box = (max(0, int(cx - half)), max(0, int(cy - half)), int(cx + half), int(cy + half))
        with Image.open(s["path"]) as im:
            crop = im.crop(box)
            crop = crop.resize((int(crop.width * zoom), int(crop.height * zoom)), Image.LANCZOS)
            name = f"{s['split']}_{s['file']}.jpg"
            crop.save(outdir / name, quality=92)
            s["crop"] = str((outdir / name).relative_to(REPO_ROOT))


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>空标签抽查 · PCB-IND</title>
<style>
  body {{ font: 14px/1.5 "Microsoft YaHei", system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
  h1 {{ font-size: 20px; margin: 0 0 8px; }}
  .bar {{ position: sticky; top: 0; z-index: 10; background: #fff; border: 1px solid #ddd; border-radius: 8px;
          padding: 12px 16px; margin-bottom: 18px; box-shadow: 0 2px 10px rgba(0,0,0,.06); }}
  textarea {{ width: 100%; height: 54px; font-family: ui-monospace, monospace; font-size: 12px; }}
  button {{ font: inherit; padding: 4px 10px; margin-right: 8px; cursor: pointer; }}
  .hint {{ color: #555; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 2px solid #e2e2e2; border-radius: 8px; padding: 8px; cursor: pointer; }}
  .card.flagged {{ border-color: #d62728; box-shadow: 0 0 0 3px #ffe1e1; }}
  .card img {{ width: 100%; image-rendering: pixelated; display: block; border-radius: 4px; }}
  .cap {{ font-size: 11px; color: #666; margin-top: 6px; word-break: break-all; }}
  .tag {{ display: inline-block; padding: 1px 6px; border-radius: 10px; font-size: 11px; color: #fff; }}
  .hi {{ background: #d62728; }} .mid {{ background: #e2a03f; }} .lo {{ background: #5b8f5b; }}
  .crop {{ margin-top: 6px; }}
  h2 {{ font-size: 16px; margin: 26px 0 6px; }}
</style>
<h1>空标签抽查：127 张「无缺陷」图</h1>
<div class="bar">
  <div class="hint">
    这些图在数据集里<b>没有标注框</b>。请判断：图里<b>真的有缺陷</b>？（有 → 点一下卡片，变红）<br>
    模型已经先过了一遍，<b>按置信度从高到低排</b>——上面的更可能是漏标，下面的基本可以放心往下滚。<br>
    看完把下面框里的文件名发给我（没标就写「全部正常」）。
  </div>
  <div style="margin:8px 0"><b>已标记 <span id="n">0</span> / {total}</b>
    <button onclick="copyList()">复制标记列表</button>
    <button onclick="clearAll()">清空</button>
  </div>
  <textarea id="list" placeholder="点了卡片，文件名会出现在这里"></textarea>
</div>
{sections}
<script>
function sync() {{
  const on = [...document.querySelectorAll('.card.flagged')].map(e => e.dataset.file);
  document.getElementById('list').value = on.join('\\n');
  document.getElementById('n').textContent = on.length;
}}
document.querySelectorAll('.card').forEach(c => c.addEventListener('click', () => {{
  c.classList.toggle('flagged'); sync();
}}));
function copyList() {{
  const t = document.getElementById('list');
  t.select();
  try {{ document.execCommand('copy'); alert('已复制'); }} catch (e) {{ alert('请手动选中文本框内容复制'); }}
}}
function clearAll() {{ document.querySelectorAll('.card.flagged').forEach(e => e.classList.remove('flagged')); sync(); }}
</script>
"""

CARD = """<div class="card" data-file="{file}">
  <img src="{src}" alt="{file}" loading="lazy">
  <div class="cap">{idx}. {file}<br>
    <span class="tag {tagcls}">{tagtext}</span>{crop}</div>
</div>"""


def write_html(scored: list[dict], out: Path, suspect: float) -> None:
    def tag(s: dict) -> tuple[str, str]:
        if s["conf"] <= 0:
            return "lo", "模型也是空的"
        name = CLASSES[s["cls"]] if 0 <= s["cls"] < len(CLASSES) else "?"
        text = f"模型报 {name} {s['conf']:.2f}"
        if s["conf"] >= suspect:
            return "hi", text
        if s["conf"] >= 0.12:
            return "mid", text
        return "lo", text

    groups = [
        (f"① 模型认为有缺陷（置信度 ≥ {suspect:.2f}）——先看这些", [s for s in scored if s["conf"] >= suspect]),
        (f"② 模型不太确定（0.12 ~ {suspect:.2f}）", [s for s in scored if 0.12 <= s["conf"] < suspect]),
        ("③ 模型也认为没有缺陷", [s for s in scored if s["conf"] < 0.12]),
    ]
    sections = []
    idx = 0
    for title, items in groups:
        if not items:
            continue
        cards = []
        for s in items:
            idx += 1
            tagcls, tagtext = tag(s)
            rel = Path(s["path"]).relative_to(REPO_ROOT).as_posix()
            crop = ""
            if s.get("crop"):
                crop = f'<div class="crop"><img src="{s["crop"]}" alt="crop"></div>'
            cards.append(CARD.format(file=html.escape(s["file"]), src=f"../{rel}", idx=idx, tagcls=tagcls, tagtext=tagtext, crop=crop))
        sections.append(f"<h2>{html.escape(title)}（{len(items)} 张）</h2><div class='grid'>{''.join(cards)}</div>")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.format(total=len(scored), sections="\n".join(sections)), encoding="utf-8")


def series_report(scored: list[dict], out_md: Path) -> None:
    """Print the frame-by-frame label sequence of the boards that hold suspects.

    The point: on a continuously captured board region a defect cannot blink in
    and out between frames. If a burr is annotated on frame N and missing on
    frame N+1 of the *same region*, one of the two labels is wrong. This table
    is the evidence, not the model score.
    """
    suspects = [s for s in scored if s["conf"] >= 0.12]
    boards = sorted({str(s["file"]).split("_")[0] for s in suspects})
    by_stem = {str(s["file"]): float(s["conf"]) for s in scored}
    labels_root = REPO_ROOT / "data" / "clean" / "labels" / "train"
    images_root = REPO_ROOT / "data" / "clean" / "images" / "train"
    lines = ["# 同板标签序列比对（只看有模型反应的板）", ""]
    for board in boards:
        lines.append(f"## 板 {board}")
        lines.append("")
        lines.append("| 帧 | 标签 | 模型最高置信度 |")
        lines.append("|---|---|---|")
        # every frame of the board, labelled or not -- the contradiction is the point
        for img in sorted(images_root.glob(f"{board}_*.jpg")):
            stem = img.stem
            lp = labels_root / f"{stem}.txt"
            names: list[str] = []
            if lp.exists():
                for row in lp.read_text(encoding="utf-8").splitlines():
                    f = row.split()
                    if len(f) >= 5:
                        idx = int(float(f[0]))
                        names.append(CLASSES[idx] if 0 <= idx < len(CLASSES) else f"?{idx}")
            conf = by_stem.get(stem)
            flag = "" if conf is None or conf < 0.12 else f"{conf:.2f}"
            cells = ", ".join(names) if names else "**（空）**"
            lines.append(f"| {stem} | {cells} | {flag} |")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    try:
        shown = out_md.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = out_md
    print(f"wrote {shown}  ({len(boards)} board(s): {', '.join(boards)})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="reports/empty_label_review.csv")
    ap.add_argument("--weights", default="runs/e0_baseline_s_s0/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05, help="low floor so we see the tail too")
    ap.add_argument("--suspect", type=float, default=0.30, help="threshold that sorts an image into the look-at-me group")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="reports/empty_review.html")
    args = ap.parse_args()

    rows = load_rows(REPO_ROOT / args.csv)
    print(f"empty-label images: {len(rows)}")
    scored = score(rows, REPO_ROOT / args.weights, args.imgsz, args.conf, args.device, args.batch)
    scored.sort(key=lambda s: -s["conf"])

    n_sus = sum(1 for s in scored if s["conf"] >= args.suspect)
    n_mid = sum(1 for s in scored if 0.12 <= s["conf"] < args.suspect)
    n_none = len(scored) - n_sus - n_mid
    print(f"model triage: {n_sus} suspect (>= {args.suspect}), {n_mid} uncertain, {n_none} quiet")

    save_crops([s for s in scored if s["conf"] >= 0.12], REPO_ROOT / "reports" / "empty_review_crops")

    csv_path = REPO_ROOT / "reports" / "empty_review_scored.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "file", "model_conf", "model_class", "n_pred", "verdict"])
        for s in scored:
            cls = CLASSES[s["cls"]] if 0 <= s["cls"] < len(CLASSES) else ""
            w.writerow([s["split"], s["file"], f"{s['conf']:.4f}", cls, s["n"], ""])
    write_html(scored, REPO_ROOT / args.out, args.suspect)
    series_report(scored, REPO_ROOT / "reports" / "label_series.md")

    print(f"wrote {csv_path.relative_to(REPO_ROOT)}")
    print(f"wrote {args.out}  (open it in a browser)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
