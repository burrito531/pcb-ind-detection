"""Pre-flight check: what does each experiment config actually build?

    D:\\miniconda3\\envs\\yolo\\python.exe scripts\\13_check_model.py
    D:\\miniconda3\\envs\\yolo\\python.exe scripts\\13_check_model.py e3_p2head

Why this exists: ultralytics infers the model **scale** from the *filename*
(`guess_model_scale`). A custom yaml named `yolo11-p2.yaml` therefore builds at
scale `n` **silently** — the run would be "YOLO11n+P2" while the report claims
"YOLO11s+P2". That is exactly the kind of bug that survives until a reviewer
asks why the numbers look odd, so it gets a guard.

Runs on CPU, builds no weights, trains nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pcbdefect.train.runner import load_config  # noqa: E402



def main(argv: list[str]) -> int:
    from ultralytics import YOLO
    from ultralytics.nn.tasks import guess_model_scale
    from ultralytics.utils.torch_utils import get_flops

    cfgs = sorted(p.stem for p in (REPO_ROOT / "configs").glob("*.yaml"))
    cfgs = [c for c in cfgs if c != "base"]
    if argv:
        wanted = set(argv)
        cfgs = [c for c in cfgs if c in wanted]
        missing = wanted - set(cfgs)
        if missing:
            raise SystemExit(f"unknown config(s): {sorted(missing)}")

    print(f"{'experiment':22s} {'model':28s} {'scale':5s} {'params':>12s} {'GFLOPs':>8s}  stride")
    warned = 0
    for name in cfgs:
        cfg = load_config(name)
        model = str(cfg.get("model") or "yolo11s.pt")
        scale = guess_model_scale(model) or "n"
        stem = Path(model).stem
        try:
            m = YOLO(model)
            params = sum(p.numel() for p in m.model.parameters())
            flops = get_flops(m.model, imgsz=int((cfg.get("train") or {}).get("imgsz", 640)))
            stride = [int(s) for s in m.model.stride]
        except Exception as exc:  # noqa: BLE001 - report, don't crash the sweep
            print(f"{name:22s} {model:28s} {'?':5s} {'BUILD FAILED':>12s}  {exc}")
            warned += 1
            continue

        # `guess_model_scale` mirrors what the trainer does: it regex-scans the
        # stem for `yolo<digits><scale>`. An empty result means the file name
        # carries no scale letter and the model silently builds at scale `n`.
        from_name = guess_model_scale(model)
        flag = ""
        if not from_name:
            flag = "  ⚠️  文件名无 scale 字母 → 静默按 n 构建"
            warned += 1
        elif from_name != scale:
            flag = f"  ⚠️  文件名推断 {from_name!r}，实际构建 {scale!r}"
            warned += 1

        print(f"{name:22s} {model:28s} {scale:5s} {params:12,d} {flops:8.2f}  {stride}{flag}")

    if warned:
        print(f"\n{warned} 个可疑项——先修再跑，否则跑完的数字解释不了。")
        return 1
    print("\n全部通过：每个实验都会按预期档位构建。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
