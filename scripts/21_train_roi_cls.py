"""E7 阶段二：在 ROI 裁块上训练一个 8 类分类器（作为二阶段复判器）。

数据：data/crops/cls/{train,val}/<class>/*.jpg（由 20_make_crops.py 按原图划分，
同一张原图的 tight/jitter crop 不会同时出现在 train 与 val）。
模型：torchvision resnet18（ImageNet 预训练），160px 输入。
输出：models/e7_roi_cls.pt、reports/e7_roi_cls.json。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("mouse_bite", "missing_copper", "scratch", "spurious_copper",
           "copper_burr", "stain", "short", "open")  # official order = label index
SIZE = 160


class CropDS(Dataset):
    def __init__(self, root: Path, split: str, train: bool):
        self.items = []
        for ci, c in enumerate(CLASSES):
            for p in sorted((root / split / c).glob("*.jpg")):
                self.items.append((p, ci))
        if train:
            self.tf = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15, fill=0),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), y


def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    preds, ys = [], []
    for x, y in loader:
        p = model(x.to(dev)).argmax(1).cpu()
        preds.append(p.numpy()); ys.append(y.numpy())
    preds = np.concatenate(preds); ys = np.concatenate(ys)
    acc = float((preds == ys).mean())
    per = {CLASSES[c]: {"n": int((ys == c).sum()),
                        "acc": float((preds[ys == c] == c).mean()) if (ys == c).any() else None}
           for c in range(len(CLASSES))}
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t, p in zip(ys, preds):
        cm[t, p] += 1
    return acc, per, cm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops/cls")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/e7_roi_cls.pt")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    root = ROOT / args.crops
    tr = CropDS(root, "train", True)
    va = CropDS(root, "val", False)
    print(f"train={len(tr)} val={len(va)}")
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()

    best_acc, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = n = 0
        loss_sum = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(y); tot += len(y); n += (logits.argmax(1) == y).sum().item()
        sched.step()
        acc_va, per, cm = evaluate(model, dl_va, dev)
        hist.append({"epoch": ep, "train_loss": loss_sum / max(tot, 1),
                     "train_acc": n / max(tot, 1), "val_acc": acc_va})
        print(f"epoch {ep:2d}/{args.epochs} loss={loss_sum/max(tot,1):.4f} "
              f"train_acc={n/max(tot,1):.3f} val_acc={acc_va:.3f} ({time.time()-t0:.0f}s)")
        if acc_va > best_acc:
            best_acc = acc_va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.cpu()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(CLASSES), "size": SIZE,
                "val_acc": best_acc, "source": "ImageNet ResNet18 finetune on train GT crops"},
               out)
    acc_va, per, cm = evaluate(model, dl_va, torch.device("cpu"))
    report = {"crops_train": len(tr), "crops_val": len(va), "epochs": args.epochs,
              "batch": args.batch, "lr": args.lr, "best_val_acc": best_acc,
              "per_class_val": per, "confusion": cm.tolist(), "history": hist,
              "seconds": round(time.time() - t0, 1), "weights": str(out.relative_to(ROOT))}
    rdir = ROOT / "reports"
    (rdir / "e7_roi_cls.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# E7 二阶段 ROI 分类器（ResNet18 · 160px）", "",
          f"- train crops {len(tr)} / val crops {len(va)}（同一原图不跨划分）",
          f"- best val acc **{best_acc:.3f}**，用时 {report['seconds']} s", "",
          "| 类别 | 样本数 | val 准确率 |", "|---|---|---|"]
    for c in CLASSES:
        v = per[c]
        md.append(f"| {c} | {v['n']} | {v['acc']:.3f} |" if v["acc"] is not None else f"| {c} | {v['n']} | - |")
    (rdir / "e7_roi_cls.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("saved", out, "best_val_acc", best_acc)


if __name__ == "__main__":
    main()
