# 一次性 test 复核（最终交付模型 E0-s0 best.pt）

协议：ultralytics val，`split=test`，imgsz=640，batch=1，conf=0.001，iou=0.7；同一协议同时量 val 作对照。
规则：test 只评估这一次（见 `docs/PAPER_ALIGNMENT.md`），不据此调参。

| split | 模型 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | 用时 s |
|---|---|---|---|---|---|---|
| val | pt_fp32 | 0.81836 | 0.61062 | 0.7967 | 0.7835 | 40.9 |
| val | trt_fp16 | 0.82413 | 0.60281 | 0.8185 | 0.7641 | 33.1 |
| test | pt_fp32 | 0.71641 | 0.51635 | 0.7792 | 0.6387 | 36.9 |
| test | trt_fp16 | 0.72414 | 0.52956 | 0.7654 | 0.6694 | 30.3 |
