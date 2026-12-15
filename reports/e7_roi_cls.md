# E7 二阶段 ROI 分类器（ResNet18 · 160px）

- train crops 8250 / val crops 1236（同一原图不跨划分）
- best val acc **0.833**，用时 1589.9 s

| 类别 | 样本数 | val 准确率 |
|---|---|---|
| mouse_bite | 180 | 0.811 |
| missing_copper | 416 | 0.938 |
| scratch | 116 | 0.810 |
| spurious_copper | 106 | 0.689 |
| copper_burr | 162 | 0.914 |
| stain | 168 | 0.595 |
| short | 74 | 0.946 |
| open | 14 | 0.571 |
