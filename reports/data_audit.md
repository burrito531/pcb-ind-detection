# 数据审计报告

> 源数据：PCB-IND v4（Fujian Fuqiang Delicate Circuit Plate AOI 产线）
> 引用：Scientific Data 论文 + Zenodo DOI 10.5281/zenodo.18000850，CC BY 4.0
> 本报告由 `scripts/01_audit_data.py` 自动生成，只读，不修改源数据。

## 1. 规格

| 项 | 值 |
|---|---|
| 数据集根目录 | `D:\doubao\PCB-IND_v4\YOLO` |
| 图片尺寸 | 300×300 |
| train | 3833 张图 / 4745 个框 |
| val | 478 张图 / 638 个框 |
| test | 478 张图 / 547 个框 |
| **合计** | **4789 张图 / 5930 个框** |
| 平均框密度 | 1.24 框/图 |

## 2. 完整性

| 检查项 | 结果 |
|---|---|
| 有图无标签 | 0 |
| 有标签无图 | 0 |
| 空标签文件（hard negative） | 127 |
| 跨 split 重复图片（md5） | **0** |

## 3. 标注问题

| 类型 | 数量 |
|---|---|
| `too_small` | 1 |
| `degenerate` | 1 |

<details><summary>逐条明细</summary>

- `D:\doubao\PCB-IND_v4\YOLO\labels\train\6090_t_003.txt` 第 2 行 — **too_small**：0.49x35.17px < 2.0px
- `D:\doubao\PCB-IND_v4\YOLO\labels\val\5799_t_038.txt` 第 5 行 — **degenerate**：w=0.257676 h=0.000000

</details>

## 4. 类别分布

| 类 | id | 框数 | 占比 | train | val | test |
|---|---|---|---|---|---|---|
| mouse_bite | 0 | 844 | 14.2% | 654 | 99 | 91 |
| missing_copper | 1 | 1713 | 28.9% | 1363 | 218 | 132 |
| scratch | 2 | 463 | 7.8% | 280 | 91 | 92 |
| spurious_copper | 3 | 660 | 11.1% | 576 | 41 | 43 |
| copper_burr | 4 | 1174 | 19.8% | 1023 | 75 | 76 |
| stain | 5 | 584 | 9.8% | 493 | 39 | 52 |
| short | 6 | 360 | 6.1% | 255 | 58 | 47 |
| open | 7 | 132 | 2.2% | 101 | 17 | 14 |
| **合计** | | **5930** | 100% | 4745 | 638 | 547 |

**不平衡比（最多/最少）：12.98 : 1**（missing_copper 1713 vs open 132）

```
mouse_bite        844  ████████████████████
missing_copper   1713  ████████████████████████████████████████
scratch           463  ███████████
spurious_copper   660  ███████████████
copper_burr      1174  ███████████████████████████
stain             584  ██████████████
short             360  ████████
open              132  ███
```

## 5. 框尺度

| 统计量 | 等效边长 (px) |
|---|---|
| min | 3.21 |
| p10 | 12.56 |
| p25 | 17.59 |
| p50 | 29.22 |
| p75 | 44.41 |
| p90 | 93.7 |
| max | 300.0 |

- 等效边长 < 32px 的框：**3238 / 5930 = 54.6%**
- 等效边长 < 16px 的框：**1237 / 5930 = 20.9%**

各类中位等效边长：

| 类 | 中位边长 (px) | 最小 (px) | 框数 |
|---|---|---|---|
| scratch | 229.5 | 12.5 | 463 |
| spurious_copper | 45.2 | 6.0 | 660 |
| stain | 44.8 | 5.7 | 584 |
| missing_copper | 29.8 | 3.2 | 1713 |
| short | 28.9 | 10.5 | 360 |
| open | 26.3 | 8.8 | 132 |
| copper_burr | 22.6 | 6.4 | 1174 |
| mouse_bite | 19.4 | 9.7 | 844 |

## 6. 待人工抽查的空标签

共 127 个。官方 README 说明数据含 hard negative，但需确认这些不是漏标。

<details><summary>清单</summary>

- `labels/train/5771_b_016.txt`
- `labels/train/5771_b_069.txt`
- `labels/train/5771_b_070.txt`
- `labels/train/5771_b_071.txt`
- `labels/train/5800_b_016.txt`
- `labels/train/5800_b_030.txt`
- `labels/train/5800_b_033.txt`
- `labels/train/5801_b_055.txt`
- `labels/train/5802_b_012.txt`
- `labels/train/5802_b_014.txt`
- `labels/train/5802_b_016.txt`
- `labels/train/5802_b_044.txt`
- `labels/train/5802_b_058.txt`
- `labels/train/5802_b_074.txt`
- `labels/train/5802_t_054.txt`
- `labels/train/5802_t_072.txt`
- `labels/train/5802_t_073.txt`
- `labels/train/5802_t_075.txt`
- `labels/train/5802_t_079.txt`
- `labels/train/5802_t_080.txt`
- `labels/train/5802_t_097.txt`
- `labels/train/5802_t_100.txt`
- `labels/train/5802_t_101.txt`
- `labels/train/5802_t_125.txt`
- `labels/train/5802_t_129.txt`
- `labels/train/5802_t_130.txt`
- `labels/train/5802_t_164.txt`
- `labels/train/5802_t_215.txt`
- `labels/train/5802_t_224.txt`
- `labels/train/5802_t_265.txt`
- `labels/train/5802_t_266.txt`
- `labels/train/5802_t_267.txt`
- `labels/train/5803_b_004.txt`
- `labels/train/5803_b_012.txt`
- `labels/train/5803_b_014.txt`
- `labels/train/5803_b_015.txt`
- `labels/train/5803_b_016.txt`
- `labels/train/5803_b_017.txt`
- `labels/train/5803_t_002.txt`
- `labels/train/5803_t_007.txt`
- `labels/train/5805_t_005.txt`
- `labels/train/5806_b_015.txt`
- `labels/train/5806_b_018.txt`
- `labels/train/5806_b_021.txt`
- `labels/train/5807_b_033.txt`
- `labels/train/5807_t_042.txt`
- `labels/train/5807_t_043.txt`
- `labels/train/5808_b_006.txt`
- `labels/train/5808_b_007.txt`
- `labels/train/5808_b_011.txt`
- `labels/train/5808_t_056.txt`
- `labels/train/5809_t_041.txt`
- `labels/train/5809_t_046.txt`
- `labels/train/5809_t_050.txt`
- `labels/train/5809_t_055.txt`
- `labels/train/5809_t_056.txt`
- `labels/train/5810_b_004.txt`
- `labels/train/5810_b_005.txt`
- `labels/train/5810_b_006.txt`
- `labels/train/5810_b_007.txt`
- `labels/train/5811_b_003.txt`
- `labels/train/5811_b_004.txt`
- `labels/train/5811_b_006.txt`
- `labels/train/5811_b_026.txt`
- `labels/train/5811_b_029.txt`
- `labels/train/5812_b_017.txt`
- `labels/train/5812_b_019.txt`
- `labels/train/5812_b_020.txt`
- `labels/train/5812_b_021.txt`
- `labels/train/5812_t_001.txt`
- `labels/train/5812_t_002.txt`
- `labels/train/5812_t_003.txt`
- `labels/train/5812_t_004.txt`
- `labels/train/5813_b_006.txt`
- `labels/train/5813_b_007.txt`
- `labels/train/5813_b_008.txt`
- `labels/train/5813_b_013.txt`
- `labels/train/5813_b_014.txt`
- `labels/train/5814_b_008.txt`
- `labels/train/5814_b_009.txt`
- `labels/train/5814_b_010.txt`
- `labels/train/5814_b_011.txt`
- `labels/train/5814_b_013.txt`
- `labels/train/5814_b_014.txt`
- `labels/train/5814_b_018.txt`
- `labels/train/5814_b_024.txt`
- `labels/train/5814_b_025.txt`
- `labels/train/5814_b_036.txt`
- `labels/train/5814_t_014.txt`
- `labels/train/5814_t_015.txt`
- `labels/train/5814_t_016.txt`
- `labels/train/5814_t_018.txt`
- `labels/train/5818_b_039.txt`
- `labels/train/5818_b_041.txt`
- `labels/train/5822_b_001.txt`
- `labels/train/5830_b_021.txt`
- `labels/train/5830_b_023.txt`
- `labels/train/5830_b_029.txt`
- `labels/train/5830_b_030.txt`
- `labels/train/5830_b_039.txt`
- `labels/train/5830_b_042.txt`
- `labels/train/5830_b_043.txt`
- `labels/train/5830_b_045.txt`
- `labels/train/5830_b_047.txt`
- `labels/train/5830_b_048.txt`
- `labels/train/5830_t_052.txt`
- `labels/train/5830_t_053.txt`
- `labels/train/5897_t_016.txt`
- `labels/train/5909_t_001.txt`
- `labels/train/5996_b_032.txt`
- `labels/train/6089_t_019.txt`
- `labels/train/6089_t_027.txt`
- `labels/train/6090_b_006.txt`
- `labels/train/6090_b_007.txt`
- `labels/train/6091_t_005.txt`
- `labels/val/5805_b_005.txt`
- `labels/val/5805_b_006.txt`
- `labels/val/5902_b_038.txt`
- `labels/test/5810_t_002.txt`
- `labels/test/5810_t_005.txt`
- `labels/test/5831_b_025.txt`
- `labels/test/5831_b_026.txt`
- `labels/test/5831_b_027.txt`
- `labels/test/5831_b_028.txt`
- `labels/test/5831_b_029.txt`
- `labels/test/5831_b_030.txt`
- `labels/test/5831_b_031.txt`

</details>
