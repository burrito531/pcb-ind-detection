# 数据清洗记录

- 源：`D:\doubao\PCB-IND_v4\YOLO`
- 目标：`D:\dsh-work\work\pcb-ind-detection\data\clean`

## 保留

| split | 图片 | 框 | 清洗后空标签 |
|---|---|---|---|
| train | 3833 | 4745 | 115 |
| val | 478 | 638 | 3 |
| test | 478 | 547 | 9 |
| **合计** | **4789** | **5930** | **127** |

## 删除

| 原因 | 条数 |
|---|---|
| `too_small` | 1 |
| `degenerate` | 1 |

## 越界裁剪

共裁剪 0 个框到图像边界内。
