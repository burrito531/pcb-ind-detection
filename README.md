# PCB-IND 缺陷检测：AOI 候选复判模块

> 一个可以嵌进真实 AOI 产线的小模块：把 AOI 设备报出的可疑 ROI 裁块送进检测模型，判定"真缺陷 / 伪缺陷"并给出类别、位置、置信度。
> 同时这是一个**可复现的迁移学习实验台**：所有改动都有 3-seed 方差基线和对照实验支撑。
>
> 📖 看不懂 E0 / seed / 2σ / mAP@0.5:0.95 / P2 头 / τ 这些词 → 先看 [`docs/GLOSSARY.md`](docs/GLOSSARY.md)（每条都带代码行号）。
> 📄 与官方论文基线（Scientific Data 2026, Table 6）的对齐关系与"为什么不能直接比" → [`docs/PAPER_ALIGNMENT.md`](docs/PAPER_ALIGNMENT.md)。

---

## 1. 这个模块在业务里的位置

AOI（自动光学检测）设备的检出策略天生偏松——宁可多报也不漏报，所以产线上每一块板都会产生大量**候选异常**（candidate）。这些候选里有相当比例是伪缺陷：助焊剂残留、板面纹理、光照不均、工艺痕迹。

传统处理方式是人工作业员逐张看 AOI 裁出来的 ROI 小图复判。这个模块就是把这一步自动化：

```
AOI 设备
   │  报出可疑位置 (x, y, score)
   ▼
[ ROI 裁块 ]  ── 300×300 灰度/彩色 patch
   │
   ▼
[ 本模块：缺陷分类 + 定位 ]  ← 就是这里
   │  {is_defect, class, conf, bbox, latency}
   ▼
[ 复判规则 ]  conf > τ_high → 自动判定
   │          conf < τ_low  → 转人工
   ▼
MES / 复判终端
```

**模块的验收指标不是 mAP，而是产线语言**：

| 指标 | 含义 | 为什么重要 |
|---|---|---|
| 误报率 (false-call rate) | 把 OK 判成 NG 的比例 | 误报高 → 作业员被淹没，产线不愿用 |
| 漏报率 (escape rate) | 把 NG 判成 OK 的比例 | 漏报高 → 流出到客户，这是召回 |
| 单张耗时 | 端到端 p50 / p95 | 决定模块能不能跟上产线节拍 |
| 阈值工作点 | 给定误报率下的召回 | 业务方真正会调的那个旋钮 |

论文口径的 mAP 是**训练阶段的内部指标**；这个模块最终要交付的是"给定误报率 τ 下的召回"曲线。两者都要有，但别混为一谈。

---

## 2. 数据

**PCB-IND v4**（[Zenodo](https://zenodo.org/records/18000850)，DOI `10.5281/zenodo.18000850`，CC BY 4.0）
福建富强精美电路板有限公司 AOI 产线 ROI 裁块，8 类缺陷，4789 张 300×300。

| split | 图片 | 框 |
|---|---|---|
| train | 3833 | 4745 |
| val | 478 | 638 |
| test | 478 | 547 |

- 跨 split 重复图（md5）：**0**
- 空标签（hard negative）：127
- 已修复的标注问题：2 个（1 个退化框、1 个亚像素框）——见 [reports/fix_report.md](reports/fix_report.md)
- 完整审计：[reports/data_audit.md](reports/data_audit.md)

**这个数据集的核心难点**（决定了后面所有实验的设计）：

| 难点 | 数据 | 影响 |
|---|---|---|
| 小目标 | 43.8% 的框 < 32×32px，14.8% < 16×16px，p10 = 14.3px | P3 层（stride 8）在 640 输入下是 80×80，小目标只占 2~3 个格子 |
| 类内尺度差 10 倍 | scratch 中位 256px vs mouse_bite 中位 23px | 报总 mAP 会掩盖真相，必须分类报 AP |
| 类别不平衡 | 12.99 : 1（missing_copper 1715 vs open 132） | open 类 AP 方差极大，必须多 seed |

> **注意：300×300 原图送进 640 输入是上采样，不产生新信息。** 收益来自"更大的特征图让 P3 对应的原图区域变小"，所以正确的说法是「检测器的有效分辨率」，不是「图像分辨率」。这个区分是 E2 实验的立论基础。

---

## 3. 快速开始

```bash
# 环境
conda activate yolo    # ultralytics 8.4.124

# 1. 审计源数据（只读，不修改）
python scripts/01_audit_data.py

# 2. 生成清洗后的镜像 + data yaml
python scripts/02_build_clean.py --overwrite

# 3. 冒烟测试（2 epoch，6% 数据，约 1 分钟）
python scripts/03_smoke_train.py

# 4. 跑实验（配置驱动，见 configs/）
python scripts/run.py e2_scale_320 --dry-run   # 只看最终合并后的参数
python scripts/run.py e2_scale_320 --quick     # 2 epoch / 8% 数据，验证链路
python scripts/run.py e0_baseline_s            # 3 seed 全程
```

实验结果自动落到 `reports/<config>.csv`（每个 seed 一行）和 `reports/<config>.json`（含 mean±std）。

**分批跑同一个实验是正常用法**，不用一次挂满 10 小时：

```bash
python scripts/run.py e0_baseline_s --seeds 0      # 今晚
python scripts/run.py e0_baseline_s --seeds 1 2    # 明天补
```

报告按 seed 做 upsert，不会覆盖已有行，σ 始终按"目前跑过的全部 seed"计算——补完 seed 后 `n_seeds` 变成 3，而不是把前一次的结论冲掉。

两个实现细节值得知道：重跑同一个 seed 时 `exist_ok=False` 会让 ultralytics 新建 `xxx-2` 目录（磁盘上多一份，报告里同 seed 行仍是替换）；`runs/` 已在 gitignore 内，积多了可以直接删。

清洗后的镜像用**硬链接**指向原图，不额外占磁盘（同盘符下 `os.link`）。

### 跑交互 demo

```bash
python app/demo.py                                   # 默认加载 E0 baseline，CPU 可跑
python app/demo.py --weights runs/e4b_class_weight_s0/weights/best.pt
```

业务口径：输入 AOI 报出的 300×300 可疑 ROI → 模型给类别 + 置信度 → **双阈值分流**：
`conf >= 0.50` 自动判 NG 进 MES、`0.25 <= conf < 0.50` 转人工、低于 0.25 放行。
阈值来自 `reports/technical_report.md` §6 的 τ 扫描，不是拍脑袋定的。

### 分析一个 checkpoint

训练日志只给一个 mAP，回答不了"这次改动帮了哪类目标"。分析脚本把同一套 AP 套到切片上：

```bash
# 训练还在跑时看它当前的权重（--device cpu 可以不抢显存）
python scripts/05_analyze.py --run runs/e0_baseline_s_s0 --split val --device cpu

# 训完看测试集
python scripts/05_analyze.py --run runs/e0_baseline_s_s0 --split test

# 关掉 1000 次 bootstrap（默认开，约 7 秒；跑批时想省时间就设 0）
python scripts/05_analyze.py --run runs/e0_baseline_s_s0 --split val --n-boot 0
```

产出 `reports/analysis_<run>_<split>.md`，含下列表：总览、分类别 AP/P/R/F1、按目标尺寸分桶（带样本数）、**类别 × 尺寸桶**、混淆矩阵（带"背景误报"和"漏检"边距）、误报归因（背景误报 / 定位偏差 / 类别混淆）、阈值-误报率-漏报率曲线。

六个读表时要记住的点：

- **AP 用低置信度尾巴，混淆矩阵和误报归因不用。** AP 需要 `conf=0.001` 的全部预测才能画出完整的 PR 曲线，但同一批预测里绝大多数是噪声（val 上 2782 个框对 638 个真值），拿它们统计"误报类型"只会得出"模型满屏乱框"的假象。所以这两张表在 `conf>=0.25` 的工作点上算，表头会写明阈值，`--error-conf` 可改。
- **分桶用等效边长 sqrt(w·h)，边界 16 / 32 / 64 px**（原图像素）。不用面积是因为 `scratch` 的框又长又扁，按面积算"大目标"，但它恰恰不难。
- **分桶的 mAP 是对"桶内出现的每个类别"求平均，所以必须看样本数。** 某桶里只有 2 个框的类别拿到 AP 0，就能把整桶拉低十几点。表里有"最少类别框数"和"只对样本 ≥10 的类别求平均"两列，就是为了识别这种情况。
- **判断尺寸效应要看类别 × 尺寸桶那张表**，不能看桶均值：这个数据集里每个类别占的尺寸范围很窄（`missing_copper` 集中在 tiny/medium，`scratch` 集中在 large），桶均值的差异大部分反映的是"哪些类别住在这里"。
- **预测匹配到范围外真值时，在该桶里算忽略而不是误报**（COCO 的 area-range 规则）。否则每个大缺陷都会在 tiny 桶里变成误报。
- **本报告的 mAP 会略低于训练日志**：这里要求一对一匹配（一个真值只能被一个预测认领），ultralytics 允许重复认领；而且 `best.pt` 是按 `fitness=0.1·mAP50+0.9·mAP50-95` 选的，未必是 mAP50 最高的 epoch。看趋势，不要拿绝对值和日志逐位比。
- **分类别的"可分辨最小差"决定这条结论能不能下**。报告用 1000 次**按图片**重采样给每个类别算出 95% 置信区间，"可分辨最小差 = 2×半宽"。`scratch` / `missing_copper` 是 0.08，`stain` / `spurious_copper` / `open` 是 0.27~0.34——后者即使涨了 0.05 也不能说"有效"，只能记成线索。注意它和 seed 间 σ（0.020 门槛）回答的不是同一个问题：σ 管"同一 val 上比两个方法"，CI 管"对外报绝对数字"。

---

## 4. 目录结构

```
pcb-ind-detection/
├── data/
│   ├── pcb_ind.yaml          # 生成的绝对路径配置
│   └── clean/                # 清洗后的镜像（images 为硬链接）
├── src/pcbdefect/
│   ├── data/                 # audit.py（只读审计）+ clean.py（修复）
│   ├── train/                # 配置驱动训练、seed 控制、结果汇总
│   ├── eval/                 # 分桶 AP、混淆矩阵、错误分析
│   ├── deploy/               # ONNX/TensorRT 导出、端到端分段计时
│   └── service/              # 推理服务（FastAPI）
├── scripts/                  # 可执行入口，编号即执行顺序
├── configs/                  # 每个实验一份 yaml
├── docs/GLOSSARY.md          # 术语表：E0/seed/2σ/P/R/mAP/lr0/P2头/τ… 附代码行号
├── docs/PAPER_ALIGNMENT.md   # 与官方论文基线的对齐与不可比声明
├── LICENSE                   # 代码许可（MIT）
├── reports/                  # 审计报告、实验总表、图表
└── runs/                     # 训练输出（gitignore）
```

---

## 5. 实验进度

| 编号 | 实验 | 状态 | 结果 |
|---|---|---|---|
| — | 数据审计与清洗 | ✅ 完成 | 5930 框保留，2 处标注问题已修，0 泄漏 |
| — | 训练链路冒烟 | ✅ 完成 | train→val→best.pt 全通，4 个单测通过 |
| — | P2 头代价实测 | ✅ 完成 | **s 档（E3 实跑）**：9,458,752 → 9,498,160 参数（+0.42%），21.84 → 27.96 GFLOPs（+28.0%），batch 8→4；**n 档（敏感性）**：+83,792 参数（+3.2%），6.67 → 11.01 GFLOPs（+65%） |
| E0 | 3-seed 方差基线（YOLO11s @640, 100ep） | ✅ 3 seed | **mAP50 0.8320 ± 0.0099**（入门槛 2σ=0.020）、mAP50-95 0.6104 ± 0.0056，见 §3 |
| E1 | 微调策略三组（冻 backbone / 冻→解冻 / 分层 lr） | ✅ 3 组 × 1 seed | 全部不如全参微调：E1a −4.1σ、E1b −1.7σ、E1c −1.5σ（`best.pt` 口径；日志末轮口径为 −7.9σ / −3.2σ / −6.9σ），见 §5.2 |
| E2 | 输入尺度 320 / 640 / 960 | ✅ 各 1 seed | **640 最优**；320 −0.011/便宜 2.6×、960 −0.034（3.4σ）且贵 2.08×，见 §5.1 |
| E3 | P2 检测头（手写 stride-4 分支） | ✅ 1 seed | **0.7792 / 0.5572（−5.3σ / −9.5σ）**：不是“无效”，是**显著有害**；tiny 桶 −0.113、large 桶 −0.133（scratch 漏检），+28% 算力换 −5 点，见 §5.3 |
| E4a | 类别不平衡 · 图片级过采样（13.5:1 → 3.1:1） | ✅ 1 seed | **无效**：mAP50 0.8131（−1.9σ）、mAP50-95 −2.5σ；scratch 0.934→0.877，见 §5.4.2 |
| E4b | 类别不平衡 · cls BCE 按 1/√freq 加权 | ✅ 3 seed | **不显著**：mAP50 0.8460 ± 0.0159（+1.4σ）/ 本仓库 0.8324 ± 0.0171（+0.7σ）；补 seed 把单 seed 的“+2.8σ”打回原形，见 §5.4.2 |
| E5 | 异构架构对照（RT-DETR-l） | ⬜ 可选，优先级最低 | — |
| E6 | ONNX/TensorRT + 端到端分段计时 | ✅ CPU/ONNX + GPU PyTorch + TensorRT FP16 | 端到端 p50：ONNX CPU 98.6 ms / PyTorch GPU FP32 25.7 ms / **TensorRT FP16 16.9 ms（59.1 FPS）**；FP16 推理只占 4.3 ms、预处理+H2D 反成大头 9.0 ms；val mAP50 0.8184→0.8241、mAP50-95 0.6106→0.6028；τ 表见 `reports/deploy_bench.md`，图 `figures/deploy_curve.png`，见 §6 |
| E6-dyn | 动态 batch 吞吐（TRT FP16，batch 1→16） | ✅ 1 个引擎 · 5 档 batch | 每张延迟 17.9→14.5 ms（**−19%**）、吞吐 55.9→69.1 张/秒（**+24%**）；推理段摊薄 1.75×，但 batch≥4 后 CPU 预处理+NMS 占每张 **70%** → 瓶颈是预处理不是模型；图 `figures/dynamic_batch.png`，见 §6.4 |
| E7 | 混淆对专项 · 二阶段 ROI 复判（ResNet18 @160px 裁块） | ✅ 1 seed | **单框局部放大不解决类别混淆**：分类器 val acc 0.833（stain 0.595 / open 0.571 最差），复判三变体全部变差——V1 **−0.049**、V2 −0.057、V3 −0.018（基线 0.8072）；预注册 4 条预测 2 命中 2 推翻，见 §5.6 |
| **T1** | **一次性 test 复核（交付口径，E0-s0 best.pt）** | ✅ 仅此一次 | **test mAP50 0.7164 / mAP50-95 0.5164**（ultralytics 口径；本仓库一对一口径 0.7089 / 0.5204）；TRT FP16 0.7241 / 0.5296；**val 0.832 偏乐观约 0.10**，交付只报 test。val 与 test 间差异来自分类别普降 + test 构成更难 + 略暗，见 §5.7 |
| E8 | 强颜色增广（论文建议，`hsv_h 0.015/s 0.7/v 0.4`） | ✅ 3 seed | **不显著**：日志口径 0.8406 ± 0.0128（**+0.0086 = 0.87σ**，门槛 0.020）；本仓库口径 0.8233 ± 0.0151（+0.05σ）；stain −0.024、spurious −0.004；预注册 1 命中 / 2 前件不成立 / 3 部分命中 / 4 不触发，见 §5.8 |
| R1 | 论文协议复现（YOLO11n @640 300ep SGD batch32 copy_paste 0.5） | ⬜ 候选，未做（test 名额已被 T1 用掉，不再做） | — |

显著性规则：**任何改动，提升小于 2σ（E0 测得的 seed 间标准差）一律判为不显著。**

> P2 头的算力代价是先量后跑的结果，不是估计。**E3 跑的是 s 档**：`yolo11s` 9,458,752 参数 / 21.84 GFLOPs@640，加 P2 分支后 9,498,160 / 27.96（**+0.42% 参数、+28.0% 算力**），stride 从 `[8,16,32]` 变成 `[4,8,16,32]`，batch 8→4。顺带量了 n 档作对照：+3.2% 参数、**+65%** 算力——同一个结构在小模型上的相对代价高得多，这是"改动代价必须绑定模型档位"的实例。**多出来的近三成算力换来的收益是否值，E3 已经回答：不值。** 实测 mAP50 0.8320 → 0.7792（−5.3σ）、mAP50-95 0.6104 → 0.5572（−9.5σ）；而且证伪性预测被反向打破——P2 不只是白干，它把 `scratch` 的召回从 0.90 级打到 0.51。这条已写进"失败案例"而不是"改进点"。

### 单 epoch 实测成本（`reports/timing.json`）

| 配置 | 每 epoch | 100 ep × 3 seed | 60 ep × 3 seed |
|---|---|---|---|
| YOLO11n @640 b8 | 114.8 s | 9.6 h | 5.7 h |
| YOLO11s @640 b8 | 119.5 s | 10.0 h | 6.0 h |

**一个反直觉的实测结论：YOLO11s 只比 YOLO11n 慢 4%。** 在这个数据集上，一个 epoch 的时间由数据加载（4 workers、mosaic 拼图、每 epoch 478 张验证）决定，不是由 GPU 决定，所以"用 n 代替 s 省时间"的假设不成立——**消融可以直接在 s 上做**，结论不需要再换模型复核。这也是为什么所有排期都用实测秒数而不是 FLOPs 比例来推。

---

## 6. 已知问题

- `open` 类仅 132 个框，单类 AP 方差大，需要 3 seed 才敢下结论。
- `scratch` 的标注框偏松（中位 256px，几乎横跨整图），会拉低 mAP@0.5:0.95，但这是标注协议问题不是模型问题。
- 127 个空标签待人工抽查：如果其中其实是漏标，会直接压低 recall。清单见 `reports/empty_label_review.csv`。
- 数据只有 2D patch，无深度、无全板上下文，不能直接用于全板搜索场景。
- **6 GB 显存 + Windows 桌面占用（约 1.7 GB）会导致 PyTorch 显存分配器碎片化**：报错形如 `memory allocation failed ... while trying to allocate 20971520 bytes (free: 4334813184)`，接着 `CUDA error: invalid resource handle`（4.3 GB 空闲却分配不出 20 MB）。当前缓解措施是 `pcbdefect/__init__.py` 里的 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`。**注意：最初用的是 `expandable_segments:True`，而 PyTorch 在 Windows 上并不支持这个选项**（会打印 `expandable_segments not supported on this platform` 但继续跑），当时那两次"修好了"只是运气。若崩溃复现，先降 batch 再怀疑模型。
- 训练是 data-loader bound 而不是 GPU bound（见上方实测），所以提速要从 `workers` / `cache='ram'` 入手，不是改模型。

---

## 7. 许可与引用

- **本仓库代码**（`src/`、`scripts/`、`configs/`、`reports/`、`docs/` 等）：MIT License，见 [`LICENSE`](LICENSE)。
- **PCB-IND 数据集**（图像与标注，未随本仓库分发）：**CC BY 4.0**，由福建技术师范学院 Yan Hao 等发布。使用时须同时引用数据集论文与 Zenodo 记录，并保留 CC BY 4.0 的署名要求。
- `reports/`、`figures/`、`docs/` 中的数字与图表为本仓库自行复现的产物；`deploy/` 下的模型文件与 `runs/` 训练产物不纳入版本控制。

数据集引用：

```
Yan, Hao. PCB-IND: Industrial Printed Circuit Board Surface Defect Dataset for Object Detection.
Zenodo. https://doi.org/10.5281/zenodo.18000850
```

论文引用（Scientific Data 2026）：

```
Hao, Y. et al. Industrial Printed Circuit Board Surface Defect Dataset for Object Detection.
Scientific Data (2026). https://doi.org/10.1038/s41597-026-07684-4
```

使用本数据集需同时引用关联论文与 Zenodo 记录。
