# DINOv3 → YOLOv8-Seg 特征蒸馏项目：设计架构、思路与使用流程

> 版本：v1（2026-12-24）
> 状态：代码开发完成，CPU 端到端冒烟测试通过（训练 / 验证 / 保存 / ONNX 导出）；**尚未在 GPU 与真实线材数据上验证效果**。

---

## 1. 项目目标

在 **不改变 YOLOv8-Seg 网络结构、不增加 RK3588 推理计算量** 的前提下，训练阶段用冻结的 DINOv3 ViT-B/16 作为教师，指导 YOLOv8-Seg Backbone 学习更好的语义特征。

成功标准（按探针实验结果收窄后的目标）：

| 指标 | 期望 | 说明 |
|---|---|---|
| 高反光地面场景误检 | 明显下降 | 主要收益来源：DINOv3 能把反光瓷砖与普通地面归为同一类 |
| 线材 Mask Recall | 不下降，争取提升 | DINOv3 只提供"线缆所在区域"的语义先验，细线形状仍靠 GT 监督 |
| 部署模型 | 与原版完全一致 | 参数量、算子、延迟不变，沿用现有 ONNX → RKNN 流程 |

---

## 2. 总体架构

```
                训练阶段 (PyTorch)                                    部署阶段
 ┌──────────────────────────────────────────────────────────┐
 │  batch["img"]  (增强后, RGB, [0,1], 640x640)               │
 │        │                                                  │
 │        ├──────────────────────────┐                       │
 │        ▼                          ▼                       │
 │  ┌───────────────┐        ┌──────────────────┐            │
 │  │ YOLOv8-Seg    │        │ DINOv3 ViT-B/16   │ 冻结, bf16  │
 │  │ (学生, 可训练) │        │ (教师)             │ ImageNet归一化│
 │  │               │        └────────┬─────────┘            │
 │  │ model[6] P4 ──┼─hook─┐          │ block11 patch 特征     │
 │  │ [B,256,40,40] │      │          ▼ [B,768,40,40]         │
 │  │      │        │      ▼          │                       │
 │  │ Neck + Segment│  kd_adapter     │                       │      ┌──────────────┐
 │  │      │        │  256→768 ───────┤                       │      │ best.pt       │
 │  └──────┼────────┘  (仅训练)       ▼                       │ ───▶ │ = 原版 YOLOv8-Seg│
 │         ▼                    蒸馏 Loss                     │      │  → ONNX → RKNN │
 │   YOLO 分割 Loss          cosine(前景/背景加权) + Gram      │      │  → RK3588 NPU  │
 │         └──────────┬───────────────┘                      │      └──────────────┘
 │                    ▼                                      │
 │  total = L_yolo·B + λ(t)·L_kd·B                           │
 └──────────────────────────────────────────────────────────┘
```

关键原则：**教师和 adapter 只挂在 Trainer 上，不进入 `self.model`**。因此它们不会被 `ModelEMA` 深拷贝，也不会被写入 `best.pt`。

---

## 3. 设计思路与关键决策

### 3.1 为什么是"教师蒸馏"而不是"替换 Backbone"

ViT + 2D RoPE + Attention 在 RK3588 RKNN INT8 下存在算子回退、量化掉点和延迟问题。蒸馏方案只在训练时使用 DINOv3，部署图与原版 YOLOv8-Seg 完全相同。

### 3.2 为什么蒸馏 Backbone P4 (`model[6]`)

640 输入下，YOLOv8-Seg 的 `model[6]` 输出 40×40，与 ViT-B/16 的 patch 网格（640/16=40）严格一致，无需插值，便于做干净的对照实验。

| 层 | 索引 | 640 下形状 (s 模型) | 本项目用途 |
|---|---|---|---|
| Backbone P3 | `model[4]` | [B,128,80,80] | 不蒸馏 |
| **Backbone P4** | **`model[6]`** | **[B,256,40,40]** | **默认蒸馏点** |
| Backbone P5 | `model[9]` | [B,512,20,20] | 不蒸馏 |
| Neck P3 (Proto 输入) | `model[15]` | [B,128,80,80] | 后续可选（需改为多层蒸馏） |

通道数在训练启动时通过一次小尺寸前向自动探测，因此 n / s / m 等不同规模的模型都可直接使用。

### 3.3 投影层放在学生侧（256 → 768）

原设计把可训练 `1x1 Conv (768→256)` 放在教师侧。这个投影层只受蒸馏 loss 约束，优化器可以把教师特征投影到学生已有的子空间，甚至坍缩成常数，使 loss 降低但学生学不到新东西。

本项目改为：**教师特征保持固定**，学生 P4 经 adapter 升维对齐教师：

```
kd_adapter = Conv1x1(c_s → 768, bias=False) → BN → GELU → Conv1x1(768 → 768)
```

训练结束后 adapter 直接丢弃（单独保存为 `kd_adapter_last.pt` 仅供 resume）。

### 3.4 教师输入：必须做 ImageNet 归一化

Ultralytics 的 `batch["img"]` 是 RGB、[0,1]，未做归一化。探针实验显示：不做归一化时，特征与正确特征的余弦相似度只有 **0.24**，几乎是另一种特征。`teacher.py` 在内部完成归一化，并固定 `bgr=0.0`。

教师和学生使用**同一个增强后张量**，所以翻转、缩放、平移、Mosaic 后空间位置天然对齐，不需要离线缓存特征。

### 3.5 Loss 尺度：必须乘 batch_size

`ultralytics/utils/loss.py` 中 `v8SegmentationLoss` 返回 `loss * batch_size`。如果直接 `L_yolo + 0.1·L_cos`，蒸馏项会被稀释几十倍。本项目：

```
total = L_yolo(已×B) + λ(t) · L_kd · B
```

进度条中显示的 `kd_loss` 是**未乘 λ 的原始值**，便于观察收敛。

### 3.6 蒸馏损失

**(a) Padding 屏蔽**：16:9 图像 letterbox 到 640×640 时约 45% 是灰边（值 114）。探针显示灰边处的 DINOv3 特征不是常数，若不屏蔽，近一半 loss 在拟合 padding。填充像素占比 ≥ 50% 的 patch 不参与蒸馏。

**(b) 前景/背景加权 cosine**（默认 `fg_weight=0.6`）：
地面图中细线只占约 1–2% 的 patch，全图平均会让线材区域梯度被淹没。前景掩码来自训练 GT (`batch["masks"]`)，下采样到 40×40 后**膨胀 1 个 patch**（探针显示教师在线缆周围约 1 个 patch 范围都有响应）：

```
L_cos = 0.6 · mean_fg(1 - cos) + 0.4 · mean_bg(1 - cos)
```

`fg_weight=0` 时退化为全图均匀 cosine（Round 1 基线）。

**(c) Gram 关系蒸馏**（可选，默认关闭）：
对齐学生与教师的 patch 两两相似度矩阵（1600×1600），设定与 `dinov3/loss/gram_loss.py` 一致（归一化、负值置零、MSE）。**直接作用于学生原始特征，不需要 adapter**，传递的是"哪些区域属于同一类"的结构关系，目标是抑制反光误检。

### 3.7 蒸馏权重调度

不再拆成"蒸馏训练 + 纯监督微调"两次训练（第二次训练会重新 warmup，可能冲掉蒸馏学到的特征），改为单次训练内调度：

```
进度 ≤ 70%:  λ = kd_lambda
进度 > 70%:  λ 余弦衰减到 kd_lambda_end (默认 0)
```

配合 `close_mosaic=15`，训练末段天然变成"低学习率 + 无 Mosaic + 纯 GT 监督"。

---

## 4. 探针实验结论（`tools/` 下的验证脚本）

| 观察 | 数据 | 对设计的影响 |
|---|---|---|
| 反光瓷砖 vs 普通瓷砖 | cos = 0.73，同属地面簇 | 支持"降误检"目标 |
| 反光瓷砖 vs 墙面壁画 | cos = 0.13 | 语义可区分 |
| 线缆 patch 之间 | cos ≈ 0.82，高于地面内部 | 教师能感知"这里有线" |
| 线缆 vs 地面（黑线白地） | cos ≈ 0.57–0.62 | 有区分度 |
| 线缆 vs 地面（白线灰地） | cos ≈ 0.75–0.78 | 几乎无区分度 |
| 输入 640→1280 | 线缆仍 < 1/4 patch，热力图只略收紧 | 不提高教师分辨率 |
| 不做 ImageNet 归一化 | cos = 0.24 | 必须归一化 |
| 640×384 vs 640×640 | 有效区特征 cos ≈ 0.26 | 教师与学生必须看同形状输入 |

结论：DINOv3 在 40×40 尺度提供的是**区域级语义**，不能直接画出 2px 细线。

---

## 5. 代码结构

```
Sam3-yolo-distill-ultralytics/
├── dinov3/                         # Meta 官方 DINOv3 仓库 + 本地权重
│   └── weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
├── ultralytics/                    # Ultralytics 8.3.237（未修改）
├── dinov3_distill/                 # 本项目
│   ├── teacher.py                  # DINOv3Teacher: 加载/冻结/归一化/bf16/取 patch 特征
│   ├── losses.py                   # padding 屏蔽、前景掩码、cosine KD、Gram KD
│   ├── trainer.py                  # DinoV3DistillSegTrainer
│   ├── train.py                    # 命令行入口（含 --baseline 对照组）
│   └── README.md                   # 本文档
└── tools/
    ├── verify_dinov3_features.py   # 特征探针: PCA / 相似度热力图 / 归一化与 padding 影响
    └── verify_dinov3_wire_scale.py # 线材可分性: 640/960/1280 输入对比
```

### 5.1 `DinoV3DistillSegTrainer` 对原版训练器的改动点

| 覆盖方法 | 作用 |
|---|---|
| `build_optimizer` | 此时 EMA 已建好：创建教师和 adapter、注册 P4 hook、替换训练 criterion；adapter 参数并入同一优化器（跟随 warmup 和 LR 调度） |
| `get_validator` | `loss_names` 追加 `kd_loss` |
| `validate` | 临时给 EMA 模型挂一个补 0 的 criterion，使验证 loss 长度与训练一致；结束后置空，避免写入 checkpoint |
| `optimizer_step` | 模型与 adapter 分别梯度裁剪 |
| `_model_train` | adapter 跟随 train 模式 |
| `on_model_save` 回调 | 保存 `kd_adapter_last.pt` 供 resume |

已验证：`best.pt` 的 state_dict 与原版 `yolov8n-seg.pt` 键完全一致（417 个），pickle 只引用 `torch` / `ultralytics` 类，无残留 hook；ONNX 只含 YOLOv8 标准算子。

---

## 6. 参数说明

### 6.1 蒸馏参数（`train.py` 命令行）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--teacher-weights` | `dinov3/weights/dinov3_vitb16_...pth` | 教师权重 |
| `--teacher-layer` | 11 | ViT block 索引（0–11），11 为最后一层 |
| `--student-layer` | 6 | 学生 hook 的层，默认 Backbone P4 |
| `--kd-lambda` | 1.0 | 蒸馏权重（已按 batch_size 缩放），建议试 0.5 / 1.0 / 2.0 |
| `--kd-decay-start` | 0.7 | 训练进度超过该比例后 λ 余弦衰减到 0 |
| `--fg-weight` | 0.6 | 前景权重；0 = 全图均匀 cosine |
| `--fg-dilate` | 1 | 前景掩码膨胀 patch 数 |
| `--gram-weight` | 0.0 | Gram 关系蒸馏权重；>0 开启 |

### 6.2 训练参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | 必填 | 数据集 yaml（Ultralytics 分割格式） |
| `--model` | `yolov8s-seg.pt` | 学生初始化权重，本地没有会自动下载 |
| `--epochs` / `--batch` / `--imgsz` | 120 / 8 / 640 | batch=8 时 Ultralytics 自动梯度累积到 nbs=64 |
| `--device` / `--workers` | 0 / 4 | |
| `--mosaic` / `--close-mosaic` | 0.5 / 15 | 降低 Mosaic 拼接对教师全局注意力的干扰 |
| `--hsv-s` / `--hsv-v` | 0.4 / 0.25 | 比默认温和，保留反光的真实亮度分布 |
| `--project` / `--name` | `runs/dinov3_distill` / `exp` | 输出目录 |
| `--fraction` / `--seed` | 1.0 / 0 | |
| `--resume` | 关 | 断点续训（会同时加载 `kd_adapter_last.pt`） |
| `--no-plots` | 关 | 不画训练图 |
| `--baseline` | 关 | 不加载教师，用完全相同的超参训练对照组 |

---

## 7. 使用流程

### Step 0：环境准备（一次性）

当前 base 环境存在 **matplotlib 3.7.0 与 numpy 2.2.6 不兼容** 的问题，Ultralytics 加载数据集时会报 `numpy.core.multiarray failed to import`（与本项目无关，普通 YOLO 训练也会失败）。二选一：

```bash
# 方案 A: base 环境降级 numpy (确认 SAM3 等其他任务不依赖 numpy 2)
pip install "numpy<2"

# 方案 B: 单独建训练环境 (推荐)
conda create -n yolo_distill python=3.10 -y && conda activate yolo_distill
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install opencv-python "numpy<2" matplotlib polars pyyaml tqdm psutil onnx onnxsim
```

所有命令都在仓库根目录执行，保证 `import ultralytics` 用的是本地 8.3.237：

```bash
cd /data/Sam3-yolo-distill-ultralytics
python -c "import ultralytics; print(ultralytics.__file__)"   # 应指向 ./ultralytics/__init__.py
```

### Step 1：特征探针（可选，换新场景时建议跑）

```bash
python tools/verify_dinov3_features.py          # 自动选 GPU，无 GPU 用 CPU
python tools/verify_dinov3_features.py cpu
python tools/verify_dinov3_wire_scale.py
```

输入图片放在 `images_samples/`，结果输出到 `tools/out_dinov3_probe/`。查询点坐标在脚本顶部的 `QUERY_POINTS` / `CASES` 中按需修改。

### Step 2：准备数据

- 训练/验证集：Ultralytics 分割格式 yaml（`path / train / val / names`）。
- **高反光难例测试集**（强烈建议单独准备）：包含大量无线材的反光地面图（负样本）+ 反光地面上的线材图。这是衡量"误检下降"的唯一可靠依据。

### Step 3：三组对比实验（同数据、同超参、同 seed）

```bash
# 1. 对照组（无蒸馏）
python -m dinov3_distill.train --data <data.yaml> --name baseline --baseline

# 2. Round 1：P4 全图 cosine
python -m dinov3_distill.train --data <data.yaml> --name kd_p4 --fg-weight 0

# 3. Round 2：前景加权 + Gram
python -m dinov3_distill.train --data <data.yaml> --name kd_fg_gram --fg-weight 0.6 --gram-weight 1.0
```

GPU 显存紧张时先用 `--batch 4`。首次运行建议加 `--epochs 3 --fraction 0.1` 冒烟。

训练中关注：
- 进度条 `kd_loss` 应持续下降（cosine 部分从约 1.0 起步）；
- `box_loss / seg_loss` 与 baseline 相比不应明显变差；如果变差，降低 `--kd-lambda`。

输出：

```
runs/dinov3_distill/<name>/
├── weights/best.pt              # 纯 YOLOv8-Seg，可直接部署
├── weights/last.pt
├── weights/kd_adapter_last.pt   # 仅 resume 用，部署不需要
└── results.csv                  # 含 train/kd_loss 列
```

### Step 4：评估

> 系统 site-packages 中另装有其他版本的 ultralytics，`yolo` 命令可能不会调用本地 8.3.237。
> 以下命令统一在仓库根目录用 `python -c` 调用。

```bash
cd /data/Sam3-yolo-distill-ultralytics

# 验证集 mAP（Box / Mask）
python -c "from ultralytics import YOLO; YOLO('runs/dinov3_distill/kd_p4/weights/best.pt').val(data='<data.yaml>')"

# 难例集: 统计误检 (负样本图上的检出数) 与线材 Mask Recall
python -c "from ultralytics import YOLO; YOLO('runs/dinov3_distill/kd_p4/weights/best.pt').predict(source='<难例目录>', save_txt=True)"
```

对比表建议：

| 实验 | Mask mAP50 | Mask mAP50-95 | 线材 Recall | 反光负样本误检数 |
|---|---|---|---|---|
| baseline | | | | |
| kd_p4 | | | | |
| kd_fg_gram | | | | |

### Step 5：调参顺序

1. `--kd-lambda`：0.5 / 1.0 / 2.0
2. `--fg-weight`：0 / 0.6 / 0.8
3. `--gram-weight`：0 / 0.5 / 1.0
4. `--teacher-layer`：11 / 8（中间层更偏局部纹理）

每次只改一个参数。

### Step 6：部署（与原流程一致）

```bash
python -c "from ultralytics import YOLO; YOLO('runs/dinov3_distill/<name>/weights/best.pt').export(format='onnx', imgsz=640, opset=12)"
# 之后走现有 RKNN Toolkit2 转换流程 (INT8/FP16) → RK3588
```

---

## 8. 已知限制与后续工作

| 项 | 说明 |
|---|---|
| 未在 GPU / 真实数据上验证 | 显存占用、训练速度与实际收益尚无数据（估算 batch=8 约 5 GB 以内，待实测） |
| 仅支持单卡 | DDP 未适配 |
| 只蒸馏单层 | Neck P3（Proto 输入，80×80）多层蒸馏尚未实现 |
| 教师分辨率 | 固定与学生同输入；不做高分辨率教师 |
| 细线精度 | 蒸馏只提供区域语义，细线形状仍依赖 GT（或 SAM3 精修标签） |
| `teacher_layer` 只取一层 | 多层平均 / 多层蒸馏可作为后续实验 |
