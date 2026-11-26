# M&MS —— 多中心、多厂商、多疾病心脏 MRI 分割

> 论文用数据集说明卡片。内容涵盖来源、基本信息、预处理、划分与可直接引用的描述。

## 1. 基本信息

| 项目 | 内容 |
| --- | --- |
| 任务 | 短轴心脏 cine-MRI 语义分割（LV / MYO / RV） |
| 模态 | 2D+time 短轴心脏 cine-MRI（逐帧 2D 切片） |
| 域数 | 4 个扫描仪中心 A / B / C / D |
| 类别 | 0 背景、1 LV（左心室腔）、2 MYO（左心室心肌）、3 RV（右心室腔） |
| 本地路径 | `/data0/grchen/Data/M&MS` |
| 官方规模 | 375 例（4 厂商、6 医院、3 国家） |
| 本地划分 | A 域拆为 train/valid/test；B/C/D 仅保留 train |
| 评估指标 | Dice / ASSD / HD95（按 volume 聚合并取均值） |

## 2. 数据来源与引用

M&MS（Multi-Centre, Multi-Vendor & Multi-Disease Cardiac Image Segmentation）为 MICCAI 2020 挑战赛，成果发表于 IEEE TMI 2021，由 Universitat de Barcelona 组织。

- 挑战赛官网：<https://www.ub.edu/mnms/>（页面可能暂时不可访问）

```bibtex
@article{campello2021mms,
  author  = {Campello, Victor M. and Gkontra, Polyxeni and Izquierdo, Cristian and others},
  title   = {Multi-Centre, Multi-Vendor and Multi-Disease Cardiac Segmentation: The {M\&Ms} Challenge},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {40},
  number  = {12},
  pages   = {3543--3554},
  year    = {2021},
  doi     = {10.1109/TMI.2021.3090082}
}
```

## 3. 域组成与本地统计

| 域 | 扫描仪厂商 | 本地角色 |
| --- | --- | --- |
| A | Siemens | 源域（train / valid / test 均有图像与标注） |
| B | Philips | 目标域（仅 train） |
| C | GE | 目标域（仅 train） |
| D | Canon | 目标域（仅 train） |

本地统计（文件数 = 帧数；同一患者可有多帧，文件名后缀为帧号，如 `A0S9V9_0` / `A0S9V9_9`）：

| 划分 | A | B | C | D | 合计 |
| --- | --- | --- | --- | --- | --- |
| train | 135 帧 / 77 人 | 250 帧 / 125 人 | 150 帧 / 75 人 | 100 帧 / 50 人 | 635 帧 / 327 人 |
| valid | 19 帧 / 19 人 | — | — | — | 19 帧 |
| test | 38 帧 / 19 人 | — | — | — | 38 帧 |

> 官方 M&MS 共 375 例；本地为预处理后的重划分版本。A 域 train 中有 19 位患者仅含 1 帧。

## 4. 本地目录结构

```text
M&MS/
├── train/
│   ├── img/{A,B,C,D}/              # *.nii.gz，256×256×N，float32，已归一化到 [-1,1]
│   ├── lab/{A,B,C,D}/              # <name>_gt.nii.gz，取值 {0,1,2,3}
│   └── fsm_mask/{B,C,D}/           # 目标域辅助浮点掩码（.npy）
├── valid/
│   ├── img/A/                      # 仅 A 域
│   └── lab/A/
└── test/
    ├── img/A/                      # 仅 A 域
    └── lab/A/
```

## 5. 数据格式与预处理

- **图像**：`<患者ID>_<帧号>.nii.gz`，三维体积 `256×256×N`（深度 N 约 6–16，常见为 10），float32，像素范围已归一化到 `[-1, 1]`。
- **标签**：`<患者ID>_<帧号>_gt.nii.gz`，与图像同尺寸，取值 `{0,1,2,3}` = {背景, LV, MYO, RV}。
- **切片化与窗宽处理**（`dataloaders/mms_dataloader.py`）：
  1. 读取 NIfTI 体积；
  2. 训练阶段 `crop_depth` 统一为 10 层（不足补零，超出截取连续 10 层）；valid/test 保留原始深度；
  3. `winadj_mri`：按 1% / 99% 分位数裁剪后线性映射到 `[-1, 1]`；
  4. 保持层数，将 H/W 用双线性插值 resize 到 256×256（标签用最近邻）；
  5. 单通道复制为 3 通道以适配 ImageNet 预训练 backbone；
  6. 源域训练使用几何 + 外观增强；目标域适配仅用外观增强。
- **fsm_mask**：`train/fsm_mask/{B,C,D}/` 为与目标域一一对应的 float32 数组，形状 `(10, 224, 224)`，为浮点辅助掩码而非离散类别标签；含义需结合生成脚本使用，不可当作分割 GT。

## 6. 切片级版本 `processed_mms`（可选）

`/data0/grchen/Data/processed_mms/`（约 4.6 GB）由 `dataset_test/mms_deal.py` 从 `Data/M&MS` 转换而来：

```text
processed_mms/
├── train/img/<域>/<患者ID>_<帧号>_<切片号>.npy   # (1,256,256)，[-1,1]
├── train/lab/<域>/<患者ID>_<帧号>_<切片号>.npy   # (1,256,256)，{0,1,2,3}
├── valid/...
└── test/...
```

## 7. SFDA 设置

- **源域 → 目标域**：A → B / C / D。
- **K 折**：`kfold_splits/mms/kfold_{B,C,D}.json`，患者级 5 折（train:val:test ≈ 7:1:2），确保同一患者的多帧不跨折泄漏。
- **适应数据**：目标域 train 划分的无标注图像；**评估**：各折 val/test 的 GT。
- `method/mms/` 下的 IPLC / Tent / MT-CBMT / CCRC / EMSC 等脚本共享该划分。

## 8. 论文可直接使用的描述

**中文：**

> M&MS 数据集包含来自 4 种扫描仪厂商（Siemens、Philips、GE、Canon）的短轴心脏 cine-MRI，用于左心室腔（LV）、左心室心肌（MYO）与右心室腔（RV）分割。遵循挑战赛设定，以 A 域为源域，B/C/D 为目标域，采用患者级 5 折交叉验证（train:val:test ≈ 7:1:2）。每个体积统一处理为 10 层短轴切片，按 1%/99% 分位数裁剪窗宽后归一化至 `[-1,1]`，并缩放至 256×256，单通道复制为三通道输入网络。评价指标为 Dice、ASSD 与 HD95，按体积聚合后取均值。

**English:**

> The M&MS dataset provides short-axis cardiac cine-MRI from four scanner vendors (Siemens, Philips, GE, and Canon) for left ventricular cavity (LV), left ventricular myocardium (MYO), and right ventricular cavity (RV) segmentation. Following the challenge setting, domain A is used as the source and domains B/C/D as targets under a patient-level 5-fold cross-validation protocol (train:val:test ≈ 7:1:2). Each volume is cropped to 10 short-axis slices, clipped at the 1st/99th percentiles, normalized to `[-1,1]`, resized to 256×256, and replicated to three channels. Performance is reported by Dice, ASSD, and HD95, aggregated per volume.

## 9. 注意事项

- 必须以**患者为单位**划分，避免同一患者多帧同时出现在源域与目标域。
- 目标域 B/C/D 没有独立 test 划分，严格留出测试集需自行按患者重新划分。
- `fsm_mask` 不是 GT，勿用于监督或评估。
