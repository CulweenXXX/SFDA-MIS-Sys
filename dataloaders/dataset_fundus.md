# Fundus —— 眼底视盘 / 视杯分割

> 论文用数据集说明卡片。内容涵盖来源、基本信息、预处理、划分与可直接引用的描述。

## 1. 基本信息

| 项目 | 内容 |
| --- | --- |
| 任务 | 眼底图像语义分割（视盘 OD / 视杯 OC 两类前景） |
| 模态 | 2D RGB 彩色眼底照片 |
| 域数 | 5 个来源域（本地已下载 Domain1–Domain4，Domain5 未下载） |
| 类别 | 背景、视盘（disc）、视杯（cup） |
| 本地路径 | `/data0/grchen/Data/Fundus` |
| 数据规模 | Domain1: 50/51；Domain2: 99/60；Domain3: 320/80；Domain4: 320/80；Domain5: 81（仅登记） |
| 划分来源 | DPL（Denoised Pseudo-Labeling）的 `disc_cup_split` 划分 |
| 评估指标 | 视杯 Dice、视盘 Dice（可加 ASSD / HD95） |

## 2. 数据来源与引用

- Domain1：Drishti-GS（印度 Aravind 眼科医院），<http://cvit.iiit.ac.in/projects/mip/drishti-gs/mip-dataset2/Home.php>
- Domain2：RIM-ONE r3（西班牙，3 位专家标注）
- Domain3 / Domain4：REFUGE（MICCAI 2018 青光眼挑战赛）training / validation，<https://refuge.grand-challenge.org/>
- Domain5：IDRiD（ISBI 2018），<https://idrid.grand-challenge.org/>（本地未下载）
- 基准划分：Chen et al., *Source-Free Domain Adaptive Fundus Image Segmentation with Denoised Pseudo-Labeling*, MICCAI 2021, <https://arxiv.org/pdf/2109.09735.pdf>

```bibtex
@inproceedings{chen2021dpl,
  author    = {Chen, Cheng and Liu, Quande and Jin, Yueming and Dou, Qi and Heng, Pheng-Ann},
  title     = {Source-Free Domain Adaptive Fundus Image Segmentation with Denoised Pseudo-Labeling},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2021},
  series    = {Lecture Notes in Computer Science},
  pages     = {225--235},
  year      = {2021},
  publisher = {Springer International Publishing},
  doi       = {10.1007/978-3-030-87240-3_22}
}
```

## 3. 数据组织

```text
Fundus/                              # 约 5.1 GB
├── readme.md                        # 原始来源登记
├── Domain1/  (Drishti-GS)
│   ├── train/{image,mask,ROIs/{image,mask}}/
│   └── test/{image,mask,ROIs/{image,mask}}/
├── Domain2/  (RIM-ONE r3)           # image 为 .jpg，mask 为 .png
├── Domain3/  (REFUGE training)      # image 为 .jpg，mask 为 .bmp
├── Domain4/  (REFUGE validation)    # image 为 .jpg，mask 为 .bmp
├── Domain5/                         # 未下载
└── REFUGE/train/ROIs/               # REFUGE 400 张 ROI 全量（未划分）
```

各域 train / test 图像数量：

| 域 | 来源 | train | test | 合计 |
| --- | --- | --- | --- | --- |
| Domain1 | Drishti-GS | 50 | 51 | 101 |
| Domain2 | RIM-ONE r3 | 99 | 60 | 159 |
| Domain3 | REFUGE training | 320 | 80 | 400 |
| Domain4 | REFUGE validation | 320 | 80 | 400 |
| Domain5 | IDRiD | — | — | 81（未下载） |

## 4. 标注编码与预处理

- **标注编码**（8-bit 灰度 PNG，与图像同名）：
  - `0` = 视杯 cup（内部区域）
  - `128` = 视盘环 rim（disc \ cup）
  - `255` = 背景
  - 视杯：`mask == 0`；视盘：`mask == 0` 或 `mask == 128`（两者并集）。
  - 解析逻辑见 `SFDA-DPL-main/dataloaders/custom_transforms.py`（`Normalize_tf` → `to_multilabel`）。
- **ROIs**：以视盘为中心裁剪的 800×800 版本，`ROIs/image` 与 `ROIs/mask` 文件名一一对应；多数 SFDA 方法在 ROI 上训练。
- **归一化**：`img / 127.5 - 1`，将 RGB 像素映射到 `[-1, 1]`。
- **尺寸**：各域原始分辨率不统一（Domain1 ≈ 2045×1752、Domain2 2144×1424、Domain3 2124×2056、Domain4 1634×1634），训练时统一 resize 到网络输入尺寸。
- 目录中的 `.DS_Store`、`._*` 为 macOS 冗余文件，读取时需过滤。

## 5. SFDA 设置

- **源域**：某一 Domain 的 `train`（带标注）训练 source model。
- **目标域**：其余 Domain 的 `train`（仅图像）做适配；目标域 `test`（带标注）用于评估。
- **常用设定**：留一域（leave-one-domain-out），例如 source = Domain1，target = Domain2/3/4。

## 6. 论文可直接使用的描述

**中文：**

> 眼底数据集由 Drishti-GS、RIM-ONE r3 与 REFUGE 四个来源域组成，用于视盘（OD）与视杯（OC）分割。遵循 DPL 提出的 `disc_cup_split` 划分，各域分别包含 50/51、99/60、320/80 与 320/80 例训练/测试图像。原始标注为三值掩码（0：视杯，128：视盘环，255：背景），其中视杯取 `mask=0`，视盘取 `mask∈{0,128}` 的并集。图像归一化至 `[-1,1]` 并统一缩放后输入网络，评价指标为视杯 Dice 与视盘 Dice。

**English:**

> The fundus benchmark consists of four source domains, i.e., Drishti-GS, RIM-ONE r3, and the training/validation splits of REFUGE, for optic disc (OD) and optic cup (OC) segmentation. Following the `disc_cup_split` protocol of DPL, the four domains contain 50/51, 99/60, 320/80, and 320/80 training/test images, respectively. The original annotations are three-valued masks (0: cup, 128: disc rim, 255: background), where the cup is given by `mask=0` and the disc by the union of `mask∈{0,128}`. Images are normalized to `[-1,1]`, resized to the network input, and evaluated by cup Dice and disc Dice.

## 7. 注意事项

- Domain3 与 Domain4 同属 REFUGE，但作为两个独立域使用，避免将其合并后泄漏信息。
- 各域分辨率差异大，跨域比较时务必使用同一 resize 与归一化流程。
- 如引用原始数据集，请分别补充 Drishti-GS、RIM-ONE 与 REFUGE 的官方文献。
