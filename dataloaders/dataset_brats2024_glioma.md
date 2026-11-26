# BraTS 2024 Glioma —— 治疗后胶质瘤 MRI 分割

> 论文用数据集说明卡片。内容涵盖来源、基本信息、预处理、划分与可直接引用的描述。

## 1. 基本信息

| 项目 | 内容 |
| --- | --- |
| 任务 | 治疗后（post-treatment）弥漫性胶质瘤亚区分割 |
| 模态 | 4 个多参数 MRI 序列：T1（t1n）、T1-Gd（t1c）、T2（t2w）、T2-FLAIR（t2f） |
| 域数 | 7 家贡献机构（单库多中心） |
| 类别 | 0 背景、1 NETC、2 SNFH、3 ET、4 RC |
| 本地路径 | `/data0/grchen/Data/BraTs2024_Glioma`（下划线，非连字符） |
| 本地规模 | 700 个 case 目录 / 272 位唯一患者 / 约 150 GB |
| 体积尺寸 | 182×218×182，1 mm 各向同性 |
| 评估指标 | lesion-wise Dice 与 lesion-wise HD95 |

## 2. 数据来源与引用

BraTS 2024 为脑肿瘤分割挑战赛（MICCAI 2024）中首次聚焦**治疗后弥漫性胶质瘤**的分割任务，由 7 家机构贡献约 2200 例回顾性数据。

- 官方数据与比赛页面（Synapse）：<https://www.synapse.org/Synapse:syn53708249/wiki/627500>
- 挑战赛论文：Correia de Verdier et al., *The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI*, arXiv:2405.18368
- 官方指标实现：<https://github.com/rachitsaluja/BraTS-2023-Metrics>

```bibtex
@article{deverdier2024brats,
  author  = {Correia de Verdier, Maria and others},
  title   = {The 2024 Brain Tumor Segmentation ({BraTS}) Challenge: Glioma Segmentation on Post-treatment {MRI}},
  journal = {arXiv preprint arXiv:2405.18368},
  year    = {2024},
  url     = {https://arxiv.org/abs/2405.18368}
}
```

## 3. 标签编码

| 标签值 | 亚区 | 说明 |
| --- | --- | --- |
| 0 | 背景 | — |
| 1 | NETC | 非强化肿瘤核心（necrosis / cysts 等） |
| 2 | SNFH | 周围非强化 FLAIR 高信号（水肿、浸润、治疗后改变等） |
| 3 | ET | 强化组织（active tumor / nodular enhancement） |
| 4 | RC | 切除腔（新近或陈旧） |

## 4. 官方预处理

1. DICOM → NIfTI（`dcm2niix`）；
2. HD-BET 颅骨剥离；
3. 仿射配准到 MNI 空间；
4. 重采样为 1 mm 各向同性的 `182×218×182` 体积；
5. 官方按 70% / 10% / 20% 划分 train / validation / test。

## 5. 本地数据与统计

```text
BraTs2024_Glioma/
├── BraTS-GLI-00005-100/
│   ├── BraTS-GLI-00005-100-t1n.nii     # T1（pre-contrast）
│   ├── BraTS-GLI-00005-100-t1c.nii     # T1-Gd（contrast-enhanced）
│   ├── BraTS-GLI-00005-100-t2w.nii     # T2-weighted
│   ├── BraTS-GLI-00005-100-t2f.nii     # T2-FLAIR
│   └── BraTS-GLI-00005-100-seg.nii     # 分割标签，取值 {0,1,2,3,4}
├── BraTS-GLI-00005-101/                # 同一患者不同随访时间点
└── ...                                 # 共 700 个 case 目录
```

| 统计项 | 数值 |
| --- | --- |
| case 目录数 | 700 |
| 唯一患者数（`BraTS-GLI-XXXXX`） | 272 |
| 随访时间点后缀 | 100–109，其中 100 为基线 |
| 多时间点患者数 | 198（纵向数据） |
| 每个 case 文件数 | 5（4 模态 + seg） |
| 体积尺寸 | 182×218×182（1 mm） |

随访时间点分布：

| 后缀 | 100 | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| case 数 | 272 | 198 | 93 | 67 | 37 | 18 | 9 | 4 | 1 | 1 |

> 本地为官方数据的 700 例子集（官方完整训练集规模更大）。

## 6. 本地处理说明

- 当前 `dataloaders/` 下**未包含** BraTS 专用 Dataset；历史/参考实现见 `/data0/grchen/QXF_MMT/dataloaders/brats2024_dataloader*.py`。
- 若按体积训练：4 个模态各自作为通道（共 4 通道）拼接，seg 作为标签；按 `182×218×182` 体积直接输入 3D 网络，或沿轴向切片转为 2D。
- 若做 SFDA：可按时间点（如源域 = 基线 100，目标域 = 随访 101–109）、按机构或按患者构造域划分。
- 评估：`metrics/metrics.py` 的 `dice_brats_onehot` / `assd_brats_onehot` / `hd95_brats_onehot` 将 5 通道预测与标签做 one-hot 对齐，返回 (NETC, SNFH, ET, RC) 四类逐样本指标（空目标返回 NaN）。

## 7. 论文可直接使用的描述

**中文：**

> BraTS 2024 Glioma 数据集聚焦治疗后弥漫性胶质瘤分割，包含 T1、T1-Gd、T2 与 T2-FLAIR 四个 MRI 序列，用于分割非强化肿瘤核心（NETC）、周围非强化 FLAIR 高信号（SNFH）、强化组织（ET）与切除腔（RC）四个亚区。所有体积经颅骨剥离、仿射配准到 MNI 空间并重采样为 1 mm 各向同性的 182×218×182 网格。本地使用 700 例、272 位患者的子集，其中 198 位患者包含多个随访时间点。以患者为单位划分源/目标域，采用 lesion-wise Dice 与 lesion-wise HD95 评价。

**English:**

> The BraTS 2024 Glioma dataset targets post-treatment diffuse glioma segmentation from four MRI sequences (T1, T1-Gd, T2, and T2-FLAIR), with four sub-regions: non-enhancing tumor core (NETC), surrounding non-enhancing FLAIR hyperintensity (SNFH), enhancing tissue (ET), and resection cavity (RC). All volumes are skull-stripped, affinely registered to the MNI space, and resampled to a 1 mm isotropic 182×218×182 grid. We use a local subset of 700 cases from 272 patients, of which 198 patients have multiple follow-up time points. Source/target domains are split at the patient level, and lesion-wise Dice and HD95 are reported.

## 8. 注意事项

- 同一患者存在多个随访时间点，随机划分时务必以**患者为单位**，防止同一患者的不同时相同时出现在源域与目标域造成信息泄漏。
- 本地数据与官方完整数据集规模不同，论文中应说明所用子集。
- 文件扩展名为 `.nii`（非 `.nii.gz`）。
