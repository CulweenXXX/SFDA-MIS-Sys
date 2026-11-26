# MM-WHS —— 多模态全心脏分割（CT / MR）

> 论文用数据集说明卡片。内容涵盖来源、基本信息、预处理、划分与可直接引用的描述。

## 1. 基本信息

| 项目 | 内容 |
| --- | --- |
| 任务 | 全心脏多结构语义分割 |
| 模态 | 心脏 CT / MRI（两种模态互为源/目标域） |
| 域数 | 2（CT、MR） |
| 类别 | 0 BG、1 MYO、2 LA、3 LV、4 AA（本地 SFDA 5 类版本） |
| 本地路径 | `/data0/grchen/Data/processed_MMWHS`（当前训练脚本默认） |
| 官方规模 | 120 例（60 CT + 60 MR）；官方训练 20 CT + 20 MR，测试 40 CT + 40 MR |
| 本地划分 | 每种模态 16 例 train / 4 例 val（患者级） |
| 评估指标 | 5 类 Dice / ASSD / HD95 |

## 2. 数据来源与引用

MM-WHS（Multi-Modality Whole Heart Segmentation）为 MICCAI 2017 挑战赛，共 120 例多模态心脏影像。官方标注含 7 个心脏亚结构；本地 SFDA 版本使用其中 5 类（BG / MYO / LA / LV / AA）。

- 挑战赛：MM-WHS 2017（MICCAI 2017）
- 官方文献：Zhuang, X. et al., *Evaluation of algorithms for multi-modality whole heart segmentation: An open-access grand challenge*, Medical Image Analysis, 2019.

```bibtex
@article{zhuang2019mmwhs,
  author  = {Zhuang, Xiahai and Li, Lei and Payer, Christian and others},
  title   = {Evaluation of Algorithms for Multi-Modality Whole Heart Segmentation: An Open-Access Grand Challenge},
  journal = {Medical Image Analysis},
  volume  = {58},
  pages   = {101537},
  year    = {2019},
  doi     = {10.1016/j.media.2019.101537}
}
```

## 3. 标签编码

| 标签值 | 结构 | 说明 |
| --- | --- | --- |
| 0 | BG | 背景 |
| 1 | MYO | 左心室心肌 |
| 2 | LA | 左心房血腔 |
| 3 | LV | 左心室血腔 |
| 4 | AA | 升主动脉 |

> 不同本地版本的 MYO / AA 编号可能相反，使用前务必确认（见第 7 节）。

## 4. 本地目录结构与统计

当前训练/评估脚本（`method/mmwhs/*.py`）默认 `--data-dir /data0/grchen/Data/processed_MMWHS`。该版本已由 MM-WHS 原始数据经 TFRecord 预处理转为逐切片 `.npy`：

```text
processed_MMWHS/
├── ct_train/ct_train_<患者ID>_image_<切片号>.npy
├── ct_val/ct_val_<患者ID>_image_<切片号>.npy
├── mr_train/mr_train_<患者ID>_image_<切片号>.npy
└── mr_val/mr_val_<患者ID>_image_<切片号>.npy
```

每个 `.npy` 为 `(256, 256, 6)` 的堆叠数组：

| 通道 | 内容 | 取值 |
| ---: | --- | --- |
| 0 | 灰度图像 | 已归一化到 `[0, 1]` |
| 1 | BG | 0/1 one-hot |
| 2 | MYO | 0/1 one-hot |
| 3 | LA | 0/1 one-hot |
| 4 | LV | 0/1 one-hot |
| 5 | AA | 0/1 one-hot |

本地统计（逐切片，患者级 train/val）：

| 划分 | 切片数 | 患者数 |
| --- | --- | --- |
| `ct_train` | 4024 | 16 |
| `ct_val` | 1067 | 4 |
| `mr_train` | 1363 | 16 |
| `mr_val` | 337 | 4 |

> 患者级 train/val 划分比例为 16:4，与官方 `Data/MMWHS/split.json` 的划分一致。

## 5. 数据处理

`dataloaders/mmwhs_dataloader.py` 的 `MMWHSDataset`：

1. 读取 6 通道 `.npy`：通道 0 为图像，通道 1–5 为 one-hot 类别；图像通道复制为 3 通道以适配 ImageNet 预训练 backbone；
2. one-hot 通道按下标 `i` 赋值并求和，还原为类别图 `{0,1,2,3,4}`；
3. 先按 `data[:, :, 2:]` 求和剔除**全背景切片**（无前景样本）；
4. Resize 到 256×256；
5. 源域训练：Resize / RandomResizedCrop / ShiftScaleRotate / BrightnessContrast / RandomGamma / GaussNoise / ElasticTransform 完整增强；
6. 目标域适配：仅外观增强（无几何变换）；val/test 只做 Resize；
7. `MMWHSDataset_2transform` 用 `get_transform_adapt` 返回 weak（仅 Resize）/ strong（外观增强）两个视图，供 mean-teacher 类方法使用。

图像值域已归一化到 `[0,1]`，无需再做窗宽/窗位处理。

## 6. SFDA 设置

- **源域**：一种模态的 `*_train`（带标注）训练 source model。
- **目标域**：另一模态的 `*_train`（仅图像）做适配；目标模态的 `*_val` 用于评估。
- **两种设定**：`source=CT, target=MR` 或 `source=MR, target=CT`。
- **脚本入口**：`method/mmwhs/{mt,tent,ccrc,ddfp,iplc,meanpl_sam}.py`，默认 `--data-dir /data0/grchen/Data/processed_MMWHS`。

## 7. 本地其他版本（重要）

`/data0/grchen/Data/` 下存在多个 MM-WHS 版本，混用会导致标签语义错位：

| 路径 | 格式 | 标签说明 |
| --- | --- | --- |
| `Data/processed_MMWHS` | 切片 `.npy`，`(256,256,6)` 堆叠（图像+5 类 one-hot） | 1=MYO, 2=LA, 3=LV, 4=AA（当前使用） |
| `Data/mmwhs_fromCCRC` | 原始 NIfTI 切片，`{ct,mr}/{train,test}/{IMG,GT}` | 原始挑战赛标签，需另行映射 |
| `Data/MMWHS` | 原始 NIfTI + `split.json` | 原始 7 类，预处理源数据 |

> **不要直接混用不同版本的模型权重或标签**：若 MYO / AA 编号相反，评估会出现类别错配。使用前建议先做可视化确认。

## 8. 论文可直接使用的描述

**中文：**

> MM-WHS 数据集包含 60 例心脏 CT 与 60 例心脏 MRI，用于多模态全心脏分割。本工作采用其中的 5 类标注（背景、左心室心肌、左心房、左心室、升主动脉），并将 CT 与 MR 互为源/目标域；每种模态按患者级划分为 16 例训练与 4 例验证。所有切片统一重采样为 256×256，并将灰度图像复制为三通道输入网络；源域训练采用几何与外观增强，目标域适配仅采用外观增强，验证阶段仅做重采样。评价指标为 5 类 Dice、ASSD 与 HD95。

**English:**

> The MM-WHS dataset consists of 60 cardiac CT and 60 cardiac MRI volumes for multi-modality whole-heart segmentation. We adopt its five-class annotation (background, left ventricular myocardium, left atrium, left ventricle, and ascending aorta) and treat CT and MR as source/target domains interchangeably. Each modality is split patient-wise into 16 training and 4 validation cases. All slices are resampled to 256×256 and the grayscale image is replicated to three channels. Source training uses geometric and appearance augmentation, target adaptation uses appearance-only augmentation, and validation uses resampling only. Performance is reported by five-class Dice, ASSD, and HD95.

## 9. 注意事项

- 切片级版本按 `modality_phase_slice` 命名，患者 ID 保留在文件名前缀中，可按前缀做患者级划分。
- 官方为 7 类标注，本地 5 类版本已丢弃部分结构，引用时说明所用类别。
