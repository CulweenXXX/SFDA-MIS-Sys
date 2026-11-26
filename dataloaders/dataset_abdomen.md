# Abdomen —— 腹部多器官 CT / MRI 分割

> 论文用数据集说明卡片。内容涵盖来源、基本信息、预处理、划分与可直接引用的描述。

## 1. 基本信息

| 项目 | 内容 |
| --- | --- |
| 任务 | 腹部多器官语义分割（4 类器官） |
| 模态 | 腹部 CT（BTCV）/ MRI（CHAOS），两模态互为源/目标域 |
| 域数 | 2（CT、MR） |
| 类别 | 0 BG、1 spleen、2 right kidney、3 left kidney、4 liver |
| 本地路径 | `/data0/grchen/Data/Abdomen`（约 2.1 GB） |
| 本地划分 | 逐切片 `.npz`，患者级 train/test |
| 评估指标 | 4 类 Dice / ASSD / HD95 |

## 2. 数据来源与引用

本地数据由 **DFG**（Dual Feature Guided）工作整理发布（IEEE TMI 2025），使用其 `SymmAdapt` 公开数据，原始来源登记见 `/data0/grchen/Data/Abdomen/数据来源说明.txt`：

- 原始项目：<https://github.com/tal-grossman/SymmAdapt_public>
- 关联工作（SFDA 方法，Dual Feature Guided auto-prompting）：<https://github.com/xmed-lab/DFG>
- CT 来源：BTCV（Beyond the Cranial Vault）腹部多器官分割，MICCAI 2015 workshop
- MR 来源：CHAOS（Combined CT-MR Healthy Abdominal Organ Segmentation），Medical Image Analysis 2021

```bibtex
@article{kavur2021chaos,
  author  = {Kavur, A. Emre and Gezer, N. Sinem and Bar{\i}{\c{s}}, Mustafa and others},
  title   = {{CHAOS} Challenge -- Combined ({CT}-{MR}) Healthy Abdominal Organ Segmentation},
  journal = {Medical Image Analysis},
  volume  = {69},
  pages   = {101950},
  year    = {2021},
  doi     = {10.1016/j.media.2020.101950}
}

@misc{landman2015btcv,
  author = {Landman, Bennett and Xu, Zhoubing and Igelsias, Juan and Styner, Martin and Langerak, Thomas and Klein, Arno},
  title  = {{MICCAI} Multi-Atlas Labeling Beyond the Cranial Vault -- Workshop and Challenge},
  year   = {2015},
  note   = {Synapse DOI: 10.7303/syn3193805},
  url    = {https://www.synapse.org/#!Synapse:syn3193805/wiki/217789}
}
```

## 3. 标签编码

| 标签值 | 结构 | 说明 |
| --- | --- | --- |
| 0 | BG | 背景 |
| 1 | spleen | 脾 |
| 2 | right kidney | 右肾 |
| 3 | left kidney | 左肾 |
| 4 | liver | 肝 |

> 该编码与 `dataloaders/abdomen_dataloader.py` 顶部注释及 CSV 索引的 `label` 列一致。注意 Kaggle BTCV 常见的 “1=spleen, 2=liver…” 编号不同，不可混用。

## 4. 本地目录结构与统计

```text
Abdomen/
├── 数据来源说明.txt               # 原始来源登记（SymmAdapt / DFG）
├── data_info_ct.ipynb             # CT 数据检查 notebook
├── data_info_mr.ipynb             # MR 数据检查 notebook
├── dataloaders/                   # 随数据分发的参考 Dataset
├── MR/
│   ├── train/*.npz                # CHAOS MRI 逐切片
│   ├── train_index.csv            # dataset,id,slice,type,task,organ,label,npz_file
│   ├── test/*.npz
│   └── test_index.csv
└── CT/
    ├── train/*.npz                # BTCV CT 逐切片
    ├── train_index.csv
    ├── test/*.npz
    └── test_index.csv
```

本地统计（逐切片，患者级 train/test 已划分）：

| 模态 | 来源 | 划分 | 切片数 | 患者数 |
| --- | --- | --- | --- | --- |
| MR | CHAOS | train | 393 | 16 |
| MR | CHAOS | test | 99 | 4 |
| CT | BTCV | train | 680 | 24 |
| CT | BTCV | test | 198 | 6 |

索引 CSV 的每行对应一个（切片, 器官）记录；同一 `npz_file` 因包含多个器官而重复出现，可按 `organ` / `label` 筛选含特定器官的切片。

## 5. 数据格式与预处理

- **文件命名**：`<模态>/<train|test>/<patientID>_<slice>.npz`（CT 如 `0001_14.npz`，MR 如 `IMG-0001-21_0.npz`）。
- **数组键**：`image`、`label`。
  - `image`：`(256, 256, 3)`，float，灰度复制为 3 通道，值域约 `[0, 1]`；
  - `label`：`(256, 256)`，`uint8`，取值 `{0,1,2,3,4}`。
- **预处理**：图像已 resize 到 256×256 并归一化到 `[0,1]`，训练脚本一般只做增强，无需再做窗宽/窗位处理。
- **索引 CSV**：列为 `dataset,id,slice,type,task,organ,label,npz_file`。

## 6. Dataset 用法

`dataloaders/abdomen_dataloader.py`：

```python
from dataloaders.abdomen_dataloader import AbdomenDataset, AbdomenDataset_2transform

# sites：'MR' / 'CT'（或列表），phase：'train' / 'test'
ds = AbdomenDataset('/data0/grchen/Data/Abdomen', sites='CT', phase='train', mode='source')
```

- 路径规则：`os.path.join(rootdir, site, phase)`，即 `.../Abdomen/CT/train`。
- `AbdomenDataset`：`mode='source'` 且 `phase='train'` 时使用完整几何+外观增强（Resize / RandomResizedCrop / ShiftScaleRotate / BrightnessContrast / Gamma）；其余情况仅 Resize。
- `AbdomenDataset_2transform`：使用 `get_transform_adapt`（仅外观增强），返回 weak/strong 两个视图 `(sample_w, sample_s)`，适合 mean-teacher 类方法。
- 返回字典：`{'image', 'label', 'img_name'}`；图像转为 `float32` / CHW，标签转为 `long`。

## 7. SFDA 设置

- **源域**：一种模态的 `train`（带标注）训练 source model；**目标域**：另一模态的 `train`（仅图像）做适配。
- **评估**：目标模态的 `test` 划分带标注，可直接计算 4 类 Dice / ASSD / HD95。
- **两种设定**：`source=CT, target=MR` 或 `source=MR, target=CT`。
- `method/abdomen/` 下的 IPLC / Tent / MT-CBMT / CCRC / DDFP 等脚本共享该设置；目标域 `train/` 适应、`test/` 评测。

## 8. 论文可直接使用的描述

**中文：**

> 腹部数据集由 BTCV CT 与 CHAOS MRI 两个公开来源构成，用于脾、右肾、左肾与肝四类器官分割，并将 CT 与 MR 互为源/目标域。所有切片统一重采样为 256×256 并归一化至 `[0,1]`，灰度图像复制为三通道输入网络。本地按患者级划分为 CT 680/198 与 MR 393/99 个训练/测试切片。源域训练使用几何与外观增强，目标域适配仅使用外观增强。评价指标为 4 类 Dice、ASSD 与 HD95。

**English:**

> The abdominal benchmark is built from two public sources, i.e., BTCV CT and CHAOS MRI, for spleen, right kidney, left kidney, and liver segmentation, with CT and MR serving as source/target domains interchangeably. All slices are resampled to 256×256 and normalized to `[0,1]`, with the grayscale image replicated to three channels. The local patient-level split contains 680/198 CT and 393/99 MR training/test slices. Source training uses geometric and appearance augmentation, while target adaptation uses appearance-only augmentation. Performance is reported by four-class Dice, ASSD, and HD95.

## 9. 注意事项

- `train_index.csv` / `test_index.csv` 为“切片-器官”级索引，按切片统计时需按 `npz_file` 去重。
- 图像为三通道堆叠（三通道相同），若需要单通道输入应在 Dataset 中取其一。
- 引用时请同时引用数据整理工作（DFG/SymmAdapt）与原始来源（CHAOS、BTCV）。
