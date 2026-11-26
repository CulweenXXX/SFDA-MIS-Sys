# 方法复现说明（method/）

本目录在**统一的实验协议**下复现/适配了一批医学图像分割的**源域无监督域适应（Source-Free Domain Adaptation, SFDA）**方法，用于公平对比。所有方法共享同一套 DeepLabv3+/MobileNetV2 网络、数据加载、训练/评测流程；每个方法在每个数据集上对应一个可独立运行的脚本，方法之间的差异集中在伪标签生成、损失函数和模型更新逻辑。

脚本按数据集拆分为三个子目录：

| 子目录 | 数据集 | 任务 | 域设置 |
| --- | --- | --- | --- |
| `method/mms/` | M&MS 多中心心脏 MRI | 4 类：BG / LV / MYO / RV | A → B/C/D，患者级 5 折 |
| `method/abdomen/` | 腹部 CT / MRI | 5 类：BG / Spleen / R.Kidney / L.Kidney / Liver | CT ↔ MR |
| `method/mmwhs/` | MM-WHS 全心脏 CT / MRI | 5 类：BG / MYO / LA / LV / AA | CT ↔ MR |

> **关于 `mmsc`**：当前仓库没有 `mmsc.py`。M&MS 上的双学生方法对应 `method/mms/emsc.py`（EMSC, Entropy-aware Mutual Student Co-training）。本页按 **EMSC** 记录；如果后续新增了独立的 MMSC 实现，再补充对应条目。
>
> 本页涉及方法的 BibTeX 统一放在 **`method/references.bib`**。

---

## 0. 方法总览

### 0.1 已实现方法

| 方法 | 论文来源 | 官方代码 | 脚本覆盖 |
| --- | --- | --- | --- |
| IPLC | MICCAI 2024（扩展版 IPLC+，IEEE JBHI 2025） | https://github.com/HiLab-git/IPLC | M&MS / Abdomen / MM-WHS |
| Tent | ICLR 2021, arXiv:2006.10726 | https://github.com/DequanWang/tent | M&MS / Abdomen / MM-WHS |
| ProtoContrast | MICCAI 2023, arXiv:2307.09769 | https://github.com/CSCYQJ/MICCAI23-ProtoContra-SFDA | 仅 M&MS |
| MT / CBMT | MICCAI 2023, arXiv:2307.09973 | https://github.com/lloongx/SFDA-CBMT | M&MS / Abdomen / MM-WHS |
| CCRC | MICCAI 2025 | https://github.com/aoge1993/SFDA-CCRC | M&MS / Abdomen / MM-WHS |
| EMSC（`mmsc`） | ICMR 2026, DOI:10.1145/3805622.3810677 | 本仓库未引用官方代码 | 仅 M&MS |
| DDFP | Knowledge-Based Systems 2025, arXiv:2505.09927 | https://github.com/YYinn/SFDA-DDFP | Abdomen / MM-WHS |
| MeanPL | 内部双学生 Mean Teacher 扩展（基于 CBMT） | — | M&MS / Abdomen / MM-WHS |
| MeanPL-SAM | MeanPL + SAM-Med2D 非对称监督 | — | M&MS / Abdomen / MM-WHS |

### 0.2 方法–数据集矩阵

| 方法 | `method/mms` | `method/abdomen` | `method/mmwhs` |
| --- | --- | --- | --- |
| IPLC | `iplc.py` | `iplc.py` | `iplc.py` |
| Tent | `tent.py` | `tent.py` | `tent.py` |
| ProtoContrast | `procontrast.py` | — | — |
| MT / CBMT | `mt.py` | `mt.py` | `mt.py` |
| CCRC | `ccrc.py` | `ccrc.py` | `ccrc.py` |
| EMSC | `emsc.py` | — | — |
| DDFP | — | `ddfp.py` | `ddfp.py` |
| MeanPL | `meanpl.py` / `meanpl_woKL.py` | — | — |
| MeanPL-SAM | `meanpl_sam*.py` | `meanpl_sam.py` | `meanpl_sam.py` |
| 仅评测 | — | `supervised_check.py` | `supervised_check.py` |

### 0.3 历史脚本

`UPL`、`DPL`、`PTBN` 的旧占位脚本已从当前工作区移除，因此不在上表中。三者对应的文献条目仍保留在 `method/references.bib`，旧实现/计划说明见第 5 节；如需恢复实现，可从 git 历史或上游仓库取回。

### 0.4 BibTeX 键索引

| 条目 | `method/references.bib` 中的键 |
| --- | --- |
| IPLC | `zhang2024iplc` |
| IPLC+ | `zhang2025iplcplus` |
| UPL-SFDA | `wu2023uplsfda` |
| Tent | `wang2021tent` |
| ProtoContrast | `yu2023protocontrast` |
| MT / CBMT | `tang2023cbmt` |
| DPL | `chen2021dpl` |
| PTBN | `nado2020ptbn` |
| CCRC | `ma2025ccrc` |
| EMSC | `chen2026emsc` |
| DDFP | `yin2025ddfp` |
| SAM-Med2D | `cheng2023sammed2d` |
| M&MS 数据集 | `campello2021mms` |
| MM-WHS 数据集 | `zhuang2019mmwhs` |
| CHAOS（Abdomen MRI） | `kavur2021chaos` |
| BTCV（Abdomen CT） | `landman2015btcv` |

---

## 1. 统一实验协议

### 1.1 数据集、源模型与评测

| 项目 | M&MS | Abdomen | MM-WHS |
| --- | --- | --- | --- |
| 数据根目录 | `/data0/grchen/Data/M&MS` | `/data0/grchen/Data/Abdomen` | `/data0/grchen/Data/mmwhs` |
| 类别数 | 4（BG / LV / MYO / RV） | 5（BG / Spleen / R.Kidney / L.Kidney / Liver） | 5（BG / MYO / LA / LV / AA） |
| 源域 → 目标域 | A → B/C/D | CT ↔ MR | CT ↔ MR |
| 源模型 | `logs_train/mms/A/source_model_mms.tar` | CT: `logs_train/abdomen/CT/checkpoint_100.pth.tar`；MR: `logs_train/abdomen/MR/checkpoint_160.pth.tar` | CT: `logs_train/mmwhs/ct/checkpoint_45.pth.tar`；MR: `logs_train/mmwhs/mr/checkpoint_120.pth.tar` |
| 目标域划分 | `kfold_splits/mms/kfold_{B,C,D}.json`，患者级 5 折（train:val:test ≈ 7:1:2） | 目标域 `train/` 适应，`test/` 评测 | 目标域 `train/` 适应，`val/` 评测 |
| 适应数据 | 仅目标域 train 划分的**无标注**图像 | 同左 | 同左 |
| 评测数据 | 各折 val/test（GT 仅用于评测） | `test/` | `val/` |
| 输出 | `logs_target/mms/{target}/{note}/fold_{i}/` | `logs_target/abdomen/{target}/{note}/` | `logs_target/mmwhs/{target}/{note}/` |

- **网络**：DeepLabv3+ / MobileNetV2，`output_stride=16`，SyncBN（`networks/deeplabv3.py`）。
- **评测**：`utils/metrics.py` 将切片拼回 volume，丢弃 GT 全空切片，按 volume 计算 Dice / ASSD / HD95，再取均值±std；各数据集的类别名和 collect 函数在对应脚本内指定。
- **日志**：每个实验目录写入 `result.txt`（命令行、Source Only、各阶段指标）和 `loss.txt`。
- **注意**：Abdomen 脚本中的 `val_loader` 实际读取的是目标域 `test/`；MM-WHS 脚本读取的是 `val/`。跨方法比较时以脚本实际评测集为准。

### 1.2 M&MS K 折运行

```bash
bash run_kfold_tent.sh          # Tent
bash run_kfold_iplc.sh          # IPLC（需要 SAM-Med2D，见 2.1）
bash run_kfold_mt.sh            # MT / CBMT
bash run_kfold_ccrc.sh          # CCRC
bash run_kfold_emsc.sh          # EMSC
bash run_emsc_bcd.sh            # EMSC，B/C/D × 5 折
```

单折手动运行示例：

```bash
export PYTHONPATH=.
python method/mms/tent.py --target D --gpu 0 \
    --model-file logs_train/mms/A/source_model_mms.tar \
    --fold-json ./kfold_splits/mms/kfold_D.json --fold-id 0 \
    --note Tent --epoch 20 --interval-valid 1
```

K 折汇总（读取各 fold 最后一个 Test 指标，写入 `logs_target/.../5折交叉验证.txt`）：

```bash
python collect_kfold.py --target D --note Tent
```

### 1.3 Abdomen / MM-WHS 运行

两个跨模态数据集均使用 `--source` / `--target` 指定方向，不做 K 折：

```bash
# Abdomen: CT -> MR 与 MR -> CT
bash run_all_abdomen.sh

# MM-WHS: CT -> MR 与 MR -> CT
bash run_all_mmwhs.sh

# DDFP
bash run_ddfp_abdomen.sh        # Abdomen
bash run_ddfp.sh                # MM-WHS

# MeanPL-SAM
bash run_meanpl_sam.bash
bash run_meanpl_sam_fromstu.bash
bash run_meanpl_sam_fromstu_both.bash
```

单方向手动运行示例：

```bash
python method/abdomen/ddfp.py --source ct --target mr --gpu 0 --note DDFP_ct2mr \
    --epoch 5 --interval-valid 1 \
    --pre-epochs 10 --bn-momentum 0.1 --alpha 0.8 \
    --auto-loss-weights 1 --loss-ratio-bns 1 --loss-ratio-pseu 0.01 --loss-ratio-ent 0.1 \
    --pmt-type Data --pmt-size 256 --ddfp-train-type LSET1
```

环境：Python 3.10 + PyTorch（本机 conda 环境 `Torch2.0` / `Torch2.2`），依赖 SimpleITK、surface_distance、opencv、scipy、numpy、pandas、matplotlib、yaml、einops、albumentations；IPLC / MeanPL-SAM 额外需要 SAM-Med2D。

---

## 2. 已复现方法

### 2.1 IPLC — `method/{mms,abdomen,mmwhs}/iplc.py`

- **论文**：IPLC: Iterative Pseudo Label Correction Guided by SAM for Source-Free Domain Adaptation in Medical Image Segmentation，MICCAI 2024（扩展版 IPLC+，IEEE JBHI 2025）
- **官方仓库**：https://github.com/HiLab-git/IPLC
- **依赖资源**：SAM-Med2D 定制版 segment_anything（`external/segment_anything`、`predictor_sammed`）、SAM-Med2D 权重（默认指向 `/data0/grchen/IPLC/pretrain_model/sam-med2d_b.pth`，本地另有 `pre_trained_LLM/sam-med2d_b.pth`）
- **本地 pipeline**（每 epoch、每 batch）：
  1. DeepLab 前向得 softmax 概率 → 对各类取最大连通域 → 在前景内随机采样 3 个点作为 prompt（`--sample-times 10` 次重复采样，背景类不采样）；
  2. SAM-Med2D 以 prompt + 64×64 上采样概率图作为 `mask_input` 预测，聚合多次采样结果得到类别概率图；
  3. 由概率图熵生成权重图 `(2 − H) / 2`，argmax + 最大连通域得到修正伪标签；
  4. 损失 = 熵加权 Dice 损失（伪标签）+ `--curve-loss-weight 0.01` × 平均负曲率损失（mean negative curvature，促进边界平滑）；
  5. Adam 分组优化：encoder + ASPP 与 decoder（复现配置 `--lr 1e-5`，官方 1e-4；每 4 epoch ×0.9）；下一 epoch 用更新后的模型重新生成伪标签（对应 ICL 迭代修正的简化实现；复现配置 `--epoch 5`，官方 20）。
- **复现配置**：`run_kfold_iplc.sh` 使用 `--lr 1e-5 --epoch 5 --interval-valid 1`。官方 1e-4 / 20 epoch 在 DeepLabv3+/3D volume 设置下从第 1 个 epoch 后持续下降，D 域 5 折 Avg 81.21，低于 Source Only 83.26；降到 1e-5、5 epoch 后 D 域 5 折 Avg 85.08±1.42（Source Only 83.26±1.81），5 折均优于源模型。官方超参日志保留在 `logs_target/mms/D/IPLC_official_hparams/`。
- **说明**：官方实现为 UNet + 迭代内循环；本实现为统一 DeepLabv3+/M&MS 协议做了适配，熵加权与曲率监督与论文一致。

### 2.2 Tent — `method/{mms,abdomen,mmwhs}/tent.py`

- **论文**：Tent: Fully Test-Time Adaptation by Entropy Minimization，ICLR 2021，arXiv:2006.10726
- **官方仓库**：https://github.com/DequanWang/tent
- **本地 pipeline**：
  1. `configure_model`：模型转 train 模式、冻结全部参数，仅打开 norm 层（BN/SyncBN）的 affine weight/bias 梯度；
  2. 每 batch 前向 → softmax 熵损失（全像素平均）→ 反向 → 只更新 norm 仿射参数（`--steps 1`，默认 SGD lr 1e-3 / momentum 0.9，非 episodic）；
  3. 目标域 train 划分 shuffle 采样训练若干 epoch，每隔 `--interval-valid` 评测。
- **本地差异**：官方原版在 eval 时用 batch 统计并禁用 running stats；此处因 SyncBN 实现与 ASPP 全局池化的限制，保留 running stats（且持续更新），见 `configure_model` 注释。

### 2.3 ProtoContrast — `method/mms/procontrast.py`

- **论文**：Source-Free Domain Adaptation for Medical Image Segmentation via Prototype-Anchored Feature Alignment and Contrastive Learning，MICCAI 2023，arXiv:2307.09769
- **官方仓库**：https://github.com/CSCYQJ/MICCAI23-ProtoContra-SFDA
- **本地 pipeline**（单脚本内两阶段，`--pfa-epoch 5` + `--cl-epoch 5`）：
  1. 冻结分类器 `decoder.last_conv_2`，其权重 `view(4, -1)` 作为**源原型**；
  2. **PFA 阶段**：PCT（NeurIPS 2021）双向原型运输损失（`--nav-t 0.1`、`--proto-beta 0.001`、`--s-par 0.5`），目标特征与源原型双向对齐，Adam lr 1e-4；
  3. **CL 阶段**：以 PFA 结束的模型复制一份作为 frozen teacher（eval、不更新）；teacher 伪标签 + 熵分位掩码把像素分为低熵（anchor 正原型）与高熵（memory bank 负样本队列，`--queue-size 30000` / `--bg-queue-size 50000`），做原型对比损失（`--num-queries 64`、`--num-negatives 256`，可选 `--momentum-prototype`、`--use-source-prototypes`）；
  4. 可选熵过滤伪标签 CE（`--use-pseudo`，按 epoch 逐步放宽 `--drop-percent`）；Adam lr 1e-4。
- **本地映射**：对应官方仓库的 `train_target_adapt_PFA.yaml` / `train_target_adapt_CL.yaml` 两个 stage，网络与评测协议统一为 DeepLabv3+/M&MS。
- **本地差异（best-validation）**：按官方 PFA/CL 的 best-checkpoint 协议，每 epoch 用 val Dice 选择最优模型；PFA 最优模型用于初始化 CL 的 teacher/student；CL 连续 2 epoch 无提升则 early stop；最终报告 best checkpoint 的 test 指标。其他方法目前仍报告最后一个 epoch，跨方法对比时需注意这一差异。

### 2.4 MT / CBMT — `method/{mms,abdomen,mmwhs}/mt.py`

- **论文**：Source-Free Domain Adaptive Fundus Image Segmentation with Class-Balanced Mean Teacher（CBMT），MICCAI 2023，arXiv:2307.09973
- **官方仓库**：https://github.com/lloongx/SFDA-CBMT
- **本地 pipeline**：
  1. teacher / student 均由源模型初始化（teacher 冻结梯度）；
  2. 同一 volume 的**弱增强**视图（仅 resize 等）输入 teacher，**强增强**视图（亮度扰动 + 高斯噪声，`strong_aug_woErase`）输入 student（`dataloaders/mms_dataloader.py` 的 `niiDataset_2transform_split` 返回双视图；Abdomen/MM-WHS 使用对应 dataloader）；
  3. teacher 对弱视图预测取 argmax 作伪标签，监督 student 强视图（交叉熵）；
  4. 每个 batch 后按 EMA 更新 teacher：`θ_t = 0.98·θ_t + 0.02·θ_s`（`--model-ema-rate 0.98`）；
  5. Adam lr 默认 5e-4（跨模态脚本常按方向调到 5e-6 / 5e-4），训练 20 epoch，val/test 同时输出 Teacher 与 Student 指标。
- **本地差异**：当前只启用基础伪标签损失（对应 CBMT 消融中的 P-L + EMA + Aug.）；`--pseudo-label-threshold 0.75` 与 `--mean-loss-calc-bound-ratio 0.2` 沿用 CBMT 默认值，但阈值/掩码分支目前在代码中被注释，类别平衡 loss 校准尚未接入。

### 2.5 CCRC — `method/{mms,abdomen,mmwhs}/ccrc.py`

- **论文**：Source-Free Domain Adaptation for Cross-Modality Cardiac Image Segmentation with Contrastive Class Relationship Consistency，MICCAI 2025
- **官方仓库**：https://github.com/aoge1993/SFDA-CCRC
- **本地 pipeline**：
  1. teacher / student 均由源模型初始化，teacher 冻结梯度；
  2. 同一 volume 的弱增强视图输入 teacher，强增强视图输入 student；
  3. teacher softmax 经阈值（默认 `--pseudo-label-threshold 0.75`）二值化后作为伪标签，监督 student 的交叉熵；
  4. **类别关系一致性**：把 student / teacher 的类别概率图作为类别关系矩阵，构造 intra-view / inter-view 正负对，做对比损失（温度 0.07）；同时约束 student 与 teacher 的类别关系一致性；
  5. 总损失 = 对比损失 + 伪标签 CE + 一致性损失；Adam lr 5e-4，`--lr-decrease-rate 0.95`，训练 20 epoch，EMA 0.98。
- **本地实现**：对应论文中的 teacher-student + class relationship matrix + contrastive consistency；M&MS 4 类、Abdomen 5 类、MM-WHS 5 类共用同一套逻辑，类别数和 collect 函数由各子目录脚本指定。
- **运行**：`bash run_kfold_ccrc.sh`（M&MS）；Abdomen / MM-WHS 见 `run_all_abdomen.sh`、`run_all_mmwhs.sh` 中被注释的 CCRC 命令。
- **状态**：M&MS B/C/D 与 Abdomen/MM-WHS 双向均有日志。

### 2.6 EMSC（`mmsc`）— `method/mms/emsc.py`

- **论文**：Entropy-aware Mutual Student Co-training for Source-free Domain Adaptation in Medical Image Segmentation，ICMR 2026，DOI:10.1145/3805622.3810677
- **官方代码**：本仓库未引用官方实现；当前脚本按论文描述复现。若作者后续公开代码，可在此补充链接。
- **本地 pipeline**：
  1. **一个 teacher + 两个 student**（`model_t` / `model_s_1` / `model_s_2`），三者均由源模型初始化；teacher 冻结梯度，只通过 EMA 更新；
  2. 每 `--difficulty-interval` 个 epoch 用 teacher 预测熵给切片打分，按难度排序后分成 easy / hard 两个集合；easy 比例从 0.4 线性增加到 0.6；
  3. teacher 对完整 batch 的输出取 argmax 作为伪标签，按切片名对齐到 easy / hard 子 batch；
  4. **Student-1（hard 集）**：伪标签 CE；当 hard loss 的 z-score 低于阈值且训练过半时，注入高斯噪声增强；
  5. **Student-2（easy 集）**：伪标签 CE；当 easy loss 的 z-score 低于阈值且 loss 下降时，注入 CLIP 文本引导噪声（`external.clip` 可用时），否则退化为高斯噪声；
  6. **互一致性**：两个 student 的概率图做 `stu_constrain`；teacher 与 student-2 之间加自适应 margin loss（`--margin`、`--margin-max`、`--pseudo-label-threshold`）；
  7. 总损失 = `--seg-1` × hard CE + `--seg-2` × easy CE + 一致性损失 + margin 损失；Adam lr 5e-4，20 epoch，teacher EMA `--model-ema-rate 0.98`、`--beta 0.6`。
- **复现配置**：`run_kfold_emsc.sh` / `run_emsc_bcd.sh` 使用 `--lr 5e-4 --batch-size 4 --epoch 20 --interval-valid 5 --pseudo-label-threshold 0.75 --intensity 0.1 --seg-1 0.3 --seg-2 0.1 --margin 0.1`。
- **状态**：M&MS B/C/D 5 折均有日志；`logs_target/mms/{B,C,D}/EMSC_noSkip_v5/5折交叉验证.txt` 记录 B 86.66±0.60、C 84.69±1.28、D 84.85±1.27（Avg Dice）。

### 2.7 DDFP — `method/{abdomen,mmwhs}/ddfp.py`

- **论文**：DDFP: Data-dependent Frequency Prompt for Source Free Domain Adaptation of Medical Image Segmentation，Knowledge-Based Systems 2025，arXiv:2505.09927
- **官方仓库**：https://github.com/YYinn/SFDA-DDFP
- **本地 pipeline**：
  1. **BN pre-adaptation**：只做前向，用目标域图像按动量 `rho`（`--bn-momentum 0.1`）更新源模型 BN 的 running mean/var，共 `--pre-epochs 10` 个 epoch；
  2. 预适应后的模型作为目标模型初始化，同时用于生成初始伪标签；
  3. **Data-dependent frequency prompt**：对输入逐通道做 FFT，在幅度谱上学习 prompt；`FP_data` 由幅度/相位经 1×1 卷积生成，`FP_domain` 为可学习全局 prompt，按 `prompt = (1-α)·FP_data + α·FP_domain` 融合（`--pmt-type Data --pmt-size 256 --alpha 0.8`），再与原始相位做 IFFT 得到 source-like 图像；
  4. **Style-related layer fine-tuning（LSET1）**：只训练 backbone 与 prompt 中的 `freconv`，其余参数冻结；
  5. 损失 = `w1` × BN 统计量 L2 损失 + `w2` × 置信度加权伪标签损失（按类别熵分位 `--wcls 40` + 全局上限 `--wglo 0.4` 去噪）+ `w3` × 熵最小化；`--auto-loss-weights 1` 时按论文在第 0 次迭代把三项比例缩放到 `1 : 0.01 : 0.1`；
  6. Adam（`--lr` 默认 5e-4，MM-WHS 脚本用 1e-3），weight decay 5e-4，5 epoch，每 2 epoch ×0.8；
  7. 按 val Dice 保存 best checkpoint，并报告该 checkpoint 的 val 指标。
- **跨数据集映射**：`method/abdomen/ddfp.py` 对应腹部 CT↔MR（5 类），`method/mmwhs/ddfp.py` 对应 MM-WHS CT↔MR（5 类）；M&MS 暂无 DDFP 版本。
- **运行**：`bash run_ddfp_abdomen.sh`、`bash run_ddfp.sh`。
- **注意**：当前脚本只在 `val_loader` 上选 best 并报告 val 指标，没有单独计算 test；与报告 test 的方法直接比较时需要先统一评测集。

---

## 3. 内部扩展与消融脚本

### 3.1 MeanPL（双学生 Mean Teacher）

`method/mms/meanpl.py` 是一个内部扩展的教师–双学生框架，不是已发表方法，主要用于消融：

- teacher / student-1 / student-2 均由源模型初始化；
- teacher 处理弱视图，两个 student 分别学习弱视图/强视图；
- 伪标签来源可选 teacher 或 teacher + 两学生的概率均值（`--pl-source {teacher,mean}`）；
- student-2 对弱/强视图做 KL 一致性（`--cons-lambda`）；
- teacher 按 `θ_t = 0.98·θ_t + 0.02·(β·θ_s1 + (1−β)·θ_s2)` 更新（`update_ema`，`β=0.5`）；
- Adam lr 5e-4，20 epoch。

变体：

| 脚本 | 说明 |
| --- | --- |
| `method/mms/meanpl.py` | 双学生 + KL 一致性，基础版本 |
| `method/mms/meanpl_woKL.py` | 去掉 KL 一致性 |
| `method/mms/meanpl_sam.py` | 加入 SAM-Med2D 非对称监督（S1 额外用熵加权 Dice 学习 SAM 伪标签） |
| `method/mms/meanpl_sam_fromStu.py` | SAM prompt 从学生预测采样 |
| `method/mms/meanpl_sam_both.py` | 两个学生都使用 SAM 伪标签 |
| `method/mms/meanpl_sam_both_fromStu.py` | 两个学生 + 学生预测采样 prompt |
| `method/abdomen/meanpl_sam.py` | 腹部 CT↔MR 版本 |
| `method/mmwhs/meanpl_sam.py` | MM-WHS CT↔MR 版本 |

MeanPL-SAM 的关键参数：`--use-sam 1`、`--sam-loss-weight 0.05`、`--sample-times 3`、`--sam-warmup-epochs 0`、`--ema-beta-mode loss`、`--ema-beta-min 0.3`、`--ema-beta-max 0.7`、`--ema-beta-momentum 0.5`。SAM-Med2D 的代码与权重路径见脚本内 `--sam-code-root` / `--sam-model-file`。

### 3.2 仅评测脚本

- `method/abdomen/supervised_check.py`
- `method/mmwhs/supervised_check.py`

用于在目标域上直接评测源模型/监督模型，输出到 `logs_target/{dataset}/supervised_check/`，不参与适应方法对比。

---

## 4. 目录说明

| 路径 | 用途 |
| --- | --- |
| `method/mms/*.py` | M&MS 方法脚本（4 类，患者级 5 折） |
| `method/abdomen/*.py` | 腹部 CT↔MR 方法脚本（5 类） |
| `method/mmwhs/*.py` | MM-WHS CT↔MR 方法脚本（5 类） |
| `method/references.bib` | 本页所有方法/数据集的 BibTeX |
| `dataloaders/` | M&MS / Abdomen / MM-WHS 等数据集加载与增强，细节见 `dataloaders/README.md` |
| `networks/` | DeepLabv3+（backbone：mobilenet/resnet/xception/drn）、SyncBN 等网络定义 |
| `utils/metrics.py` | volume 级 Dice / ASSD / HD95 评测与 `format_result` 日志格式化 |
| `kfold_splits/mms/` | M&MS 目标域 B/C/D 的患者级 5 折划分 JSON |
| `logs_train/` | 源模型权重（M&MS A、Abdomen CT/MR、MM-WHS CT/MR） |
| `logs_target/` | 各方法适应日志与结果（`result.txt` / `loss.txt`），K 折汇总文件也写在这里 |
| `external/` | 外部依赖（SAM-Med2D 版 segment_anything、MedSAM2、SAM3、CLIP），已被 `.gitignore` 忽略 |
| `pre_trained_LLM/` | 大模型预训练权重（SAM-Med2D `sam-med2d_b.pth`） |
| `collect_kfold.py` | 汇总指定方法 5 折的 Test Dice（表头优先取 `Student Test`） |
| `run_kfold_*.sh` / `run_ddfp*.sh` / `run_all_*.sh` | 各方法的批量运行入口 |

---

## 5. 历史/未纳入当前版本的方法

以下方法的脚本已从当前工作区移除，仅保留文献与实现思路，方便后续恢复。

### 5.1 UPL — 旧脚本 `method/mms/upl.py`

- **论文**：UPL-SFDA: Uncertainty-aware Pseudo Label Guided Source-Free Domain Adaptation for Medical Image Segmentation，IEEE TMI 2023，arXiv:2309.10244
- **官方仓库**：https://github.com/HiLab-git/UPL-SFDA
- **旧 pipeline**：
  1. TDG（Target Domain Growing）：复制源模型 decoder 4 份（`UPLDeepLabV3Plus`）；
  2. 对同一输入做 0°/90°/180°/270° 旋转分别过 4 个 decoder，输出反旋转平均得集成预测；
  3. 平均预测阈值化（`pl_threshold=0.95`）+ 逐类最大连通域 → 伪标签；
  4. 损失 = 4 个预测头对伪标签的 Dice 损失均值 + 平均预测的熵最小化（隐式多头一致性约束）；
  5. Adam 分组优化 backbone + ASPP 与 4 个 decoder（默认 `--lr 1e-5`，每 4 epoch ×0.9，`--epoch 20`）。
- **状态**：旧代码已移除；恢复后把运行脚本中的方法换成 `method/mms/upl.py` 即可。

### 5.2 DPL — 旧脚本 `method/mms/dpl.py`

- **论文**：Source-Free Domain Adaptive Fundus Image Segmentation with Denoised Pseudo-Labeling，MICCAI 2021，arXiv:2109.09735
- **官方仓库**：https://github.com/cchen-cc/SFDA-DPL
- **计划 pipeline**：模型自身预测生成伪标签 → 像素级去噪（MC Dropout K 次前向的标准差不确定性过滤）+ 类别级去噪（特征到类原型的相对距离过滤）→ 仅用去噪后的可靠伪标签自训练。
- **备注**：眼底数据集的 `disc_cup_split` 划分与掩码解析已按 DPL 官方代码整理，见 `dataloaders/README.md`。

### 5.3 PTBN — 旧脚本 `method/mms/ptbn.py`

- **论文**：Evaluating Prediction-Time Batch Normalization for Robustness under Covariate Shift（Nado et al.），arXiv:2006.10963，ICML 2020 UDL Workshop
- **计划 pipeline**：不更新任何参数，测试时用目标域 batch 重新统计 BN 层的 mean/var（即 eval 时启用 batch 统计），作为最简测试时适应 baseline（UPL-SFDA 论文中的对比方法之一）。

---

引用方法时请使用：

```bibtex
\bibliography{method/references}
```
