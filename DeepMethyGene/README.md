# DeepMethyGene 使用说明

## 概述

DeepMethyGene 使用可变卷积核的 CNN + ResNet 块，从 DNA 甲基化数据预测基因表达水平。参考 geneEXPLORE，在 TCGA 乳腺癌 (BRCA) 数据上对 13,982 个基因实现了五折交叉验证 R² = 0.640。

论文: Yan et al., *DeepMethyGene: A Deep Learning Model Utilizing DNA Methylation to Predict Gene Expression* (2025)

![](DeepMethyGene.png)

## 目录结构

```
DeepMethyGene/
├── Model/                               # 模型代码 (支持多癌种参数)
│   ├── DeepMethyGene.py                 # 主模型 (Adaptive ResNet CNN)
│   ├── NoConvLayer.py                   # 消融模型 (纯 FC)
│   ├── Random Forest.py                 # 随机森林
│   ├── SVM.py                           # 支持向量机
│   ├── Deep Forest.py                   # gcForest 深度森林
│   ├── normal_train.py                  # 正常样本训练
│   ├── cascade_forest.py                # gcForest 底层实现
│   ├── geneEXPLORE.r                    # geneEXPLORE 基线 (Elastic Net)
│   ├── run_missing_genes.py             # 缺失基因增量补跑工具
│   └── analysis_figures.py              # Fig 3/4 分析脚本
├── data/
│   ├── gene_list.csv                    # 13,982 个基因列表
│   ├── hg19_promoter.txt                # 启动子坐标 (hg19, 共享)
│   └── Cancer_Data/                     # 按癌种分目录
│       ├── hg19_promoter.txt -> ../     # 符号链接 (共享)
│       ├── step1-3_*.R                  # 预处理 R 脚本 (共享)
│       ├── BRCA/                        # BRCA 数据与产物
│       ├── COAD/                        # COAD (待下载)
│       ├── GBM/                         # GBM  (待下载)
│       └── LUAD/                        # LUAD (待下载)
├── result_r/                            # 各模型输出结果
│   ├── DeepMethyGene_BRCA.txt
│   ├── SVM_BRCA.txt
│   ├── RandomForest_BRCA.txt
│   └── DeepForest_BRCA.txt
└── file/                                # 论文材料与依赖清单
    ├── paper.md                         # 论文原文
    ├── requirements.txt                 # Python 依赖
    └── install_r_packages.R             # R 依赖安装
```

## 数据文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `<癌种>_data_meth.csv` | 4-6 GB | 甲基化 M 值矩阵 (394K 探针 × N 样本) |
| `<癌种>_data_meth_range.csv` | 20-30 MB | 甲基化探针 hg19 基因组坐标 |
| `need_gene_exp_<癌种>.csv` | 50-100 MB | 基因表达矩阵 |
| `hg19_promoter.txt` | 896 KB | 基因启动子区域坐标 (共享) |
| `gene_list.csv` | 228 KB | 待预测的 13,982 个基因 (共享) |

## 环境要求

- **Python** 3.12+ (`/opt/venv/bin/python3`)
- **R** 4.6+ / Bioconductor 3.23
- **系统内存** ≥ 16 GB (预处理峰值 ~7 GB)
- **GPU** (推荐): 12+ GB VRAM, PyTorch CUDA

### Python 依赖

```
torch>=2.0, pandas>=1.5, numpy>=1.23, scipy>=1.9, scikit-learn>=1.2, tqdm>=4.65
```

### R 依赖

```r
data.table, glmnet, R.utils, BiocManager,
GenomicRanges, REMP, minfi, IlluminaHumanMethylation450kanno.ilmn12.hg19
```

## 使用方法

### 1. 数据预处理

```bash
# 一键下载+预处理 (支持多癌种)
bash scripts/download_and_preprocess.sh BRCA
bash scripts/download_and_preprocess.sh COAD
bash scripts/download_and_preprocess.sh GBM
bash scripts/download_and_preprocess.sh LUAD
```

产物写入 `data/Cancer_Data/<癌种>/`。

### 2. 运行模型

所有 Python 模型从 `Model/` 目录执行，支持癌种参数 (默认 BRCA):

```bash
cd /workspace/DeepMethyGene/Model

# DeepMethyGene (主模型)
/opt/venv/bin/python3 DeepMethyGene.py BRCA
/opt/venv/bin/python3 DeepMethyGene.py COAD

# 随机森林
/opt/venv/bin/python3 "Random Forest.py" BRCA

# SVM
/opt/venv/bin/python3 SVM.py BRCA

# Deep Forest (gcForest)
/opt/venv/bin/python3 "Deep Forest.py" BRCA

# NoConvLayer 消融
/opt/venv/bin/python3 NoConvLayer.py BRCA

# 正常样本训练
/opt/venv/bin/python3 normal_train.py BRCA
```

### 3. geneEXPLORE 基线 (R)

```bash
cd /workspace/DeepMethyGene/data/Cancer_Data/BRCA
Rscript ../../Model/geneEXPLORE.r BRCA
```

### 4. 增量补跑缺失基因

```bash
cd /workspace/DeepMethyGene/Model
/opt/venv/bin/python3 run_missing_genes.py deep_forest BRCA
/opt/venv/bin/python3 run_missing_genes.py random_forest BRCA
```

### 5. 分析脚本

```bash
cd /workspace/DeepMethyGene/Model
/opt/venv/bin/python3 analysis_figures.py BRCA    # Fig 3 + Fig 4
```

## 复现记录

论文复现的详细进度见 [Result.md](Result.md)。
