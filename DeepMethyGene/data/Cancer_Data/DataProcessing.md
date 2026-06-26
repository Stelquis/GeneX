# 数据预处理详解

## 概述

从 TCGA Xena 下载指定癌种的甲基化 (450K) 和基因表达 (HiSeqV2) 数据，经过 Beta→M 值转换、REMP 缺失值填补、探针注释、同义词搜索、探针-启动子映射等步骤，最终生成模型输入 CSV。支持 BRCA / COAD / GBM / LUAD 四种癌种。

## 最终产物 (每癌种)

| 文件 | 说明 |
|---|---|
| `<癌种>_data_meth.csv` | 甲基化 M 值矩阵 (~394K 探针 × N 样本) |
| `<癌种>_data_meth_range.csv` | 甲基化探针基因组坐标 (hg19) |
| `need_gene_exp_<癌种>.csv` | 基因表达矩阵 |
| `<癌种>.data.Rdata` | R 数据对象 (geneEXPLORE.r 使用) |
| `probe.per.promoter_<癌种>.Rdata` | 探针-启动子映射 (geneEXPLORE.r 使用) |

## 一键预处理 (推荐)

```bash
# 单癌种
bash scripts/download_and_preprocess.sh BRCA
bash scripts/download_and_preprocess.sh COAD

# 连续跑多个
for study in BRCA COAD GBM LUAD; do
    bash scripts/download_and_preprocess.sh $study
done
```

该脚本自动完成下载 → Step 1 → Step 2a → Step 2b → Step 3 → 清理中间文件。

## 分步详解 (调试/手动)

以下以 BRCA 为例，其他癌种替换 `<癌种>` 即可。

### 0. 环境准备

```bash
cd /workspace/DeepMethyGene/data/Cancer_Data/<癌种>

# 确保 hg19_promoter.txt 可访问 (共享符号链接在上级目录)
# ln -sf ../hg19_promoter.txt .    # 脚本自动处理

# 下载 NCBI 基因信息 (所有癌种共享，只需一次)
curl -o ../Homo_sapiens.gene_info.gz \
  "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
gunzip ../Homo_sapiens.gene_info.gz
```

### 1. 下载原始数据

TCGA 数据从 UCSC Xena 下载：

```bash
# 甲基化 450K (~1-2 GB 解压后)
curl -L -o HumanMethylation450_BRCA.gz \
  "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HumanMethylation450.gz"
gunzip HumanMethylation450_BRCA.gz

# 基因表达 HiSeqV2 (~50 MB 解压后)
curl -L -o HiSeqV2_BRCA.gz \
  "https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HiSeqV2.gz"
gunzip HiSeqV2_BRCA.gz
```

### 2. 分步执行

```bash
# Step 1: Beta → M 值转换 → step1_meth_m.Rdata
Rscript ../step1_beta_to_m.R BRCA

# Step 2a: REMP 缺失值填补 → step2a_imputed.Rdata
Rscript ../step2a_impute.R

# Step 2b: 合并填补结果 + 移除含缺失探针 → step2_imputed.Rdata
Rscript ../step2b_merge.R

# Step 3: 表达对齐 + 探针注释 + 同义词搜索 + 导出 CSV
Rscript ../step3_finalize.R BRCA
```

### 3. 清理中间文件

```bash
rm HumanMethylation450_BRCA HiSeqV2_BRCA \
   step1_meth_m.Rdata step2_imputed.Rdata step2a_imputed.Rdata
```

## 脚本说明

| 脚本 | 作用 |
|---|---|
| `step1_beta_to_m.R` | 加载甲基化原始数据，Beta → M 值转换，接受癌种参数 |
| `step2a_impute.R` | 提取待填补子集，运行 REMP grooMethy |
| `step2b_merge.R` | 合并填补结果，移除仍有缺失的探针 |
| `step3_finalize.R` | 表达对齐 + 探针注释 + 同义词搜索 + 导出 CSV，接受癌种参数 |
| `preprocess_methylation.R` | data.processing() 核心函数 (reference) |
| `synonym_search.R` | 基因同义词搜索函数 (reference) |

## 依赖

- R 4.6+ / Bioconductor 3.23
- R 包: data.table, glmnet, R.utils, GenomicRanges, REMP, minfi, IlluminaHumanMethylation450kanno.ilmn12.hg19
- Python 3.12+ (仅模型训练需要)
