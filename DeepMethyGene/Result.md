# DeepMethyGene

> **论文**: Yan et al., *DeepMethyGene: A Deep Learning Model Utilizing DNA Methylation to Predict Gene Expression* (2025)
>
> **论文原文**: [paper.md](DeepMethyGene/file/paper.md)、[DeepMethyGene.pdf](DeepMethyGene/file/DeepMethyGene.pdf)
>
> **复现环境**:
> - CPU: AMD EPYC 9K84 (16 在线核, 64 GB RAM) — 单次最大 20h
> - GPU: NVIDIA L40 (46 GB VRAM, CUDA 13.0) — **单次最大 4h**
> - Python 3.12 / R 4.6.0

---

## 一、实验清单

共 11 个实验，完整覆盖论文 Table 1、Fig 2A/2B、Fig 3、Fig 4。

| #  | 实验                 | 论文目标  | 图表    | 语言   | 加速方式            | 依赖        | 状态 | 认领人 |
| :- | :------------------- | :------- | :------ | :----- | :------------ | :--------- | :--- | :----- |
| 1  | DeepMethyGene (BRCA) | R²=0.640 | Table 1 | Python | **GPU** (L40) | BRCA 预处理 | ✅   | L      |
| 2  | SVM (BRCA)           | R²=0.327 | Table 1 | Python | CPU 16 核并行  | BRCA 预处理 | ✅   | L      |
| 3  | Random Forest (BRCA) | R²=0.374 | Table 1 | Python | CPU 16 核并行  | BRCA 预处理 | ✅   | D      |
| 4  | geneEXPLORE (BRCA)   | R²=0.449 | Table 1 | R      | CPU 单线程     | BRCA 预处理 | ✅   | N      |
| 5  | NoConvLayer (BRCA)   | R²=0.358 | Table 1 | Python | **GPU** (L40) | BRCA 预处理 | ✅   | D      |
| 6  | DeepMethyGene (COAD) | R²=0.668 | Fig 2B  | Python | **GPU** (L40) | COAD 预处理 | ✅   | L      |
| 7  | DeepMethyGene (GBM)  | R²=0.696 | Fig 2B  | Python | **GPU** (L40) | GBM 预处理  | ✅   | D      |
| 8  | DeepMethyGene (LUAD) | R²=0.640 | Fig 2B  | Python | **GPU** (L40) | LUAD 预处理 | ✅    |D        |
| 9  | normal_train (BRCA)  | R²=0.628 | Fig 2A  | Python | **GPU** (L40) | BRCA 预处理 | ✅   | N      |
| 10 | CpG 数量分析          | —        | Fig 3   | Python | CPU           | #1 + #4     | ✅   | N      |
| 11 | TSS 距离分析          | —        | Fig 4   | Python | CPU           | #1 + #4     | ✅   | N     |

> **加速方式说明**:
>
> - **#1, #5, #6-9** 使用 PyTorch + GPU (NVIDIA L40)。
> - **#2 SVM**: 不推荐 GPU (thundersvm/cuML 对小矩阵 fit 收益极低)。改用 **joblib 并行化基因循环** (16 核)。
> - **#3 RF**: 同样不推荐 GPU。改造方案: **joblib 并行基因循环** + `n_jobs=16`。
> - **#4 geneEXPLORE**: R glmnet 为 Fortran 单线程实现。
> - **#6-8 跨数据集**: 需先下载+预处理数据，再 GPU 训练。

---

## 二、依赖关系与执行顺序

<details>
<summary> 依赖关系 </summary>

```
BRCA 预处理数据 (已就绪)
  ├── #1 DeepMethyGene ────┬── #10 CpG 分析
  ├── #2 SVM               │
  ├── #3 Random Forest     │
  ├── #4 geneEXPLORE ──────┤
  ├── #5 NoConvLayer       ├── #11 TSS 距离分析
  └── #9 normal_train      │

COAD 下载+预处理 ── #6 DeepMethyGene (COAD)
GBM 下载+预处理  ── #7 DeepMethyGene (GBM)
LUAD 下载+预处理 ── #8 DeepMethyGene (LUAD)
```

</details>

---

## 三、数据集介绍

所有数据来自 TCGA (The Cancer Genome Atlas)，通过 UCSC Xena 下载。包含 DNA 甲基化 450K 芯片 + RNA 测序 (HiSeqV2) 基因表达数据。

| 癌种           | 全称                                   | 样本数                   | 用途                                              |
| :----- | :---------------- | :------------- | :------------------------------- |
| **BRCA** | Breast Invasive Carcinoma (乳腺浸润癌) | 873 (788 肿瘤 + 85 正常) | **主训练集** (Table 1 全实验 + 正常样本 #9) |
| **COAD** | Colon Adenocarcinoma (结肠腺癌)   | 338     | 跨数据集泛化验证 (Fig 2B)             |
| **GBM**  | Glioblastoma Multiforme (胶质母细胞瘤) | 150     | 跨数据集泛化验证 (Fig 2B)，样本量最小             |
| **LUAD** | Lung Adenocarcinoma (肺腺癌)      | 512         | 跨数据集泛化验证 (Fig 2B)            |

> BRCA 是唯一含正常样本的数据集。COAD/GBM/LUAD 仅用于跨数据集验证 (#6-8)，只运行 DeepMethyGene 一个模型。

---

## 四、输入数据精简

<details>
<summary> 子集筛选标准 </summary>

### 4.1 Python 脚本读取的数据文件

Python 侧的四个建模脚本（`DeepMethyGene.py`、`NoConvLayer.py`、`Random Forest.py`、`SVM.py`）读取的是同一套 BRCA 输入文件：

| 文件 | 作用 | 主要内容 |
|:---|:---|:---|
| `data/Cancer_Data/BRCA/need_gene_exp_BRCA.csv` | 监督标签 | 基因表达矩阵；行是基因，列是样本 |
| `data/Cancer_Data/BRCA/BRCA_data_meth.csv` | 特征矩阵 | CpG 甲基化矩阵；行是 CpG 位点，列是样本 |
| `data/Cancer_Data/BRCA/BRCA_data_meth_range.csv` | CpG 坐标 | 每个 CpG 的染色体位置、起止点、链方向 |
| `data/hg19_promoter.txt` | promoter 注释 | 基因的 promoter 区间与染色体位置 |
| `data/gene_list.csv` | 基因清单 | 模型需要遍历的基因列表 |

#### 文件之间的关系

对每个基因 `gene_id`，脚本会按如下流程构造训练样本：

1. 从 `gene_list.csv` 取出待分析基因。
2. 从 `hg19_promoter.txt` 找到该基因的 promoter 坐标。
3. 从 `BRCA_data_meth_range.csv` 找出 promoter 窗口内的 CpG 位点。
4. 从 `BRCA_data_meth.csv` 取这些 CpG 位点在所有样本上的甲基化值，组成输入特征 `X`。
5. 从 `need_gene_exp_BRCA.csv` 取该基因在所有样本中的表达值，组成标签 `y`。
6. 对单个基因执行完整训练流程（5 折交叉验证、保存结果、记录进度）。

### 4.2 各文件的具体含义

**`need_gene_exp_BRCA.csv`**
- 基因表达矩阵。
- 第一列是基因名（例如 `ARHGEF10L`），其余列是样本表达值。
- 用途：提供模型要预测的目标值 `y`。

**`BRCA_data_meth.csv`**
- 甲基化特征矩阵。
- 第一列是 CpG ID（例如 `cg01707559`），其余列是样本对应的甲基化值。
- 用途：提供模型输入特征 `X`。

**`BRCA_data_meth_range.csv`**
- CpG 基因组坐标表。
- 记录每个 CpG 位点在染色体上的位置，便于按基因邻域筛选 CpG。

**`hg19_promoter.txt`**
- 基因 promoter 区间注释表。
- 记录基因名、染色体、起止位置、链方向。
- 用途：将 gene_id 映射到 promoter 区域，再向外扩展窗口搜索 CpG。

**`gene_list.csv`**
- 待运行基因列表。
- 列 `x` 存储基因名。
- 用途：决定模型是否跑全量，还是只跑筛选后的子集。

### 4.3 子集挑选的设计目标

如果不跑全量，而只训练一部分基因，子集不应只挑“容易”的基因，而应尽量代表全体分布。推荐目标是：

- **覆盖性**：覆盖 CpG 稀疏/中等/密集的基因。
- **平衡性**：覆盖表达波动低/中/高的基因。
- **可解释性**：每个入选基因都有明确筛选理由。
- **可复现性**：固定随机种子，输出筛选清单。


</details>

---

## 五、输出文件规范

<details>

<summary> 输出文件层级结构 </summary>

### 5.1 目录结构

**设计原则**:

- 按**阶段**分一级目录 (`phase1_table1`, `phase2_analysis`, `phase3_cross_dataset`, `phase3_normal`)
- Phase 1: 五个模型各有独立文件夹 (`DeepMethyGene/`, `SVM/`, `RandomForest/`, `geneEXPLORE/`, `NoConvLayer/`)
- Phase 3 跨数据集: 三个癌种各有独立文件夹 (`COAD/`, `GBM/`, `LUAD/`)
- Phase 3 正常样本: `BRCA_normal/` (BRCA)、`GBM_normal/` (GBM)
- 每个实验文件夹内统一产出 `predictions.tsv` + `summary.json` + `progress.json`

### 5.2 文件格式

**predictions.tsv** (每个实验一份):

```
gene_id	fold1_r2	fold2_r2	fold3_r2	fold4_r2	fold5_r2	mean_r2
ENSG00000141510	0.7234	0.6891	0.7512	0.6978	0.7345	0.7192
ENSG00000232810	0.4521	0.5103	0.4876	0.5234	0.4988	0.4944
...
```

- 制表符分隔，有表头
- 基因按 gene_id 字母序排列 (便于 diff 比较)
- mean_r2 由脚本计算 (不仅是五折平均，保留精度)

**summary.json** (每个实验一份):

```json
{
  "experiment": "DeepMethyGene",
  "cancer": "BRCA",
  "figure": "Table 1",
  "n_genes_total": 13982,
  "n_genes_completed": 13982,
  "mean_r2": 0.6403,
  "median_r2": 0.6410,
  "std_r2": 0.1327,
  "max_r2": 0.9574,
  "min_r2": 0.1651,
  "wilcoxon_p_value_vs_DeepMethyGene": null,
  "wall_clock_hours": 5.2,
  "device": "NVIDIA L40",
  "date_completed": "2026-05-21",
  "assignee": "张三",
  "notes": ""
}
```


</details>

---



---

## 六、运行命令速查

<details>
<summary> 命令速查 </summary>

| 脚本                | 输出目录                                                                                                 |
| ------------------- | -------------------------------------------------------------------------------------------------------- |
| SVM.py              | `data/outputs/phase1_table1/SVM/`                                                                      |
| Random Forest.py    | `data/outputs/phase1_table1/RandomForest/`                                                             |
| geneEXPLORE.r       | `data/outputs/phase1_table1/geneEXPLORE/`                                                              |
| NoConvLayer.py      | `data/outputs/phase1_table1/NoConvLayer/`                                                              |
| DeepMethyGene.py    | BRCA→`data/outputs/phase1_table1/DeepMethyGene/`，其他→`data/outputs/phase3_cross_dataset/<癌种>/` |
| analysis_figures.py | `data/outputs/phase2_analysis/`                                                                        |
| normal_train.py     | `data/outputs/phase3_normal/`                                                              |

### Phase 1: Table 1 模型 (BRCA)

> **命令约定**:
> - **原始命令**: 使用 `gene_list.csv`
> - **PLUS 命令**: 在命令最后追加 `PLUS`，改用 `gene_list_PLUS.csv`

```bash
# #1 DeepMethyGene (GPU)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py BRCA
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py BRCA PLUS

# #2 SVM (CPU 16核并行)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 SVM.py BRCA 16
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 SVM.py BRCA 16 PLUS

# #3 Random Forest (CPU 16核并行)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 "Random Forest.py" BRCA 16
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 "Random Forest.py" BRCA 16 PLUS

# #4 geneEXPLORE (R, ~4 h)
cd /workspace/DeepMethyGene/data/Cancer_Data/BRCA && Rscript ../../../Model/geneEXPLORE.r BRCA

# #5 NoConvLayer (GPU, ~7.5 h)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 NoConvLayer.py BRCA
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 NoConvLayer.py BRCA PLUS
```

### Phase 2: 分析图表 (依赖 #1 + #4)

```bash
 # #10 Fig 3 + #11 Fig 4 
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 analysis_figures.py BRCA
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 analysis_figures.py BRCA PLUS
```

### Phase 3: 跨数据集 + 正常样本

```bash
# 数据下载+预处理
cd /workspace
bash scripts/download_and_preprocess.sh COAD       # #6 前置
bash scripts/download_and_preprocess.sh GBM        # #7 前置
bash scripts/download_and_preprocess.sh LUAD       # #8 前置

# 训练
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py COAD        # #6 (GPU)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py COAD PLUS
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py GBM         # #7 (GPU)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py GBM PLUS
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py LUAD        # #8 (GPU)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py LUAD PLUS

# #9 normal_train (BRCA, GPU, 仅正常样本)
cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 normal_train.py BRCA
```

</details>

---

## 七、实验结果汇总

> 每个实验的详细信息见 `data/outputs/<phase>/<experiment>/summary.json`。

### 一轮复现结果记录

| #  | 实验          | 基因数 | Mean R² | Median | Std    | Max    | Min     | 论文 R² | 偏差    | 认领人 |
| :- | :------------ | :----- | :------- | :----- | :----- | :----- | :------ | :------- | :------ | :----- |
| 1  | DeepMethyGene | 201    | 0.7184   | 0.7462 | 0.1180 | 0.9160 | 0.1767  | 0.640    | +0.0784 | L      |
| 2  | SVM           | 13979  | 0.3268   | 0.317  | 0.1323 | 0.7668 | -0.3568 | 0.327    | +0.0002 | L      |
| 3  | Random Forest | 13979  | 0.3285   | 0.3163 | 0.1286 | 0.8151 | -0.0131 | 0.374    | -0.0455 | D      |
| 4  | geneEXPLORE   | 13,992 | 0.4485   | 0.4516 | 0.1407 | 0.9384 | 0.0052  | 0.449    | +0.0005 | N      |
| 5  | NoConvLayer   | 141    | 0.3578   | 0.3524 | 0.1536 | 0.6831 | 0.0681  | 0.360    | -0.0022 | D      |
| 6  | COAD 跨数据集 | 140    | 0.7191   | 0.7712 | 0.1795 | 0.9244 | 0.0501  | 0.668    | +0.0511 | L      |
| 7  | GBM 跨数据集  | 141    | 0.6175   | 0.6164 | 0.1407 | 0.9082 | 0.2269  | 0.696    | -0.0785 | D      |
| 8  | LUAD 跨数据集 | 137/140 | 0.3753   | 0.3250 | 0.2077 | 0.8540 | 0.0347  | 0.640    | -0.2647 | D      |
| 9  | normal_train  | 560    | 0.3028   | 0.2354 | 0.2203 | 0.9117 | 0.0094  | 0.628    | -0.3252 | N      |
| 10 | CpG 分析      | 141    | —       | —     | —     | —     | —      | —       | —      | N      |
| 11 | TSS 分析      | 141    | —       | —     | —     | —     | —      | —       | —      | N      |