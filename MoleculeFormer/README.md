# MoleculeFormer — 分子性质预测框架

基于图神经网络与 Transformer 的分子性质预测工具，支持回归与分类任务。

### 相关论文

- **MoleculeFormer: A Graph Transformer Architecture for Molecular Property Prediction** — *Communications Biology* (2025)  
  https://www.nature.com/articles/s42003-025-09064-x

- **MoleculeFormer 论文主页** — *molastra.org*  
  https://paper.molastra.org/journal/2025/202512/MoleculeFormer/

---

## 目录

- [相关论文](#相关论文)
- [项目结构](#项目结构)
- [模型架构](#模型架构)
- [数据集](#数据集)
- [环境安装](#环境安装)
- [使用说明](#使用说明)
  - [配置参数](#配置参数)
  - [命令行参数参考](#命令行参数参考)
  - [运行训练](#运行训练)
  - [查看结果](#查看结果)
- [指纹分析工具](#指纹分析工具)
- [其他流水线](#其他流水线)
- [注意事项](#注意事项)

---

## 项目结构

```
MoleculeFormer/
│── train_main.py                    # 主训练入口
│── find_fingerprint.py              # 分类指纹组合搜索
│── find_fingerprint_regress.py      # 回归指纹组合搜索
│── environment.yml                  # Conda 环境（参考）
│── README.md
│
│── EGNN_fuc/                        # EGNN 参考实现（未使用）
│   │── egnn_pytorch.py
│
│── model/                           # 核心代码
│   │── data/                        # 数据处理层
│   │   │── data.py                  # MoleData, MoleDataSet
│   │   │── graph.py                 # 2D 原子图构建
│   │   │── edge_graph3d.py          # 3D 原子+键图（力场优化）
│   │   │── egnn_pytorch_global.py   # EGNN 网络（实际使用版本）
│   │   │── feature3d.py            # SMILES→图转换工具
│   │   │── pubchemfp.py            # PubChem 指纹（881 位）
│   │   │── scikit_fingerprint.py   # 8 种分子指纹
│   │   │── scaffold.py             # 骨架划分
│   │   │── ratiofold.py            # 比例随机划分
│   │
│   │── model/                       # 模型层
│   │   │── moleculeformer.py        # 完整模型
│   │   │── moleculeformer_mini.py   # 简化版模型
│   │   │── FPonly.py                # 纯指纹模型
│   │   │── fpgnn.py                 # GAT + 指纹混合
│   │   │── GAT.py                   # 图注意力网络
│   │   │── GCN.py                   # 图卷积网络
│   │   │── GCNTransformer.py        # GCN + Transformer
│   │
│   │── tool/                        # 工具层
│   │   │── args.py                  # 参数解析器（训练/预测/可解释性等）
│   │   │── tool.py                  # 工具函数（日志、度规、模型选择、学习率调度）
│   │
│   │── train/                       # 训练层
│       │── train.py                 # 训练循环、K 折交叉验证
│
│── Data/                            # 数据集
    │── MoleculeNet_dataset/         # 12 个标准基准
    │── ADME/                        # 药代动力学性质
    │── antibiotic_dataset/          # 抗生素活性
    │── BreastCellLines/             # 14 个乳腺癌细胞系
    │── regress/                     # 9 个回归数据集
```

---

## 模型架构

### 模型一览（6 种可选）

| 模型 | 类型 | GNN | 3D 坐标 | 指纹 | Transformer | 适用 |
|------|------|-----|---------|------|-------------|------|
| `moleculeformer` | 图谱+指纹 | GCN + EGNN | ✅ MMFF/UFF | ✅ 3种组合 | ✅ (键分支) | 完整特性 |
| `moleculeformer_mini` | 图谱+指纹 | GCN | ❌ | ✅ 3种组合 | ✅ (原子分支) | 快速实验 |
| `FPonly` | 纯指纹 | ❌ | ❌ | ✅ 3种组合 | ❌ | 基线 |
| `FPGNN` | GAT+指纹 | GAT | ❌ | ✅ MACCS+ErG+PubChem | ❌ | 经典混合 |
| `GATGNN` | GAT | GAT | ❌ | ❌ | ❌ | 纯 GNN |
| `GCNGNN` | GCN | 4 层 GCN | ❌ | ❌ | ❌ | 纯 GNN |

### 核心模型详解

#### `moleculeformer`（完整版）

```
SMILES
  │── 原子分支: 136 维特征 → GCNOne(3层) → EGNN(3层, 4 全局令牌)
  │── 键分支:   37 维特征  → GCNOne(3层) → Transformer(2层, CLS 聚合)
  │── 指纹分支: 分类: PubChem+MACCS+ECFP (3095 维)
  │             回归: PubChem+ERG+EState (1126 维)
  └── 融合: [原子_CLS ‖ 键_CLS] → FFN → ‖ 指纹 → FFN → 输出
```

- 使用 RDKit 生成 3D 构象并通过力场优化（默认 MMFF94s）
- EGNN 在 3D 坐标上等变，捕获空间结构信息

#### `moleculeformer_mini`（简化版）

```
SMILES
  │── 原子分支: 133 维特征 → GCNOne(3层) → Transformer(CLS 聚合)
  │── 指纹分支: 分类: ERG+RDKit+ECFP (4411 维)
  │             回归: ECFP+ERG+EState (2442 维)
  └── 融合: [graph_proj ‖ fp_proj] → Linear_out1 (残差) → Linear_out2 → 输出
```

- 无 3D 坐标、无键图，更轻量
- 适合快速实验和数据集探索

### 可用的分子指纹（8 种）

| 指纹 | 位数 | 特点 |
|------|------|------|
| `PubChem` | 881 | 子结构键，SMARTS 匹配 |
| `MACCS` | 166 | 药效团相关子结构 |
| `ERGFingerprint` | 315 | 拓扑图抽象，药物活性筛选 |
| `ECFP` | 2048 | 圆形指纹，捕获药效团模式 |
| `RDKit` | 2048 | 200+ 物化描述符 |
| `Avalon` | ~512 | 子结构+路径，复杂环系统 |
| `EState` | 79 | 电拓扑状态原子层级 |
| `GhoseCrippen` | ~110 | 原子 logP 贡献，亲脂性 |

---

## 数据集

### MoleculeNet 基准（`Data/MoleculeNet_dataset/`）

| 文件 | 任务类型 | 属性 | 样本数 |
|------|----------|------|--------|
| `bace.csv` | 分类 | BACE 抑制剂（阿尔茨海默） | 1514 |
| `bbbp.csv` | 分类 | 血脑屏障穿透 | ~2000 |
| `clintox.csv` | 分类 | 临床毒性 | ~1500 |
| `hiv.csv` | 分类 | HIV 复制抑制 | ~40000 |
| `sider.csv` | 分类（多标签） | 药物副作用 | ~1400 |
| `tox21.csv` | 分类（多标签） | 毒性面板 | ~8000 |
| `muv.csv` | 分类（多标签） | MUV 基准 | ~90000 |
| `esol.csv` | 回归 | 水溶性 logS | 1130 |
| `freesolv.csv` | 回归 | 水合自由能 | ~600 |
| `lipo.csv` | 回归 | 亲脂性 logD | ~4200 |

### ADME 药代动力学（`Data/ADME/`）

| 文件 | 属性 | 说明 |
|------|------|------|
| `split_results/LOG HLM_CLint*.csv` | 人肝微粒体清除率 | 药物代谢稳定性 |
| `split_results/LOG RLM_CLint*.csv` | 大鼠肝微粒体清除率 | 临床前动物研究 |
| `split_results/LOG MDR1-MDCK*.csv` | MDR1-MDCK 外排比 | 血脑屏障渗透 |
| `split_results/LOG PLASMA PROTEIN BINDING (HUMAN)*.csv` | 人血浆蛋白结合率 | 药物游离分数 |
| `split_results/LOG PLASMA PROTEIN BINDING (RAT)*.csv` | 大鼠血浆蛋白结合率 | 临床前动物研究 |
| `split_results/LOG SOLUBILITY PH 6.8*.csv` | pH 6.8 溶解度 | 类药物分子性质 |

### 乳腺癌细胞系（`Data/BreastCellLines/`）

14 个细胞系的多标签分类数据集，每个文件包含 SMILES 和 0/1 标签：

Bcap37, BT-20, BT-474, BT-549, HBL-100, HS-578T, MCF-7, MDA-MB-231, MDA-MB-361, MDA-MB-435, MDA-MB-453, MDA-MB-468, SK-BR-3, T-47D

### 抗生素数据集（`Data/antibiotic_dataset/`）

金黄色葡萄球菌抑制活性分类：

| 文件 | 说明 |
|------|------|
| `SAinhibition_dataset.csv` | 完整数据集 |
| `SAinhibition_no_beta_lactams.csv` | 去除 β-内酰胺类 |
| `SAinhibition_no_quinolones.csv` | 去除喹诺酮类 |
| `beta_lactams_analogues_activity_dataset.csv` | β-内酰胺类似物 |
| `quinolones_analogues_activity_dataset.csv` | 喹诺酮类似物 |

### 回归数据集（`Data/regress/`）

9 个独立回归数据集，与 MoleculeNet/ADME 格式一致，含 `SMILES` 和属性值列。

---

## 环境安装

### 方式一：使用安装脚本（推荐）

```bash
bash scripts/setup_moleculeformer.sh
```

### 方式二：手动安装

基础依赖（Docker 镜像已包含）：
- PyTorch (CUDA 12.4) + pandas + numpy + scipy + scikit-learn + tqdm

额外安装：

```bash
uv pip install rdkit torch_geometric einops scikit-fingerprints networkx
```

---

## 使用说明

### 配置参数

你可以通过两种方式配置训练参数：

#### a) 直接在代码中修改（推荐用于快速实验）

打开 `train_main.py`，在 `if __name__ == '__main__':` 代码块中修改 `args` 属性：

```python
if __name__ == '__main__':
    args = set_train_argument()

    args.num_folds  = 10                  # 交叉验证折数
    args.epochs     = 20                  # 训练轮数
    args.dataset_type = 'regression'      # 'regression' 或 'classification'
    args.model_type = 'moleculeformer_mini'  # 模型架构
    args.metric     = 'rmse'              # 评估指标
    args.split_type = 'random'            # 数据划分方式
    args.dropout    = 0                   # Dropout 率
    args.hidden_size = 100                # 隐藏层维度
    args.seed       = 0                   # 随机种子

    # 数据集路径
    path = 'LOG HLM_CLint (mL_min_kg).csv'
    args.data_path  = 'Data/ADME/split_results/' + path
```

#### b) 通过命令行参数传递

```bash
python train_main.py --epochs 50 --model_type moleculeformer --seed 42
```

---

### 命令行参数参考

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--data_path` | `str` | 必填 | 输入 CSV 文件路径 |
| `--dataset_type` | `str` | 必填 | `classification` 或 `regression` |
| `--save_path` | `str` | `model_save` | 模型保存目录 |
| `--log_path` | `str` | `log` | 日志保存目录 |
| `--model_type` | `str` | `moleculeformer` | 模型架构（见[模型一览](#模型一览6-种可选)） |
| `--metric` | `str` | 自动选择 | `auc` / `prc-auc` / `rmse` |
| `--split_type` | `str` | `random` | 划分方式：`random` / `scaffold` / `ratio_random` |
| `--num_folds` | `int` | `1` | 交叉验证折数 |
| `--epochs` | `int` | `15` | 训练轮数 |
| `--batch_size` | `int` | `50` | 批量大小 |
| `--seed` | `int` | `250` | 随机种子（确保可复现） |
| `--hidden_size` | `int` | `100` | 隐藏层维度 |
| `--dropout` | `float` | `0.0` | FPN 和 FFN 的 Dropout 率 |
| `--force_field` | `str` | `MMFF` | 3D 力场优化：`MMFF` / `UFF` / `NO` |
| `--fp_type` | `str` | `mixed` | 指纹类型：`morgan` / `mixed`（仅 FPGNN/GAT/GCN 使用） |
| `--split_ratio` | `float[3]` | `[0.8,0.1,0.1]` | 训练/验证/测试比例 |
| `--is_multitask` | `int` | `0` | 是否多任务（0=否, 1=是） |
| `--task_num` | `int` | `1` | 多任务时的任务数 |
| `--noise_rate` | `float` | `0.0` | 标签噪声率（随机翻转） |

#### 学习率（硬编码）

| 参数 | 值 | 说明 |
|------|-----|------|
| `init_lr` | 1e-4 | 起始学习率 |
| `max_lr` | 1e-3 | 峰值学习率 |
| `final_lr` | 1e-4 | 终止学习率 |
| `warmup_epochs` | 2.0 | 预热轮数 |

使用 NoamLR 风格的 warmup + decay 调度。

#### 评估指标准确匹配

- **分类任务** → `auc`（ROC-AUC）或 `prc-auc`（Precision-Recall AUC）
- **回归任务** → `rmse`（均方根误差）

> 高级用法：运行时也可使用 `rmse_mse_mae_mape_r2` 或 `auc_prcauc` 输出多指标。

---

### 运行训练

#### a) 本地运行（调试用）

```bash
cd MoleculeFormer
python train_main.py
```

#### b) 后台运行（推荐用于长时间训练）

```bash
cd MoleculeFormer
nohup python train_main.py > training_log.log 2>&1 &
```

- `nohup ... &` — 后台持续运行
- `> training_log.log` — 标准输出写入日志
- `2>&1` — 错误信息也写入日志

---

### 查看结果

- **日志文件**：保存在 `args.log_path` 指定目录，文件名自动包含参数信息，如 `log_moleculeformer_mini_random_rmse_0_NO.log`
- **模型文件**：保存在 `args.save_path` 指定目录，如 `model_save_moleculeformer_mini_random_rmse_0_NO/model.pt`

---

## 指纹分析工具

项目包含两个指纹组合搜索脚本，用于探索最佳指纹搭配：

### 分类指纹搜索（`find_fingerprint.py`）

```bash
python find_fingerprint.py
```

- 在 **14 个乳腺癌细胞系**上穷举 92 种指纹组合（1/2/3 种混合）
- 每种组合训练一个小型网络，评估 AUC
- 输出每数据集的最佳组合报告

### 回归指纹搜索（`find_fingerprint_regress.py`）

```bash
python find_fingerprint_regress.py
```

- 在 **9 个回归数据集**上穷举 92 种指纹组合
- 评估 RMSE，输出最佳组合报告

---

## 其他流水线

除主训练外，`args.py` 还定义了以下流水线的参数解析器：

| 函数 | 流水线 | 用途 |
|------|--------|------|
| `set_train_argument()` | 训练 + 交叉验证 | `train_main.py` 使用 |
| `set_predict_argument()` | 独立预测 | 加载模型对新数据预测 |
| `set_hyper_argument()` | 超参数搜索 | 自动化超参优化 |
| `set_interfp_argument()` | 指纹可解释性 | 分析哪些指纹位最重要 |
| `set_intergraph_argument()` | 图注意力可视化 | 可视化 GAT 注意力分布 |

---

## 注意事项

- **CUDA**：代码自动检测 GPU（`torch.cuda.is_available()`），无 GPU 时自动回退 CPU
- **数据格式**：CSV 必须包含 `smiles` 列和 `label` 列（回归为数值，分类为 0/1）
- **参数一致性**：`metric` 必须与 `dataset_type` 匹配（如 `auc` 不适用于回归）
- **路径说明**：`save_path` 和 `log_path` 会自动包含关键参数，方便管理不同实验结果
- **模型选择**：`moleculeformer_mini` 速度最快，适合快速实验；`moleculeformer` 精度最高但需要更多计算资源
- **3D 构象**：`force_field=MMFF` 对类药物分子效果最好，`UFF` 通用性更强但可能不够精确，`NO` 跳过优化速度最快
