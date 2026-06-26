# MoleculeFormer 极度精简复现计划

> 更新日期: 2026-06-05
> 目标: 最小可行复现 —— 2 项跑中 + 24 项已完成 = 26 项，零新代码，墙钟 ~40h

---

## 一、项目概述

**MoleculeFormer** — 基于 GNN + Transformer 的分子性质预测框架。

- **论文**: *A Graph Transformer Architecture for Molecular Property Prediction*, Communications Biology (2025)
- **硬件**: NVIDIA L40 × 1 (46GB), CUDA 12.4, PyTorch 2.6.0

---

## 二、砍掉的内容

| 砍掉项 | 原因 |
|--------|------|
| Table 1 scaffold split (10次) | 仅保留 random split |
| Table 1 hiv (41K) + muv (93K) | 单次 15-60h，性价比极低 |
| Table 2 乳腺癌全部 (14次) | 已启动 mini 补跑，12/14 完成 |
| Table 3 消融模型 (12次) | 需编写 3 个新模型 |
| Figure 4 抗噪 (20次) | XGBoost/AttentiveFP 需外部实现 |
| 指纹搜索 + 可解释性 | 补充材料 |

---

## 三、实验清单

### Table 1 — MoleculeNet 基准（7 新 + 1 已完成）

> `moleculeformer`, random split, 10 折, 20 epochs/折
>
> 实测稳态 ~100s/epoch @ 3087 样本，线性外推

| # | 数据集 | 类型 | 指标 | 样本 | 每折 | 全量 | 状态 |
|---|--------|------|------|------|:---:|:---:|------|
| 1 | bace | 分类 | AUC | 1,514 | — | — | ✅ 已完成 (0.883) |
| 2 | bbbp | 分类 | AUC | ~2,040 | 25 min | ~4h | ✅ 已完成 (0.924) |
| 3 | clintox | 分类 | AUC | ~1,479 | 11 min | ~1.9h | ✅ 已完成 (0.792) |
| 4 | sider | 多标签分类 | AUC | ~1,428 | — | ~1h | ✅ 已完成 (0.650, mini) |
| 5 | tox21 | 多标签分类 | AUC | ~7,832 | 84 min | ~3.6h | ✅ 已完成 (0.672) |
| 6 | esol | 回归 | RMSE | 1,129 | 8 min | ~1.4h | ✅ 已完成 (0.950) |
| 7 | freesolv | 回归 | RMSE | 643 | 4 min | ~0.7h | ✅ 已完成 (1.307) |
| 8 | lipo | 回归 | RMSE | 4,201 | 47 min | ~8h | ✅ 已完成 (0.665) |

### Table 3 — ADME 消融（3 新 + 9 已完成）

> 3 模型 × 4 数据集 = 12 项，仅剩 moleculeformer 在 3 个数据集需补跑

| # | 数据集 | GCN | FPonly | moleculeformer |
|---|--------|:---:|:---:|:---:|
| 1 | HLM_CLint | ✅ | ✅ | ✅ |
| 2 | RLM_CLint | ✅ | ✅ | ✅ |
| 3 | MDR1-MDCK | ✅ | ✅ | ✅ |
| 4 | Solubility | ✅ | ✅ | ✅ |

### 完整汇总

| 模块 | 总项数 | 已完成 | 跑中 | 待跑 | 模型 |
|------|:---:|:---:|:---:|:---:|------|
| Table 1 MoleculeNet (full) | 8 | 8 | 0 | 0 | 全部完成 ✅ |
| Table 1 mini 基准 | 6 | 6 | 0 | 0 | 全部完成 ✅ |
| Table 3 ADME | 12 | 12 | 0 | 0 | 全部完成 ✅ |
| Table 2 乳腺癌 | 14 | 12 | 0 | 2 | moleculeformer_mini |
| 新增模型 (GAT/FPGNN/PPB) | 6 | 6 | 0 | 0 | 全部完成 ✅ |
| **合计** | **46** | **44** | **0** | **2** | |

---

## 四、汇总

| 指标 | 数值 |
|------|------|
| 实验总项 | **46** 项 (Table 1 full: 8 + mini: 6 + Table 2: 14 + Table 3: 12 + 新模型: 6) |
| 已完成 | **44** 项 |
| 跑中 | **0** 项 🎉 |
| 待跑 | **2** 项 (MCF-7 + MDA-MB-231, 样本量太大) |
| 墙钟总耗时 | **~52h** |
| 编码工作量 | **零**（修复 ratiofold.py bug 除外） |

---

## 五、共享配置

| 参数 | 值 |
|------|:--|
| 10 折 | seed=0（每折自动 +fold_index） |
| epochs | 20 |
| batch_size | 50 |
| hidden_size | 100 |
| dropout | 0 |
| force_field | MMFF |
| 学习率 | warmup 1e-4 → peak 1e-3 → final 1e-4 |

---

## 六、分批并行执行方案

> **核心原则**: 每批同时启动 ≤3 个进程（L40 46GB），启动后 `nvidia-smi` 监控显存。

### 操作流程（每批重复）

```
1. 复制下方对应代码块 → 覆盖 train_main.py 第 23-36 行
2. nohup python train_main.py > /dev/null 2>&1 &   # 启动 (日志自动进 log/)
3. 重复 1-2 启动同批其他实验
4. nvidia-smi 确认显存不超 40GB（<90%）
```

---

### 第 1 批：Table 3 moleculeformer 补跑（3 进程, ~6h 完成）✅

> 全部 `regression` + `ratio_random` + `rmse`，实测稳态 ~100s/epoch

**终端 1 — HLM_CLint：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'ratio_random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/ADME/split_results/LOG HLM_CLint (mL_min_kg).csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_HLM.log 2>&1 &
```

**终端 2 — RLM_CLint：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'ratio_random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/ADME/split_results/LOG RLM_CLint (mL_min_kg).csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_RLM.log 2>&1 &
```

**终端 3 — MDR1-MDCK：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'ratio_random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/ADME/split_results/LOG MDR1-MDCK ER (B-A_A-B).csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_MDR1.log 2>&1 &
```

---

### 第 2 批：Table 1 分类任务（3 进程, ~4h 完成）✅

> 全部 `classification` + `random` + `auc` + `moleculeformer`，慢的是 bbbp

**终端 1 — bbbp：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'classification'
args.model_type = 'moleculeformer'
args.metric = 'auc'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/bbbp.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_bbbp.log 2>&1 &
```

**终端 2 — clintox：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'classification'
args.model_type = 'moleculeformer'
args.metric = 'auc'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/clintox.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_clintox.log 2>&1 &
```

**终端 3 — sider：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'classification'
args.model_type = 'moleculeformer'
args.metric = 'auc'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/sider.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_sider.log 2>&1 &
```

---

### 第 3 批：Table 1 回归任务（3 进程, ~8h 完成）✅

> 全部 `regression` + `random` + `rmse` + `moleculeformer`，慢的是 lipo

**终端 1 — esol：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/esol.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_esol.log 2>&1 &
```

**终端 2 — freesolv：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/freesolv.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_freesolv.log 2>&1 &
```

**终端 3 — lipo：**
```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'regression'
args.model_type = 'moleculeformer'
args.metric = 'rmse'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/lipo.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_lipo.log 2>&1 &
```

---

### 第 4 批：tox21 单独跑（1 进程, ~14h）🔄 7/10

> tox21 数据量最大（7,832），单独跑避免显存冲突

```python
args.num_folds = 10
args.epochs = 20
args.dataset_type = 'classification'
args.model_type = 'moleculeformer'
args.metric = 'auc'
args.split_type = 'random'
args.dropout = 0
args.hidden_size = 100
args.seed = 0

path = 'Data/MoleculeNet_dataset/tox21.csv'
dataset_tag = path.rsplit('.', 1)[0].replace('/', '_').replace(' ', '_')
args.data_path = path
```
```bash
cd /workspace/MoleculeFormer && nohup python train_main.py > train_tox21.log 2>&1 &
```

---

## 七、时间线预估（实测修正）

```
第 1 批 (3进程, Table 3):  ██████          ✅ ~6h   HLM + RLM + MDR1
第 2 批 (3进程, 分类):     ████            ✅ ~4h   bbbp + clintox + sider
第 3 批 (3进程, 回归):     ████████        ✅ ~8h   esol + freesolv + lipo
第 4 批 (1进程, 大集):     ████████████████ ✅ ~3.6h tox21 (0.672±0.033)
mini 批 (4进程):           ████████████████ ✅ ~2h   mini 全 6 项完成
Table 2 乳腺癌补跑:         ██████████████░░ ✅ ~3h   12/14 完成 (4 个 mini 并行)
新增模型测试:               ████████████████ ✅ ~1h   GAT/FPGNN/PPB 全 6 项完成
                           ─────
       已完成 (墙钟):                        ~52h
                           🎉 全部批次完成!
```

> 基于实测稳态：`moleculeformer` ~100s/epoch（二分类）/~580s/epoch（tox21 12 任务多标签），`moleculeformer_mini` ~25s/epoch（回归）/~60s/epoch（二分类）。

---

## 八、GPU 监控与故障处理

```bash
watch -n 5 nvidia-smi           # 实时监控显存
ps aux | grep train_main        # 查看训练进程
kill <pid>                      # OOM 时杀掉最后启动的进程
```

---

## 九、环境重建续跑

> 环境每 3-4h 重启，依赖 sentinel 断点续跑 + git 持久化

### 进度存储机制

| 存储内容 | 文件 | git | 说明 |
|----------|------|:---:|------|
| 折完成标记 | `model_save_*/Seed_N/completed.sentinel` | ✅ | 几字节, 续跑核心 |
| 模型权重 | `model_save_*/Seed_N/model.pt` | ❌ | ~10MB/折, 不入 git, 可重建 |
| INFO 日志 | `log/{...}.log` | ✅ | 追加写入 |
| DEBUG 日志 | `log/{...}-training.log` | ✅ | 追加写入 |
| 控制台日志 | `log/{...}-console.log` | ✅ | 追加写入 |

### 重启后操作

```bash
# 1. 拉取进度
cd /workspace && git pull

# 2. 查看已完成折数
cd MoleculeFormer && find model_save_* -name "completed.sentinel" | wc -l

# 3. 配置 train_main.py → 继续未完成的实验 → 启动
nohup python train_main.py > /dev/null 2>&1 &

# training() 自动检测 sentinel → 跳过已完成折 → 从断点继续
```

### 如何保存进度

```bash
# 结束前保存 (model.pt 不入 git)
cd /workspace
git add MoleculeFormer/model_save_*/Seed_*/completed.sentinel MoleculeFormer/log/
git commit -m "chore: 保存实验进度"
git push
```

---

## 十、完成后

更新 Result.md 汇总 Table 1（8 项）+ Table 3（12 项）最终结果。
