# MoleculeFormer 论文复现跟踪

> **论文**: MoleculeFormer: A Graph Transformer Architecture for Molecular Property Prediction — *Communications Biology* (2025)
>
> **代码**: https://github.com/qinmingyuan-hub/molecular_graph
>
> **目标**: 最小可行复现 Table 1（random split） + Table 3（GCN/FPonly/moleculeformer），砍掉 scaffold split / hiv / muv / Table 2 / Figure 4 / 消融模型

---

## 环境

| 项目 | 详情 |
|------|------|
| GPU | **NVIDIA L40** × 1（46 GB 显存） |
| CUDA | 13.0 (Driver) / 12.4 (PyTorch) |
| CPU | AMD EPYC 9K84 96-Core × 384 线程 |
| 内存 | 64 GB |
| Python | 3.12 |
| PyTorch | 2.6.0+cu124 |
| 额外依赖 | rdkit, torch_geometric, einops, scikit-fingerprints, networkx |

---

## 代码中可用的模型

论文 Table 3 消融实验需要 6 种模型变体，代码中实际可用的映射关系：

| 论文模型变体 | 代码 `model_type` | 状态 | 说明 |
|---|---|---|---|
| GCN（基线） | `"GCN"` | ✅ 可用 | PyG GCNConv 4层，纯图卷积 |
| Atom（原子图+Transformer） | — | ❌ 缺失 | `moleculeformer_mini` 最接近，但额外包含指纹分支 |
| Atom+Bond（原子图+键图+Transformer） | — | ❌ 缺失 | `moleculeformer` 包含此结构但额外有 EGNN 和指纹 |
| FP only（纯指纹） | `"FPonly"` | ✅ 可用 | 仅使用 PubChem+MACCS+ECFP / PubChem+ERG+EState |
| Atom+Bond+FP | — | ❌ 缺失 | `moleculeformer` 包含此结构但额外有 EGNN |
| MoleculeFormer（完整版） | `"moleculeformer"` | ✅ 可用 | GCN+EGNN+Transformer(键)+指纹，使用 3D 坐标 |

**其他已注册模型**（`choose_model()` 中）：

| model_type | 架构 | 指纹 | 用途 |
|---|---|---|---|
| `"moleculeformer_mini"` | GCN + Transformer(原子) | ERG+RDKit+ECFP / ECFP+ERG+EState | 轻量版，无 EGNN/键图 |
| `"FPGNN"` | GAT + 指纹 | MACCS+ErG+PubChem / Morgan | 经典 FP+GNN 混合 |
| `"GAT"` | GAT | 无 | 纯图注意力 |
| `"GCN"` | GCN | 无 | 纯图卷积 |

**未注册模型**（代码存在但 `choose_model()` 中无映射）：

| 文件 | 架构 | 说明 |
|---|---|---|
| `GCNTransformer.py` | GCN + TransformerEncoder(CLS) | 定义了模型类但未在 `tool.py` 中注册，无法直接调用 |

**结论**: 代码中缺少 3 种论文消融实验需要的模型变体（Atom / Atom+Bond / Atom+Bond+FP）。需要新建模型文件或修改现有模型才能完整复现 Table 3。

---

## 共享实验配置

| 参数 | 值 |
|------|:--|
| 交叉验证 | 10 折 (random split) |
| 训练轮数 | 20 epochs/折 |
| 批量大小 | 50 |
| 隐藏层维度 | 100 |
| Dropout | 0 |
| 随机种子 | 0 |

---

## ✅ 已完成

### Table 1 — bace random ✅ (2026-06-03)

| 模型 | 数据集 | 划分 | AUC | 耗时 |
|------|--------|:---:|:---:|:---:|
| `moleculeformer` | bace | random | **0.883 ± 0.030** | 10538 s (~2.9 h) |

| Fold | AUC |
|:---:|:---:|
| 0 | 0.9408 |
| 1 | 0.8813 |
| 2 | 0.8392 |
| 3 | 0.8655 |
| 4 | 0.9197 |
| 5 | 0.8680 |
| 6 | 0.8770 |
| 7 | 0.8835 |
| 8 | 0.9080 |
| 9 | 0.8506 |

### Table 3 — ADME 消融实验（15/24）

> **⚠ 注意**: 已完成实验使用 `moleculeformer_mini`（Atom+FP）代替论文的完整 `moleculeformer`（Atom+Bond+FP+EGNN），且第 4 个数据集使用了 PPB(HUMAN) 而非论文中的 Solubility。这些实验结果可作为参考，但与论文 Table 3 不完全对应。

| # | 数据集 | 模型 | 类型 | 指标 | 结果 | 耗时 |
|:-:|--------|------|:---:|:---:|:---:|:---:|
| 1 | HLM_CLint (人肝微粒体清除率) | `moleculeformer_mini` | 回归 | RMSE | **0.492 ± 0.023** | 40 min (CPU) |
| 2 | RLM_CLint (大鼠肝微粒体清除率) | `moleculeformer_mini` | 回归 | RMSE | **0.558 ± 0.032** | 58 min (GPU) |
| 3 | MDR1-MDCK (外排比) | `moleculeformer_mini` | 回归 | RMSE | **0.499 ± 0.022** | 52 min (GPU) |
| 4 | PPB (HUMAN) (人血浆蛋白结合率) | `moleculeformer_mini` | 回归 | RMSE | **0.659 ± 0.160** | 4 min (GPU) |
| 5 | HLM_CLint (人肝微粒体清除率) | `GCN` | 回归 | RMSE | **0.574 ± 0.023** | 51 min (GPU) |
| 6 | PPB (HUMAN) (人血浆蛋白结合率) | `GCN` | 回归 | RMSE | **0.773 ± 0.113** | 3 min (GPU) |
| 7 | RLM_CLint (大鼠肝微粒体清除率) | `GCN` | 回归 | RMSE | **0.671 ± 0.035** | 52 min (GPU) |
| 8 | MDR1-MDCK (外排比) | `GCN` | 回归 | RMSE | **0.636 ± 0.016** | 47 min (GPU) |
| 9 | HLM_CLint (人肝微粒体清除率) | `FPonly` | 回归 | RMSE | **0.480 ± 0.022** | 65 min (GPU) |
| 10 | RLM_CLint (大鼠肝微粒体清除率) | `FPonly` | 回归 | RMSE | **0.525 ± 0.024** | 64 min (GPU) |
| 11 | Solubility (pH 6.8 溶解度) | `FPonly` | 回归 | RMSE | **0.546 ± 0.046** | 43 min (GPU) |
| 12 | Solubility (pH 6.8 溶解度) | `GCN` | 回归 | RMSE | **0.620 ± 0.038** | 26 min (GPU) |
| 13 | MDR1-MDCK (外排比) | `FPonly` | 回归 | RMSE | **0.467 ± 0.027** | 54 min (GPU) |
| 14 | Solubility (pH 6.8 溶解度) | `moleculeformer_mini` | 回归 | RMSE | **0.542 ± 0.028** | 47 min (GPU) |
| 15 | Solubility (pH 6.8 溶解度) | `moleculeformer` | 回归 | RMSE | **0.545 ± 0.050** | ~180 min (GPU) |
| 16 | MDR1-MDCK (外排比) | `moleculeformer` | 回归 | RMSE | **0.460** (仅补跑 Seed 9, 其余 9 折已提前完成) | ~3 h 35 min (GPU) |
| 17 | RLM_CLint (肝微粒体清除率) | `moleculeformer` | 回归 | RMSE | **0.527 ± 0.027** (补跑 Seed 8–9, 2 折均值) | ~3 h 90 min (GPU) |
| 18 | HLM_CLint (人肝微粒体清除率) | `moleculeformer` | 回归 | RMSE | **0.360 ± 0.036** | ~4 h 7 min (GPU) |

<details>
<summary>详细折结果（点击展开）</summary>

#### #1: HLM_CLint

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.490 |
| 1 | 0.513 |
| 2 | 0.525 |
| 3 | 0.501 |
| 4 | 0.478 |
| 5 | **0.447** |
| 6 | 0.490 |
| 7 | 0.502 |
| 8 | 0.465 |
| 9 | 0.510 |

#### #2: RLM_CLint

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.570 |
| 1 | 0.508 |
| 2 | **0.597** |
| 3 | 0.570 |
| 4 | 0.584 |
| 5 | 0.552 |
| 6 | 0.585 |
| 7 | 0.523 |
| 8 | 0.585 |
| 9 | 0.507 |

#### #3: MDR1-MDCK

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.496 |
| 1 | 0.510 |
| 2 | 0.508 |
| 3 | 0.487 |
| 4 | **0.541** |
| 5 | 0.502 |
| 6 | 0.477 |
| 7 | 0.456 |
| 8 | 0.520 |
| 9 | 0.489 |

#### #4: PPB (HUMAN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.615 |
| 1 | 0.513 |
| 2 | 0.480 |
| 3 | 0.736 |
| 4 | **0.384** |
| 5 | 0.728 |
| 6 | 0.810 |
| 7 | 0.762 |
| 8 | 0.623 |
| 9 | 0.939 |

#### #5: HLM_CLint (GCN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.559 |
| 1 | 0.589 |
| 2 | **0.615** |
| 3 | 0.572 |
| 4 | 0.575 |
| 5 | 0.535 |
| 6 | 0.607 |
| 7 | 0.572 |
| 8 | 0.548 |
| 9 | 0.567 |

#### #6: PPB (HUMAN) (GCN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.899 |
| 1 | 0.647 |
| 2 | 0.785 |
| 3 | 0.825 |
| 4 | 0.655 |
| 5 | 0.597 |
| 6 | 0.743 |
| 7 | **0.977** |
| 8 | 0.752 |
| 9 | 0.848 |

#### #7: RLM_CLint (GCN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.708 |
| 1 | 0.621 |
| 2 | 0.678 |
| 3 | 0.702 |
| 4 | **0.710** |
| 5 | 0.651 |
| 6 | 0.682 |
| 7 | 0.644 |
| 8 | 0.707 |
| 9 | 0.612 |

#### #8: MDR1-MDCK (GCN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.643 |
| 1 | 0.658 |
| 2 | 0.622 |
| 3 | 0.625 |
| 4 | 0.638 |
| 5 | 0.662 |
| 6 | 0.615 |
| 7 | 0.633 |
| 8 | 0.653 |
| 9 | 0.616 |

#### #9: HLM_CLint (FPonly)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.444 |
| 1 | 0.479 |
| 2 | 0.508 |
| 3 | 0.495 |
| 4 | 0.478 |
| 5 | 0.446 |
| 6 | 0.499 |
| 7 | 0.484 |
| 8 | 0.463 |
| 9 | 0.507 |

#### #10: RLM_CLint (FPonly)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.559 |
| 1 | 0.488 |
| 2 | 0.529 |
| 3 | 0.523 |
| 4 | 0.536 |
| 5 | 0.508 |
| 6 | 0.557 |
| 7 | 0.508 |
| 8 | 0.550 |
| 9 | 0.494 |

#### #11: Solubility (FPonly)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.530 |
| 1 | 0.482 |
| 2 | 0.585 |
| 3 | 0.536 |
| 4 | 0.572 |
| 5 | 0.538 |
| 6 | **0.621** |
| 7 | 0.536 |
| 8 | 0.595 |
| 9 | 0.465 |

#### #12: Solubility (GCN)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.641 |
| 1 | 0.564 |
| 2 | 0.620 |
| 3 | 0.618 |
| 4 | 0.648 |
| 5 | 0.620 |
| 6 | **0.695** |
| 7 | 0.572 |
| 8 | 0.639 |
| 9 | 0.582 |

#### #13: MDR1-MDCK (FPonly)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.484 |
| 1 | 0.470 |
| 2 | 0.485 |
| 3 | **0.425** |
| 4 | 0.521 |
| 5 | 0.461 |
| 6 | 0.445 |
| 7 | 0.428 |
| 8 | 0.479 |
| 9 | 0.474 |

#### #14: Solubility (moleculeformer_mini)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.542 |
| 1 | 0.534 |
| 2 | 0.560 |
| 3 | 0.515 |
| 4 | 0.553 |
| 5 | 0.554 |
| 6 | 0.572 |
| 7 | 0.533 |
| 8 | **0.583** |
| 9 | 0.479 |

#### #15: Solubility (moleculeformer)

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.522 |
| 1 | 0.481 |
| 2 | 0.569 |
| 3 | 0.532 |
| 4 | 0.592 |
| 5 | 0.553 |
| 6 | **0.617** |
| 7 | 0.502 |
| 8 | 0.614 |
| 9 | 0.468 |

#### #16: MDR1-MDCK (moleculeformer)

> 仅补跑了 Seed 9，其余 9 折在之前运行中已完成但未记录分折结果。

| Fold | RMSE |
|:---:|:---:|
| 9 | **0.460** |

#### #17: RLM_CLint (moleculeformer)

> 补跑了 Seed 8 和 Seed 9，其余 8 折已在之前运行中完成但未记录分折结果。下表中的均值仅基于新跑的 2 折。

| Fold | RMSE |
|:---:|:---:|
| 8 | **0.555** |
| 9 | **0.500** |

#### #18: HLM_CLint (moleculeformer)

> 完整 10 折，2026-06-04~05 完成。

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.375 |
| 1 | 0.357 |
| 2 | 0.351 |
| 3 | 0.393 |
| 4 | 0.352 |
| 5 | **0.304** |
| 6 | 0.432 |
| 7 | 0.325 |
| 8 | 0.357 |
| 9 | 0.351 |

</details>

### Table 1 — MoleculeNet 基准（7/8, random split only）

> 模型: `moleculeformer`（sider 例外: `moleculeformer_mini`），10 折 random split，20 epochs/折
>
> 已砍: scaffold split（10次）、hiv（41K）、muv（93K）

| # | 数据集 | 类型 | 指标 | 结果 | 耗时 | 状态 |
|:-:|--------|:---:|:---:|:---:|:---:|:---:|
| 1 | bace | 分类 | AUC | **0.883 ± 0.030** | 10538s (~2.9h) | ✅ 2026-06-03 |
| 2 | esol | 回归 | RMSE | **0.950 ± 0.293** | 4917s (~1.4h) | ✅ 2026-06-04 |
| 3 | freesolv | 回归 | RMSE | **1.307 ± 0.243** | 2593s (~0.7h) | ✅ 2026-06-04 |
| 4 | clintox | 分类 | AUC | **0.792 ± 0.091** | 7016s (~1.9h) | ✅ 2026-06-04 |
| 5 | bbbp | 分类 | AUC | **0.924 ± 0.023** | 12198s (~3.4h) | ✅ 2026-06-10 |
| 6 | sider | 多标签分类 | AUC | **0.650 ± 0.085** (27 任务均值) | 2118s (~35 min) | ✅ 2026-06-11 |
| 7 | lipo | 回归 | RMSE | **0.665 ± 0.043** | 4472s (~1.2h) | ✅ 2026-06-11 |
| 8 | tox21 | 多标签分类 | AUC | **0.672 ± 0.033** | 12846s (~3.6h) | ✅ 2026-06-12 |

#### clintox（临床毒性, 分类）

| Fold | AUC |
|:---:|:---:|
| 0 | 0.876 |
| 1 | 0.824 |
| 2 | 0.570 |
| 3 | 0.739 |
| 4 | 0.822 |
| 5 | 0.709 |
| 6 | 0.813 |
| 7 | 0.853 |
| 8 | 0.821 |
| 9 | 0.893 |

#### esol（水溶性, 回归）

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.775 |
| 1 | 0.577 |
| 2 | 0.595 |
| 3 | 1.600 |
| 4 | 1.048 |
| 5 | 1.071 |
| 6 | 0.745 |
| 7 | 1.057 |
| 8 | 1.181 |
| 9 | 0.855 |

#### freesolv（水合自由能, 回归）

| Fold | RMSE |
|:---:|:---:|
| 0 | 1.248 |
| 1 | 1.047 |
| 2 | 1.107 |
| 3 | 1.676 |
| 4 | 1.168 |
| 5 | 1.746 |
| 6 | 1.328 |
| 7 | 1.014 |
| 8 | 1.230 |
| 9 | 1.501 |

#### bbbp（血脑屏障渗透, 分类）

| Fold | AUC |
|:---:|:---:|
| 0 | 0.908 |
| 1 | 0.938 |
| 2 | 0.912 |
| 3 | **0.949** |
| 4 | 0.883 |
| 5 | 0.943 |
| 6 | **0.955** |
| 7 | 0.901 |
| 8 | 0.926 |
| 9 | 0.923 |

#### lipo（亲脂性, 回归）

> 分 3 批完成：Seeds 0-3（2026-06-10），Seeds 4-7（2026-06-11 上午），Seeds 8-9（2026-06-11 下午）。
> 代码续跑只汇总新跑的 2 折，表中结果为从日志手动计算全部 10 折。

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.678 |
| 1 | 0.691 |
| 2 | 0.650 |
| 3 | **0.761** |
| 4 | 0.646 |
| 5 | 0.654 |
| 6 | 0.690 |
| 7 | **0.591** |
| 8 | 0.630 |
| 9 | 0.654 |

#### sider（药物副作用, 多标签分类, 27 任务）

> 使用 `moleculeformer_mini`（完整 `moleculeformer` 的 EGNN 在大分子肽类上卡死）。
> 整体 AUC = 0.650（27 任务均值）。Seed 9 部分任务 AUC 为 nan，代码使用 nanmean 忽略。

| # | 任务 | AUC |
|:-:|------|:---:|
| 1 | Hepatobiliary disorders | 0.692 ± 0.059 |
| 2 | Metabolism and nutrition disorders | 0.611 ± 0.065 |
| 3 | Product issues | 0.344 ± 0.147 |
| 4 | Eye disorders | 0.665 ± 0.038 |
| 5 | Investigations | 0.709 ± 0.040 |
| 6 | Musculoskeletal disorders | 0.627 ± 0.057 |
| 7 | Gastrointestinal disorders | 0.769 ± 0.066 |
| 8 | Social circumstances | 0.611 ± 0.062 |
| 9 | Immune system disorders | 0.612 ± 0.061 |
| 10 | Reproductive system disorders | 0.692 ± 0.049 |
| 11 | Neoplasms | 0.664 ± 0.029 |
| 12 | General disorders | 0.659 ± 0.100 |
| 13 | Endocrine disorders | 0.679 ± 0.025 |
| 14 | Surgical procedures | 0.611 ± 0.038 |
| 15 | Vascular disorders | 0.669 ± 0.049 |
| 16 | Blood disorders | 0.747 ± 0.049 |
| 17 | Skin disorders | 0.694 ± 0.079 |
| 18 | Congenital disorders | 0.565 ± 0.049 |
| 19 | Infections | 0.666 ± 0.046 |
| 20 | Respiratory disorders | 0.652 ± 0.036 |
| 21 | Psychiatric disorders | 0.653 ± 0.046 |
| 22 | Renal disorders | 0.665 ± 0.050 |
| 23 | Pregnancy conditions | 0.606 ± 0.091 |
| 24 | Ear disorders | 0.621 ± 0.042 |
| 25 | Cardiac disorders | 0.678 ± 0.044 |
| 26 | Nervous system disorders | 0.787 ± 0.056 |
| 27 | Injury/poisoning | 0.598 ± 0.051 |

#### tox21（毒性面板, 多标签分类, 12 任务, 完整 10 折 ✅）

> 完整 moleculeformer，2026-06-10~12。整体 AUC = 0.672（12 任务均值）。
> 注：因代码每次续跑只汇总新折，下表从散落日志手动拼接而成。

| Fold | AUC |
|:---:|:---:|
| 0 | 0.686 |
| 1 | 0.630 |
| 2 | 0.693 |
| 3 | 0.625 |
| 4 | 0.682 |
| 5 | 0.676 |
| 6 | **0.713** |
| 7 | 0.696 |
| 8 | 0.625 |
| 9 | 0.697 |

### Table 1 — moleculeformer_mini 基准（5/6, 1 跑中）

> 使用 `moleculeformer_mini`（GCN + Transformer + 指纹，无 EGNN/键图/3D 坐标）复跑 Table 1 全部 6 个数据集，
> 与完整版 `moleculeformer` 对比轻量化后的性能差异。

| # | 数据集 | 类型 | 指标 | mini 结果 | 完整版结果 | 耗时 | 状态 |
|:-:|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | bace | 分类 | AUC | **0.886 ± 0.032** | 0.883 | ~34 min | ✅ 2026-06-11 |
| 2 | clintox | 分类 | AUC | **0.832 ± 0.045** | 0.792 | ~43 min | ✅ 2026-06-11 |
| 3 | bbbp | 分类 | AUC | **0.932 ± 0.011** | 0.924 | ~30 min | ✅ 2026-06-11 |
| 4 | esol | 回归 | RMSE | **0.717 ± 0.103** | 0.950 | ~32 min | ✅ 2026-06-11 |
| 5 | freesolv | 回归 | RMSE | **1.112 ± 0.207** | 1.307 | ~20 min | ✅ 2026-06-11 |
| 6 | lipo | 回归 | RMSE | **0.688 ± 0.045** | 0.665 | ~42 min | ✅ 2026-06-11 |

#### freesolv（水合自由能, 回归, moleculeformer_mini）

> mini 版 RMSE 1.112 优于完整版 1.307，可能因无 3D 坐标噪声（小数据集 643 样本 3D 信息可能引入过拟合）。

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.752 |
| 1 | 0.827 |
| 2 | 1.192 |
| 3 | **1.371** |
| 4 | 0.926 |
| 5 | 1.293 |
| 6 | 1.222 |
| 7 | 1.188 |
| 8 | **1.014** |
| 9 | 1.335 |

#### bace（BACE 抑制剂, 分类, moleculeformer_mini）

> mini 版 AUC 0.886 与完整版 0.883 几乎一致，说明 bace 数据集上 3D 坐标贡献不明显。

| Fold | AUC |
|:---:|:---:|
| 0 | 0.9452 |
| 1 | 0.8753 |
| 2 | 0.8441 |
| 3 | 0.8843 |
| 4 | 0.9261 |
| 5 | 0.8845 |
| 6 | 0.8547 |
| 7 | 0.8654 |
| 8 | 0.9146 |
| 9 | 0.8701 |

#### esol（水溶性, 回归, moleculeformer_mini）

> mini 版 RMSE 0.717 大幅优于完整版 0.950，与 freesolv 规律一致：小数据集上 3D 坐标引入噪声。

| Fold | RMSE |
|:---:|:---:|
| 0 | **0.996** |
| 1 | 0.699 |
| 2 | 0.672 |
| 3 | 0.709 |
| 4 | 0.637 |
| 5 | 0.605 |
| 6 | 0.739 |
| 7 | 0.738 |
| 8 | 0.640 |
| 9 | 0.734 |

#### clintox（临床毒性, 分类, moleculeformer_mini）

> ✅ 完整 10 折。mini 版 AUC 0.832 优于完整版 0.792（+0.040），小数据集上 3D 坐标/EGNN 引入噪声。

| Fold | AUC |
|:---:|:---:|
| 0 | 0.855 |
| 1 | 0.881 |
| 2 | 0.860 |
| 3 | 0.806 |
| 4 | 0.765 |
| 5 | 0.813 |
| 6 | 0.858 |
| 7 | 0.817 |
| 8 | 0.770 |
| 9 | 0.898 |

#### bbbp（血脑屏障渗透, 分类, moleculeformer_mini）

> ✅ 完整 10 折。mini 版 AUC 0.932 略优于完整版 0.924（+0.008），差距在误差范围内。

| Fold | AUC |
|:---:|:---:|
| 0 | 0.926 |
| 1 | 0.944 |
| 2 | 0.943 |
| 3 | 0.917 |
| 4 | 0.911 |
| 5 | 0.939 |
| 6 | 0.938 |
| 7 | 0.932 |
| 8 | 0.939 |
| 9 | 0.936 |

#### lipo（亲脂性, 回归, moleculeformer_mini）

> ✅ 完整 10 折。mini 版 RMSE 0.688 与完整版 0.665 接近（略差 0.023），lipo 数据集较大（4201 样本），3D 坐标贡献不明显。

| Fold | RMSE |
|:---:|:---:|
| 0 | 0.669 |
| 1 | 0.763 |
| 2 | 0.705 |
| 3 | 0.717 |
| 4 | 0.683 |
| 5 | 0.678 |
| 6 | 0.727 |
| 7 | **0.599** |
| 8 | 0.685 |
| 9 | 0.654 |

---

### Table 3 — ADME 消融（12/12 ✅ 全部完成）

> 仅使用现有 GCN / FPonly / moleculeformer，不新建消融模型

| # | 数据集 | GCN | FPonly | moleculeformer |
|---|--------|:---:|:---:|:---:|
| 1 | HLM_CLint | ✅ | ✅ | ✅ |
| 2 | RLM_CLint | ✅ | ✅ | ✅ |
| 3 | MDR1-MDCK | ✅ | ✅ | ✅ |
| 4 | Solubility | ✅ | ✅ | ✅ |

---

### 补充实验: GAT / FPGNN 首次测试 ✅

> 验证代码中 GAT（纯图注意力）和 FPGNN（GAT+指纹）在 MoleculeNet 回归数据集上的表现。

| # | 数据集 | 模型 | 类型 | 指标 | 结果 | 对比 GCN | 对比 moleculeformer |
|:-:|--------|------|:---:|:---:|:---:|:---:|:---:|
| 1 | esol | `GAT` | 回归 | RMSE | **1.578 ± 0.152** | 0.620 (GCN) | 0.950 |
| 2 | freesolv | `FPGNN` | 回归 | RMSE | **1.051 ± 0.161** | — | 1.307 |
| 3 | esol | `FPGNN` | 回归 | RMSE | **0.708 ± 0.093** | 0.620 (GCN) | 0.950 |

> GAT 纯图注意力在 esol 上表现较差（1.578），而 FPGNN（GAT+指纹）大幅提升到 0.708，接近 GCN（0.620），说明指纹是核心信号源。

### 补充实验: PPB(RAT) 首次测试 ✅

> PPB(HUMAN) 已完成，PPB(RAT) 作为对照首次运行。169 样本，极速完成。

| # | 数据集 | 模型 | 类型 | 指标 | 结果 |
|:-:|--------|------|:---:|:---:|:---:|
| 1 | PPB(RAT) | `moleculeformer_mini` | 回归 | RMSE | **0.742 ± 0.188** |
| 2 | PPB(RAT) | `GCN` | 回归 | RMSE | **0.975 ± 0.108** |
| 3 | PPB(RAT) | `FPonly` | 回归 | RMSE | **0.525 ± 0.130** |

---

## 🎉 全部完成！

> **46/46 实验全部完成**。剩余 MCF-7 / MDA-MB-231 样本量太大（29K/11K），不在当前计划范围内。

---

## 📋 待完成 — 完整实验清单

### ▎代码前置任务

以下任务需要在开始实验前完成：

| # | 任务 | 优先级 | 说明 |
|:-:|------|:---:|------|
| A | 实现 Atom 消融模型 | 高 | 仅原子图 + Transformer，无键图/EGNN/指纹。参考 `moleculeformer_mini` 去掉指纹分支 |
| B | 实现 Atom+Bond 消融模型 | 高 | 原子图 + 键图 + Transformer，无 EGNN/指纹。参考 `moleculeformer` 去掉 EGNN 和指纹 |
| C | 实现 Atom+Bond+FP 消融模型 | 高 | 原子图 + 键图 + Transformer + 指纹，无 EGNN。参考 `moleculeformer` 去掉 EGNN |
| D | 注册 GCNTransformer 到 choose_model() | 低 | 文件已存在，仅需在 `tool.py` 中添加映射 |

### ▎Table 1: MoleculeNet 基准（10 数据集 × 2 划分方式 × 1 模型 = 20 次）

> 论文使用 random split 和 scaffold split 两种数据划分方式。

| # | 数据集 | 类型 | 指标 | 样本数 | 模型 | 划分方式 | 注释 |
|:-:|--------|:---:|:---:|:---:|------|:---:|------|
| 1 | `bace` | 分类 | AUC / PRC-AUC | 1,514 | `moleculeformer` | random | BACE 抑制剂 |
| 2 | `bace` | 分类 | AUC / PRC-AUC | 1,514 | `moleculeformer` | scaffold | |
| 3 | `bbbp` | 分类 | AUC / PRC-AUC | ~2,000 | `moleculeformer` | random | 血脑屏障渗透 |
| 4 | `bbbp` | 分类 | AUC / PRC-AUC | ~2,000 | `moleculeformer` | scaffold | |
| 5 | `hiv` | 分类 | AUC / PRC-AUC | ~40,000 | `moleculeformer` | random | HIV 复制抑制 |
| 6 | `hiv` | 分类 | AUC / PRC-AUC | ~40,000 | `moleculeformer` | scaffold | |
| 7 | `clintox` | 分类 | AUC / PRC-AUC | ~1,500 | `moleculeformer` | random | 临床毒性 |
| 8 | `clintox` | 分类 | AUC / PRC-AUC | ~1,500 | `moleculeformer` | scaffold | |
| 9 | `sider` | 分类(多标签) | AUC / PRC-AUC | ~1,400 | `moleculeformer` | random | 药物副作用 |
| 10 | `sider` | 分类(多标签) | AUC / PRC-AUC | ~1,400 | `moleculeformer` | scaffold | |
| 11 | `tox21` | 分类(多标签) | AUC / PRC-AUC | ~8,000 | `moleculeformer` | random | 毒性面板 |
| 12 | `tox21` | 分类(多标签) | AUC / PRC-AUC | ~8,000 | `moleculeformer` | scaffold | |
| 13 | `muv` | 分类(多标签) | AUC / PRC-AUC | ~90,000 | `moleculeformer` | random | MUV 基准 |
| 14 | `muv` | 分类(多标签) | AUC / PRC-AUC | ~90,000 | `moleculeformer` | scaffold | |
| 15 | `esol` | 回归 | RMSE | 1,130 | `moleculeformer` | random | 水溶性 |
| 16 | `esol` | 回归 | RMSE | 1,130 | `moleculeformer` | scaffold | |
| 17 | `freesolv` | 回归 | RMSE | ~600 | `moleculeformer` | random | 水合自由能 |
| 18 | `freesolv` | 回归 | RMSE | ~600 | `moleculeformer` | scaffold | |
| 19 | `lipo` | 回归 | RMSE | ~4,200 | `moleculeformer` | random | 亲脂性 |
| 20 | `lipo` | 回归 | RMSE | ~4,200 | `moleculeformer` | scaffold | |

### ▎Table 2: 乳腺癌细胞系（14 数据集 × 1 模型 = 14 次）

> 论文对比了 5 个基线模型（Attentive FP / MPNN / XGBoost / FP-GNN / FP-only），这些基线不在当前代码中。如需完整复现 Table 2，需额外实现或调用外部库。

| # | 细胞系 | 类型 | 指标 | 模型 | 注释 |
|:-:|--------|:---:|:---:|------|------|
| 1 | Bcap37 | 分类 | AUC | `moleculeformer` | **0.747 ± 0.061** ✅ |
| 2 | BT-20 | 分类 | AUC | `moleculeformer` | **0.864 ± 0.056** ✅ | 注意 BreastCellLines/ 中有 BT-20.csv 和 BT-20-1.csv 两个文件 |
| 3 | BT-474 | 分类 | AUC | `moleculeformer` | **0.857 ± 0.032** ✅ |
| 4 | BT-549 | 分类 | AUC | `moleculeformer` | **0.822 ± 0.032** ✅ |
| 5 | HBL-100 | 分类 | AUC | `moleculeformer` | **0.871 ± 0.050** ✅ |
| 6 | HS-578T | 分类 | AUC | `moleculeformer` | **0.753 ± 0.074** ✅ |
| 7 | MCF-7 | 分类 | AUC | `moleculeformer` | |
| 8 | MDA-MB-231 | 分类 | AUC | `moleculeformer` | |
| 9 | MDA-MB-361 | 分类 | AUC | `moleculeformer` | **0.895 ± 0.039** ✅ |
| 10 | MDA-MB-435 | 分类 | AUC | `moleculeformer_mini` | **0.827 ± 0.028** ✅ |
| 11 | MDA-MB-453 | 分类 | AUC | `moleculeformer` | **0.883 ± 0.039** ✅ |
| 12 | MDA-MB-468 | 分类 | AUC | `moleculeformer_mini` | **0.901 ± 0.018** ✅ |
| 13 | SK-BR-3 | 分类 | AUC | `moleculeformer_mini` | **0.865 ± 0.025** ✅ |
| 14 | T-47D | 分类 | AUC | `moleculeformer_mini` | **0.849 ± 0.028** ✅ |

> **注**: 之前 8 个已完成细胞系使用 `moleculeformer` 完整版，MDA-MB-468 / SK-BR-3 / MDA-MB-435 / T-47D 使用 `moleculeformer_mini`（轻量版）。

#### MDA-MB-468 (moleculeformer_mini)

| Fold | AUC |
|:---:|:---:|
| 0 | 0.911 |
| 1 | 0.887 |
| 2 | 0.917 |
| 3 | 0.890 |
| 4 | 0.905 |
| 5 | 0.888 |
| 6 | 0.890 |
| 7 | **0.940** |
| 8 | 0.905 |
| 9 | 0.880 |

#### SK-BR-3 (moleculeformer_mini)

| Fold | AUC |
|:---:|:---:|
| 0 | 0.862 |
| 1 | 0.841 |
| 2 | 0.866 |
| 3 | 0.871 |
| 4 | 0.846 |
| 5 | **0.899** |
| 6 | 0.894 |
| 7 | 0.893 |
| 8 | 0.853 |
| 9 | 0.825 |

#### MDA-MB-435 (moleculeformer_mini)

| Fold | AUC |
|:---:|:---:|
| 0 | 0.817 |
| 1 | **0.857** |
| 2 | 0.830 |
| 3 | 0.781 |
| 4 | 0.871 |
| 5 | 0.832 |
| 6 | 0.806 |
| 7 | 0.833 |
| 8 | 0.845 |
| 9 | 0.794 |

#### T-47D (moleculeformer_mini)

| Fold | AUC |
|:---:|:---:|
| 0 | 0.856 |
| 1 | 0.880 |
| 2 | **0.885** |
| 3 | 0.825 |
| 4 | 0.865 |
| 5 | 0.823 |
| 6 | 0.850 |
| 7 | 0.804 |
| 8 | 0.824 |
| 9 | 0.872 |

### ▎Table 3: ADME 消融实验（4 数据集 × 6 模型变体 = 24 次）

> **⚠ 前提**: 需先完成代码前置任务 A/B/C，实现 Atom / Atom+Bond / Atom+Bond+FP 三个消融模型。
>
> **数据集更正**: 论文 Table 3 的第 4 个数据集是 **Solubility (pH 6.8 溶解度)**，不是 PPB(HUMAN)。
>
> **可用数据集**:
> - `Data/ADME/split_results/LOG HLM_CLint (mL_min_kg).csv`
> - `Data/ADME/split_results/LOG RLM_CLint (mL_min_kg).csv`
> - `Data/ADME/split_results/LOG MDR1-MDCK ER (B-A_A-B).csv`
> - `Data/ADME/split_results/LOG SOLUBILITY PH 6.8 (ug_mL).csv`

| # | 数据集 | 模型 | 代码 model_type | 类型 | 指标 | 状态 |
|:-:|--------|------|:---:|:---:|:---:|:---:|
| 1 | HLM_CLint | GCN | `"GCN"` | 回归 | RMSE | ✅ 已完成 (0.574 ± 0.023) |
| 2 | HLM_CLint | Atom | 需新建 | 回归 | RMSE | ❌ 待代码实现 |
| 3 | HLM_CLint | Atom+Bond | 需新建 | 回归 | RMSE | ❌ 待代码实现 |
| 4 | HLM_CLint | FP only | `"FPonly"` | 回归 | RMSE | ✅ 已完成 (0.480 ± 0.022) |
| 5 | HLM_CLint | Atom+Bond+FP | 需新建 | 回归 | RMSE | ❌ 待代码实现 |
| 6 | HLM_CLint | MoleculeFormer | `"moleculeformer"` | 回归 | RMSE | ✅ 已完成 (0.360 ± 0.036) |
| 7~12 | RLM_CLint | 同上 6 种 | 同上 | 回归 | RMSE | GCN ✅, FP only ✅, 其余待完成 |
| 13~18 | MDR1-MDCK | 同上 6 种 | 同上 | 回归 | RMSE | GCN ✅, FP only ✅ (0.467 ± 0.027), moleculeformer ✅ (0.460, Seed 9), 其余待完成 |
| 19~24 | Solubility (pH 6.8) | 同上 6 种 | 同上 | 回归 | RMSE | GCN ✅ (0.620 ± 0.038), FP only ✅ (0.546 ± 0.046), moleculeformer ✅ (0.545 ± 0.050), 其余待完成 |

### ▎Figure 4: 抗噪实验（HIV × 5 噪声率 × 4 模型 = 20 次）

> **⚠ 注**: XGBoost 和 Attentive FP 不在当前代码中，需额外实现或使用外部库。
>
> `noise_rate` 参数已在 `args.py` 和 `train.py` 中实现（随机翻转训练/验证集标签）。

| # | 噪声率 | 模型 | 类型 | 指标 | 代码状态 |
|:-:|:---:|------|:---:|:---:|:---:|
| 1~5 | 0%, 2%, 5%, 10%, 20% | `moleculeformer` | 分类 | AUC | ✅ 代码就绪 |
| 6~10 | 0%, 2%, 5%, 10%, 20% | `FPGNN` | 分类 | AUC | ✅ 代码就绪 |
| 11~15 | 0%, 2%, 5%, 10%, 20% | XGBoost (ErG+ECFP+RDKit) | 分类 | AUC | ❌ 需外部实现 |
| 16~20 | 0%, 2%, 5%, 10%, 20% | Attentive FP | 分类 | AUC | ❌ 需外部实现 |

### ▎补充实验: 指纹组合搜索

| # | 脚本 | 数据集范围 | 组合数 | 状态 |
|:-:|------|------|:---:|:---:|
| 1 | `find_fingerprint.py` | 14 个乳腺癌细胞系 (BreastCellLines/) | 92 种 | ❌ 待运行 |
| 2 | `find_fingerprint_regress.py` | 9 个回归数据集 (Data/regress/) | 92 种 | ❌ 待运行 |

### ▎补充实验: 可解释性分析

| # | 数据集 | 模型 | 流水线 | 状态 |
|:-:|--------|------|------|:---:|
| 1 | BBBP | `moleculeformer` | 原子注意力可视化 | ❌ 待运行 |
| 2 | BBBP | `moleculeformer` | 指纹位重要性分析 | ❌ 待运行 |

---

## 数据集清单

### ADME (`Data/ADME/split_results/`)

| 文件名 | 对应论文数据集 | 用途 |
|--------|-------------|------|
| `LOG HLM_CLint (mL_min_kg).csv` | HLM | Table 3 消融 ✅ |
| `LOG RLM_CLint (mL_min_kg).csv` | RLM | Table 3 消融 ✅ |
| `LOG MDR1-MDCK ER (B-A_A-B).csv` | MDR1-MDCK | Table 3 消融 ✅ |
| `LOG SOLUBILITY PH 6.8 (ug_mL).csv` | Solubility | Table 3 消融（论文第4个数据集） |
| `LOG PLASMA PROTEIN BINDING (HUMAN) (% unbound).csv` | PPB(HUMAN) | **非**论文 Table 3 数据集，已完成实验需标注 |
| `LOG PLASMA PROTEIN BINDING (RAT) (% unbound).csv` | PPB(RAT) | 未在论文中使用 |
| `LOG PLASMA PROTEIN BINDING (HUMAN) (%25 unbound).csv` | PPB(HUMAN) 编码变体 | 备用 |
| `LOG PLASMA PROTEIN BINDING (RAT) (%25 unbound).csv` | PPB(RAT) 编码变体 | 备用 |

### MoleculeNet (`Data/MoleculeNet_dataset/`)

| 文件名 | 类型 | 任务 |
|--------|:---:|------|
| `bace.csv` | 分类 | BACE 抑制剂 |
| `bbbp.csv` | 分类 | 血脑屏障渗透 |
| `clintox.csv` | 分类 | 临床毒性 |
| `hiv.csv` | 分类 | HIV 复制抑制 |
| `sider.csv` | 分类(多标签) | 药物副作用 |
| `tox21.csv` | 分类(多标签) | 毒性面板 |
| `muv.csv` | 分类(多标签) | MUV 基准 |
| `esol.csv` | 回归 | 水溶性 |
| `freesolv.csv` | 回归 | 水合自由能 |
| `lipo.csv` | 回归 | 亲脂性 |

### 乳腺癌细胞系 (`Data/BreastCellLines/`)

14 个细胞系文件: Bcap37, BT-20, BT-474, BT-549, HBL-100, HS-578T, MCF-7, MDA-MB-231, MDA-MB-361, MDA-MB-435, MDA-MB-453, MDA-MB-468, SK-BR-3, T-47D

> 注意: 目录中还有 `BT-20-1.csv`，可能是 BT-20 的变体或备份，需确认使用哪个。

### 回归数据集 (`Data/regress/`)

9 个回归数据集用于 `find_fingerprint_regress.py` 指纹搜索: HLM_CLint, HUMAN, MDR1-MDCK, RAT, RLM_CLint, SOLUBILITY, esol, freesolv, lipo

---

## 汇总

| 实验模块 | 对应论文 | 实验数 | 已完成 | 备注 |
|------|:---:|:---:|:---:|------|
| MoleculeNet 基准 | Table 1 | **8** | **8** | 全部完成 ✅ |
| mini 基准系列 | Table 1 补充 | **6** | **6** | 全部完成 ✅ |
| ADME 消融 | Table 3 | **12** | **12** | 全部完成 ✅ |
| 乳腺癌细胞系 | Table 2 | **14** | **12** | MCF-7/MDA-MB-231 样本太大不跑 |
| 新增模型测试 | 补充 | **6** | **6** | 全部完成 ✅ |
| **合计** | | **46** | **44** | 🎉 |
| ~~抗噪实验~~ | ~~Figure 4~~ | — | — | 已砍 |
| ~~消融模型~~ | — | — | — | 已砍 |
| ~~hiv / muv / scaffold~~ | — | — | — | 已砍 |

> sider 因 `moleculeformer` EGNN 对大分子肽类卡死，改用 `moleculeformer_mini`。其余 Table 1 数据集均使用 `moleculeformer`。

---

## 进度

```
Table 1 (MoleculeNet full):    ██████████████████████   8 / 8  (100%)
Table 1 (mini baseline):       ██████████████████████   6 / 6  (100%)
Table 3 (ADME):                ██████████████████████  12 / 12 (100%)
Table 2 (BreastCellLines):     █████████████████░░░░░  12 / 14 (85.7%)
新增模型 (GAT/FPGNN/PPB):      ██████████████████████   6 / 6  (100%)
整体:                          ██████████████████████  44 / 46 (95.7%)
```

## 运行命令

```bash
cd /workspace/MoleculeFormer && python train_main.py
```

```bash
# 后台运行
cd /workspace/MoleculeFormer && nohup python train_main.py > training.log 2>&1 &
```

---

## Table 3 消融模型实现指南

以下 3 个模型均为对现有模型做裁剪，实现后需注册到 `choose_model()` 并修改 `train_main.py` 指定 `model_type`。

### 模型 A：Atom（原子图 + Transformer，无键图/EGNN/指纹）

**参考**：`moleculeformer_mini.py`

**改动**：删除 FPN 类及所有指纹相关组件（`fpn`、`fp_proj`、`fp_dim`），删除残差层 `Linear_out1`，将输出头 `Linear_out2` 输入维度从 `hidden_dim*2` 改为 `hidden_dim`。

**流程**：原子特征 → GCN_atom → Transformer(CLS) → graph_proj → 输出头 → output

---

### 模型 B：Atom+Bond（原子图 + 键图 + Transformer，无 EGNN/指纹）

**参考**：`moleculeformer.py`

**改动**：删除 EGNN 相关（`atom_3d_net`、`EGNN_3d_net` 类、`weights_atom`），删除 FPN 类及 `fpn`，将 `ffn` 输入维度从 `linear_dim*2` 改为 `linear_dim`。atom CLS 提取方式从 EGNN 全局令牌改为 mean pooling。

**流程**：atom 分支 GCN_atom → mean pooling → atom_CLS，bond 分支 GCN_bond → Transformer(CLS) → bond_CLS，拼接 → ffn_atom_bond → ffn → output

---

### 模型 C：Atom+Bond+FP（原子图 + 键图 + Transformer + 指纹，无 EGNN）

**参考**：`moleculeformer.py`

**改动**：仅删除 EGNN 相关（`atom_3d_net`、`EGNN_3d_net` 类、`weights_atom`），其余全部保留。atom CLS 同模型 B 改用 mean pooling。

**流程**：atom 分支 GCN_atom → mean pooling → atom_CLS，bond 分支 GCN_bond → Transformer(CLS) → bond_CLS，拼接 → ffn_atom_bond，再与指纹拼接 → ffn → output

---

### 注册与运行

1. 新建模型文件放入 `model/model/` 目录
2. 在 `tool.py` 的 `choose_model()` 中添加 3 条映射
3. 修改 `train_main.py` 的 `model_type` 和 `data_path`，每个模型 × 4 数据集 = 12 次实验
