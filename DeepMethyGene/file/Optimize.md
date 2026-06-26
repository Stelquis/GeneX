# DeepMethyGene 优化方案（重整理版）

## 1. 文档目标

本文重新从三类材料出发，整理适合本项目的优化路线：

1. **原论文要解决的真实问题**：用 DNA methylation 预测 gene expression；输入长度可变；长程调控重要；任务最终要落在每个基因的回归预测上。
2. **当前仓库的实际实现约束**：逐基因训练、样本量有限、当前主干是自适应 `1D CNN + ResNet`。
3. **重新搜集的原始文献**：围绕甲基化建模、长程调控建模、可变长度输入、注意力、图模型和高效序列建模的代表工作。

因此，本文的核心目标是回答：

> 针对 DeepMethyGene 论文真正要解决的问题，哪些优化方向最值得做，优先级应该如何排？

---

## 2. 论文任务与当前实现，真正约束了什么

### 2.1 原论文的任务本质

DeepMethyGene 的任务不是通用分类，也不是大样本统一建模，而是：

- 对每个基因，利用其邻域内的 CpG 甲基化值预测该基因的表达值；
- 不同基因附近 CpG 数量不同，输入长度天然可变；
- 甲基化与表达的关系是非线性的，并且受空间位置影响；
- 远离 TSS 的位点也可能对表达有作用。

原论文的结果还强调了两件事：

- DeepMethyGene 相比 geneEXPLORE 的优势，在 **CpG 数量较少** 的基因上更明显；
- DeepMethyGene 的优势，在 **CpG 与 TSS 平均距离更近** 的基因上更明显。

这说明模型性能不仅取决于“甲基化值”，还取决于：

- 位点数量分布；
- 相对 TSS 的空间结构；
- 局部与远端信号如何被组织和聚合。

### 2.2 当前仓库实现，实际上在做什么

当前主模型在 `DeepMethyGene/Model/DeepMethyGene.py:116` 定义，结构大致是：

- 自适应通道数的 `Conv1d`
- 两个 `ResidualBlock`
- `flatten`
- 两层全连接回归头

训练方式是：

- 每个基因独立训练一个模型；
- 每个模型做 5 折交叉验证；
- 保存该基因的最佳 fold 结果。

当前实现的关键代码约束包括：

- 交叉验证函数接收的是一个已实例化模型对象，并在 fold 内直接复用，见 `DeepMethyGene/Model/DeepMethyGene.py:150`、`DeepMethyGene/Model/DeepMethyGene.py:166`；
- 输入张量是单通道 `M-value` 序列，没有显式加入位置信息；
- CpG 窗口筛选使用 `gene_start - 1e7` 到 `gene_end + 1e7`，见 `DeepMethyGene/Model/DeepMethyGene.py:300`、`DeepMethyGene/Model/DeepMethyGene.py:303`；
- 卷积输出直接 `flatten -> fc`，参数量会随 CpG 数上升而明显膨胀，见 `DeepMethyGene/Model/DeepMethyGene.py:127`、`DeepMethyGene/Model/DeepMethyGene.py:144`。

### 2.3 这意味着什么

从任务和实现一起看，这个项目的核心约束并不是“模型不够新”，而是下面 5 个更本质的问题：

1. **变长输入问题**：不同基因 CpG 数量差异很大；
2. **空间语义缺失问题**：当前模型几乎看不到显式的 TSS 距离、上下游方向和局部密度；
3. **长程交互问题**：远近 CpG 的组合关系目前主要靠浅层 CNN 隐式捕捉；
4. **小样本高维问题**：逐基因训练意味着每个基因的样本数很有限，过拟合风险高；
5. **可解释性问题**：生物学项目不仅要分数，还要说明重要 CpG / 重要区域。

所以，优化路线应该围绕这 5 个问题展开，而不是围绕“热门模型清单”展开。

---

## 3. 重新搜集的材料，分别提供了什么证据

下面按“它解决了什么问题”来组织材料，而不是按模型家族罗列。

### 3.1 甲基化本身是复杂结构，不只是一个数值向量

#### 3.1.1 DeepCpG

`DeepCpG` 证明了 DNA methylation 建模可以同时利用：

- 邻近 CpG 状态；
- 局部序列或上下文特征；
- 深度模型自动学习出的非线性依赖。

对本项目的启发是：

- 甲基化位点不应只作为独立数值输入；
- “邻域上下文”对预测很重要；
- 位置和局部上下文特征值得显式建模。

#### 3.1.2 MethylNet / MethylSPWNet / MethylCapsNet

这类工作表明，DNA methylation 深度学习不仅可以做 prediction，还可以通过：

- 分组结构；
- biologically-informed aggregation；
- 压缩表征；

提升可解释性与泛化能力。

对本项目的启发是：

- CpG 不一定要全部平铺进一个长向量；
- 可以尝试按区域、功能注释或距离分段聚合；
- biologically structured pooling 可能比简单 `flatten` 更适合当前任务。

#### 3.1.3 CpG Transformer

`CpG Transformer` 虽然主要面向单细胞甲基化插补，但它说明两件事：

- 甲基化位点之间确实存在可被注意力机制捕捉的依赖；
- 可变长度、稀疏甲基化结构可以被 token 化建模。

对本项目的启发是：

- 注意力机制在甲基化域并非空想；
- 但它更适合作为“关系建模工具”，不应脱离具体任务直接照搬。

### 3.2 长程调控是真问题，而且不一定非得靠标准 Transformer 解

#### 3.2.1 geneEXPLORE / Methyl-TWAS

`geneEXPLORE` 和 `Methyl-TWAS` 一类工作共同强调：

- 长距离 DNA methylation 对 gene expression prediction 很重要；
- 只看 promoter 近端往往不够；
- cis / long-range 信号需要合理筛选和聚合。

这恰好是 DeepMethyGene 论文的出发点之一。

对本项目的启发是：

- 远端位点是必须认真处理的，不是可有可无；
- 但如何组织这些远端位点，比单纯扩大窗口更重要。

#### 3.2.2 Dilated Convolutions for Modeling Long-Distance Genomic Dependencies

这类工作说明：

- 在基因组任务中，**扩张卷积 / 多尺度卷积** 可以有效扩大感受野；
- 建模长距离依赖，不一定非要标准自注意力；
- 对长序列场景，卷积路线往往更省算力、更稳定。

对本项目的启发非常直接：

- 如果问题是“远端 CpG 影响表达，但标准 CNN 感受野不够”，第一反应不一定是换 Transformer；
- 完全可以先尝试 **多尺度 CNN / TCN / dilated residual blocks**。

#### 3.2.3 Enformer

`Enformer` 是长程调控建模的代表工作，证明：

- 远距离 regulatory interactions 对 gene expression prediction 很关键；
- 分层编码和更长上下文窗口确实有价值。

但 Enformer 也提醒我们：

- 长程依赖建模能提高上限；
- 但大模型的成功依赖大规模数据、长序列训练和高度工程化实现；
- 不能直接把它的架构等同于当前项目的最优选择。

对本项目的启发是：

- “要建模长程关系”这个方向是对的；
- 但不代表必须复制大规模 sequence foundation model 路线。

### 3.3 注意力机制在调控预测里有价值，但更大的价值常常是可解释性

#### 3.3.1 AttentiveChrome

`AttentiveChrome` 在调控预测任务中展示了：

- 注意力机制可以帮助模型聚焦更重要的区域；
- 注意力不仅提高性能，也提高解释性。

对本项目的启发是：

- 即便不采用完整 Transformer，attention pooling 或层级注意力也值得尝试；
- 对生物学报告来说，可解释性收益可能和分数收益一样重要。

#### 3.3.2 Chromoformer

`Chromoformer` 说明在基因表达调控建模中：

- Transformer 更适合建模复杂的、跨区域的调控依赖；
- 但它通常需要更明确的输入结构设计，而不是把原始特征直接堆进去。

对本项目的启发是：

- Transformer 真正有价值的地方，是表达“不同区域如何共同作用”；
- 如果输入设计还是单一 `M-value` 序列，Transformer 的优势会被大幅削弱。

### 3.4 图模型更适合表达“非均匀关系”，是很值得保留的支线

#### 3.4.1 GraphReg

`GraphReg` 用 graph attention 把调控元素之间的相互作用显式建模，说明：

- 基因调控关系不一定最适合被当成一条平坦序列；
- 显式关系图可以比隐式序列邻接更贴合生物学结构。

#### 3.4.2 GC-MERGE

`GC-MERGE` 表明：

- 图卷积模型可以将局部表观遗传特征与远端调控结构结合；
- 在 gene expression 任务上，可解释性与预测性可以同时提升。

对本项目的共同启发是：

- 如果后续想显式表示“哪些 CpG 与哪些 CpG / 哪些区域共同作用”，图模型是强备选；
- 但它更适合作为中期研究支线，而非第一版落地方案。

### 3.5 通用架构文献带来的，不是“直接套用”，而是设计原则

#### 3.5.1 SE / ECA 这类轻量注意力

`Squeeze-and-Excitation Networks` 一类工作说明：

- 轻量重标定机制可以在不显著增加复杂度的前提下提升特征选择能力；
- 对小样本场景尤其友好。

对本项目的启发是：

- 如果只是想让 CNN 更会“挑通道”，SE/ECA 比完整 Transformer 更稳、更省；
- 这是一个低风险增强点。

#### 3.5.2 Set Transformer

`Set Transformer` 的价值是：

- 可变长度输入；
- 元素间关系建模；
- permutation-invariant 聚合。

对本项目的启发是：

- 如果我们最终认为“CpG 更像一个带属性的集合，而非严格序列”，Set Transformer 比标准序列 Transformer 更贴题。

#### 3.5.3 FT-Transformer / 表格深度学习文献

这类工作最重要的提醒不是“attention 一定更强”，而是：

- 特征工程、归纳偏置和参数效率同样重要；
- 对结构化数据，简单模型常常是强基线；
- attention 只有在 token 设计合理时才会真正发挥作用。

对本项目的启发是：

- 当前最先该补的是输入表示，而不是先把 backbone 换成最复杂的架构。

#### 3.5.4 Performer

`Performer` 这类高效注意力的意义在于：

- 当 CpG 序列很长时，标准 self-attention 的二次复杂度会很快变成瓶颈；
- 如果后续确实需要 Transformer 路线，优先应考虑高效注意力版本。

---

## 4. 从这些材料中提炼出的优化原则

结合原论文、当前实现和重新搜集到的文献，我认为本项目优化时应坚持 6 条原则。

### 4.1 先解决输入表示问题，再谈更强 backbone

如果输入仍然只是单通道 `M-value` 序列，那么不管换成 Transformer、图模型还是别的结构，很多关键生物语义都没有被显式提供给模型。

**优先补的特征**应包括：

- `relative_distance_to_TSS`
- `upstream/downstream`
- `local_CpG_density`
- `promoter_proximal / distal`
- 若数据可得，再加 `CpG island / shore / shelf` 等区域标签

### 4.2 先处理评估可信度，再处理模型创新

至少要优先核对：

- fold 是否独立初始化；
- 当前 `±10 Mb` 窗口是否与论文一致；
- CpG 是否按基因组坐标显式排序；
- 是否存在样本对齐、泄漏或不一致问题。

否则优化后的增益可能建立在不稳定基线上。

### 4.3 小样本逐基因训练，不适合盲目上大模型

当前范式决定了：

- 大参数模型很容易过拟合；
- 比起“更深更大”，更重要的是更强归纳偏置和更合理聚合；
- 参数效率、正则化、共享结构设计，比“模型名气”更重要。

### 4.4 长程依赖建模很重要，但实现方式有多条路线

这件事不应该被简化成“要不要 Transformer”。

可行路线至少有：

- 多尺度 / 扩张卷积；
- attention pooling；
- 浅层 Transformer hybrid；
- set-based aggregation；
- graph-based relation modeling。

### 4.5 可解释性要纳入模型设计目标

对于本任务，解释“哪些 CpG 更关键、哪些区域贡献更大”，本身就是高价值产出。

因此，优先考虑能自然导出：

- attention weights；
- region importance；
- distance-wise contribution；
- CpG group contribution；

的结构。

### 4.6 优化应分短期、中期、长期，不要一步到位

因为当前仓库已经完整复现论文结果，所以优化最合理的方式是：

- 先做低风险、强可验证的改动；
- 再做中等复杂度、研究增量高的结构升级；
- 最后再考虑范式级别的重构。

---

## 5. 适合本项目的优化路线

下面按“是否值得优先做”来排序，而不是按“听起来是否先进”来排序。

### 5.1 路线 A：先修正和增强输入表示

#### 要做什么

- 明确窗口与论文是否一致；
- 按基因组坐标显式排序 CpG；
- 为每个 CpG 构造位置和区域特征；
- 将输入从 `1 channel` 扩展为 `multi-feature tokens`。

#### 为什么优先级最高

因为这是所有后续模型的共同基础。

如果这一步不做：

- Transformer 看不到真正关键的空间语义；
- 图模型的节点特征仍然贫弱；
- CNN 依然只能在“匿名数值序列”上工作。

#### 结论

**这是必须优先做的 Phase 0 / Phase 1。**

---

### 5.2 路线 B：多尺度 CNN / TCN / 扩张卷积

#### 适合解决什么问题

- 长程依赖不够；
- 标准 CNN 感受野太短；
- 但又不希望直接上复杂 Transformer。

#### 推荐结构

- 多分支卷积核，如 `k = 3 / 7 / 15`；
- dilated residual blocks；
- TCN 风格堆叠；
- 最后接全局池化或 attention pooling，而非直接 flatten。

#### 优点

- 与当前基线连续性最好；
- 工程实现最稳；
- 对长序列更省显存；
- 对小样本场景更友好。

#### 风险

- 对任意两远端 CpG 的显式交互能力仍然有限；
- 需要靠分层设计弥补全局关系表达能力。

#### 结论

**这是最推荐的短期主线。**

---

### 5.3 路线 C：CNN + Attention Pooling / 层级注意力

#### 适合解决什么问题

- 当前 `flatten -> fc` 参数量太大；
- 模型不会主动聚焦关键 CpG 子集；
- 需要更强可解释性。

#### 推荐结构

- 保留 CNN stem；
- 用 attention pooling 替代直接 flatten；
- 可进一步做两级聚合：`CpG -> local region -> gene`。

#### 优点

- 改动小；
- 性价比高；
- 自然产生解释性信号；
- 通常比直接换主干更容易得到稳定收益。

#### 风险

- 对真正复杂的跨区域关系建模仍可能不够。

#### 结论

**这是最适合和路线 B 组合的短期增强。**

---

### 5.4 路线 D：位置感知的轻量 Transformer Hybrid

#### 适合解决什么问题

- 需要显式建模远近位点的组合效应；
- 仅靠多尺度卷积仍不够；
- 想在保持可实现性的同时引入更强关系建模。

#### 推荐结构

```text
CpG multi-feature tokens
  -> linear / conv embedding
  -> shallow CNN stem
  -> 1~2 Transformer encoder layers
  -> attention pooling
  -> MLP regressor
```

#### 关键前提

这个路线成立的前提不是“Transformer 很强”，而是：

- token 设计合理；
- 层数浅；
- 正则充分；
- 参数规模克制。

#### 优点

- 能比纯 CNN 更直接表达长程依赖；
- 保留局部模式建模能力；
- 有研究增量，适合作为论文改进主线。

#### 风险

- 如果直接套标准 Transformer，容易过拟合；
- 如果不加入位置和区域特征，收益可能很有限；
- 高密度 CpG 基因上训练成本会增加。

#### 结论

**这是最推荐的中期主线，不是第一步，但很适合作为最终主改进模型。**

---

### 5.5 路线 E：Set / Grouped aggregation 路线

#### 适合解决什么问题

- 输入长度变化大；
- 顺序关系不一定比区域分组更重要；
- 想用 biologically meaningful groups 做聚合。

#### 推荐思路

- 按距离段或区域类型分组 CpG；
- 每组内部编码，再做跨组聚合；
- 或直接采用 Set Transformer / permutation-invariant pooling。

#### 优点

- 很适合变长输入；
- 与 MethylSPWNet / MethylCapsNet 的生物分组思想相呼应；
- 可解释性强。

#### 风险

- 如果组划分不合理，可能损失精细顺序信息；
- 对“跨组远端交互”仍需额外建模。

#### 结论

**这是一个很有生物信息学味道的备选主线。**

---

### 5.6 路线 F：图结构建模

#### 适合解决什么问题

- 需要显式表示非局部、非均匀的位点关系；
- 想把距离、共甲基化或功能区域相似性直接编码成边。

#### 推荐思路

- 节点 = CpG；
- 边 = 距离邻近 / 同功能区域 / 共变关系；
- 模型 = GCN / GAT / GraphReg 风格关系建模。

#### 优点

- 结构表达能力强；
- 很适合中期研究拓展；
- 如果图构得好，可解释性很强。

#### 风险

- 图构建规则本身就是一个研究问题；
- 工程复杂度高；
- 当前仓库若直接切换，会引入过多变量。

#### 结论

**这是高研究价值但高复杂度的中长期支线。**

---

### 5.7 路线 G：共享编码器 / 预训练 / foundation-style 路线

#### 适合解决什么问题

- 逐基因小样本限制太强；
- 希望提升跨癌种泛化；
- 想做真正更长期的模型升级。

#### 推荐思路

- 不再每个基因完全独立训练；
- 先在多基因、多癌种样本上学习共享编码器；
- 再做 gene-specific fine-tuning 或 task head。

#### 可选任务

- masked methylation modeling；
- region-level contrastive learning；
- multi-task learning（多个基因共享 backbone）。

#### 优点

- 可能从根本上改善小样本问题；
- 更符合“现代大模型 / foundation model”趋势。

#### 风险

- 需要重构数据组织方式；
- 与当前论文复现范式差别最大；
- 不适合作为第一轮优化。

#### 结论

**这是长期方向，不建议作为当前版本的首选。**

---

## 6. 综合判断：我们应该怎么排优先级

### 6.1 最不推荐

- 直接把当前模型整体换成“标准大 Transformer”；
- 在输入表示不变的情况下盲目上注意力；
- 不先核对基线实现细节，就直接比较优化结果。

### 6.2 最推荐的短期路线

**路线 A + B + C 组合**：

1. 修正并增强输入表示；
2. 用多尺度 / 扩张卷积补长程感受野；
3. 用 attention pooling 替代 `flatten + fc`。

为什么这是最优先：

- 与论文任务强相关；
- 与当前实现最兼容；
- 风险最低；
- 结果最容易解释；
- 更适合作为改进基线。

### 6.3 最推荐的中期主模型

**路线 A + D 组合**，也就是：

`position-aware tokens + shallow CNN stem + lightweight Transformer + attention pooling`

这条路线的定位不是“为了上 Transformer”，而是：

- 在短期路线验证有效后，进一步补强跨区域关系建模；
- 作为最终论文改进模型，更有研究增量。

### 6.4 最值得保留的研究支线

- `路线 E`：set / grouped aggregation
- `路线 F`：graph-based relation modeling
- `路线 G`：shared encoder / pretraining

它们都很有价值，但不该抢占第一轮优化的主线位置。

---

## 7. 建议的实验路线图

### Phase 0：基线校正

先确认：

- fold 独立初始化；
- 窗口大小与论文一致；
- CpG 排序显式化；
- 样本对齐与评估协议固定化。

### Phase 1：表示与聚合改造

对比：

1. Baseline
2. `+ position features`
3. `+ attention pooling`
4. `+ position features + attention pooling`

### Phase 2：多尺度卷积路线

对比：

1. Baseline
2. multi-scale CNN
3. dilated CNN / TCN
4. multi-scale CNN + attention pooling

### Phase 3：轻量 Transformer Hybrid

对比：

1. Phase 2 best
2. `+ 1-layer Transformer`
3. `+ 2-layer Transformer`
4. `+ efficient attention`（如 Performer）

### Phase 4：结构化关系模型

对比：

1. grouped aggregation / set model
2. graph model
3. cross-gene shared encoder

---

## 8. 建议报告的指标与分析

不要只报告 mean `R²`，至少还应报告：

- median `R²`
- 不同 CpG 密度分组的 `R²`
- 不同 TSS 距离分组的 `R²`
- 与 baseline 的配对统计检验
- 参数量、训练时间、显存占用
- 重要 CpG / 重要区域的解释性结果

尤其建议补两类分析：

1. **模型在低密度 / 高密度 CpG 基因上的差异表现**；
2. **模型在近 TSS / 远 TSS 基因上的差异表现**。

因为这两点正是原论文结论最明确的生物学切入点。

---

## 9. 最终建议

基于这轮重新搜集的材料，我对本项目的最终判断是：

1. **优化必须从论文的真实瓶颈出发**：变长输入、空间语义、长程交互、小样本过拟合、可解释性。
2. **短期最优主线**不是 Transformer，而是：`更好的输入表示 + 多尺度卷积 + 更合理的聚合方式`。
3. **中期最有研究增量的主线**是：`position-aware lightweight Transformer hybrid`。
4. **图模型和共享编码器**非常值得保留，但更适合第二阶段以后。
5. **如果不先修正基线实现与评估细节，后续所有优化结论都会打折扣**。

一句话概括：

> 这个项目真正需要的，不是“追新模型”，而是围绕甲基化位点的空间组织、远近协同关系和小样本约束，选择最匹配的问题导向建模方案。

---

## 10. 参考材料与链接

### 10.1 原论文与直接相关工作

1. DeepMethyGene: a deep-learning model to predict gene expression using DNA methylations  
   https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-025-06115-2

2. Modeling Gene Expression from DNA Methylation in Cis and in Trans with geneEXPLORER  
   https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1769-1

3. Methyl-TWAS: methylome-assisted transcriptome-wide association study to reveal functional mechanisms in Alzheimer's disease  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC8817374/

### 10.2 甲基化建模与表征学习

4. DeepCpG: accurate prediction of single-cell DNA methylation states using deep learning  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC5387360/

5. MethylNet: an automated and modular deep learning approach for DNA methylation analysis  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC7188898/

6. MethylSPWNet and MethylCapsNet: biologically motivated feature extraction for DNA methylation data  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC9941554/

7. CpG Transformer for imputation of single-cell methylomes  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC8756163/

### 10.3 长程调控与基因表达建模

8. Dilated Convolutions for Modeling Long-Distance Genomic Dependencies  
   https://arxiv.org/abs/1710.01278

9. Effective gene expression prediction from sequence by integrating long-range interactions  
   https://www.nature.com/articles/s41592-021-01252-x

10. Attend and Predict: Understanding Gene Regulation by Selective Attention on Chromatin  
    https://arxiv.org/abs/1708.00339

11. Learning the histone codes with large genomic windows and three-dimensional chromatin interactions using transformer  
    https://www.nature.com/articles/s41467-023-36745-6

12. Chromatin interaction–aware gene regulatory modeling with graph attention networks  
    https://pmc.ncbi.nlm.nih.gov/articles/PMC9104700/

13. GC-MERGE: graph convolutional model for predicting gene expression from epigenetic data  
    https://pmc.ncbi.nlm.nih.gov/articles/PMC9044231/

### 10.4 通用建模方法

14. Attention Is All You Need  
    https://arxiv.org/abs/1706.03762

15. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks  
    https://arxiv.org/abs/1810.00825

16. Revisiting Deep Learning Models for Tabular Data  
    https://arxiv.org/abs/2106.11959

17. Rethinking Attention with Performers  
    https://arxiv.org/abs/2009.14794

18. Squeeze-and-Excitation Networks  
    https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html
