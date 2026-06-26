#!/usr/bin/env python3
"""
实验34 分类器效果分析 —— 药物重定位（Drug Repositioning）
==========================================================
数据集: PREDICT drug repurposing dataset v2.0.1 (Réda, 2023)
基于 Clémence Réda 整理的药物-疾病关联与相似性数据，使用
逻辑回归、SVM、随机森林三种分类器预测药物-疾病关联，并通过
AUC 分析各分类器的预测效果。

数据集来源: https://zenodo.org/records/7983090

# python3 P34/experiment.py

"""

import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             average_precision_score, accuracy_score,
                             f1_score, matthews_corrcoef, confusion_matrix)
from sklearn.preprocessing import StandardScaler

# ============================================================
# 全局设置
# ============================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "PREDICT_dataset_v2.0.0")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

C = {
    "lr": "#2196F3",
    "svm": "#FF9800",
    "rf": "#4CAF50",
    "pos": "#E53935",
    "neg": "#90A4AE",
}

# ============================================================
# 第一部分: 数据加载
# ============================================================
print("=" * 60)
print("第一部分: 加载 PREDICT drug repurposing dataset v2.0.1")
print("=" * 60)

# 加载评分矩阵 (drug-disease associations)
ratings_raw = pd.read_csv(os.path.join(DATA_DIR, "ratings_mat.csv"), index_col=0)
ratings_raw = ratings_raw.dropna(how="all")
ratings_raw = ratings_raw.loc[ratings_raw.index.notna() & (ratings_raw.index != "")]
print(f"关联矩阵维度: {ratings_raw.shape[0]} 药物 × {ratings_raw.shape[1]} 疾病")
n_pos = int((ratings_raw.values == 1).sum())
n_neg = int((ratings_raw.values == -1).sum())
n_zero = int((ratings_raw.values == 0).sum())
print(f"正向关联: {n_pos}, 负向关联: {n_neg}, 未知: {n_zero}")

# 加载药物相似性 - 副作用相似性 (Jaccard)
se_df = pd.read_csv(os.path.join(DATA_DIR, "se_PREDICT_matrix.csv"), index_col=0)
se_drug_set = set(s.replace("se-", "", 1) for s in se_df.index)
print(f"\n副作用相似性矩阵: {se_df.shape}")

# 加载疾病相似性 - 语义相似性 (Resnik, HPO)
ds_df = pd.read_csv(os.path.join(DATA_DIR, "disease_semantic_PREDICT_matrix.csv"), index_col=0)
ds_dis_set = set(c.replace("disease_semantic-", "", 1) for c in ds_df.columns)
print(f"疾病语义相似性矩阵: {ds_df.shape}")

# 加载疾病相似性 - 表型相似性 (Jaccard, CREEDS)
dp_df = pd.read_csv(os.path.join(DATA_DIR, "disease_phenotype_PREDICT_matrix.csv"), index_col=0)
dp_row_clean = set()
for s in dp_df.index:
    raw = s.replace("disease_phenotype-", "", 1)
    # 有些行含多个ID，只保留单ID的行
    if len(raw.split()) == 1:
        dp_row_clean.add(raw)
print(f"疾病表型相似性矩阵: {dp_df.shape} (行: {len(dp_row_clean)} 干净ID)")

# 确定交集
r_drugs = set(ratings_raw.index)
common_drugs = sorted(r_drugs & se_drug_set)
print(f"\n共同药物 (ratings ∩ SE): {len(common_drugs)}")

r_diseases = set(ratings_raw.columns)
common_dis = sorted(r_diseases & ds_dis_set & dp_row_clean)
print(f"共同疾病 (ratings ∩ semantic ∩ phenotype): {len(common_dis)}")

n_drugs = len(common_drugs)
n_diseases = len(common_dis)
print(f"\n最终使用: {n_drugs} 药物 × {n_diseases} 疾病")

# 提取子矩阵
assoc_raw = ratings_raw.loc[common_drugs, common_dis].values.astype(np.int8)
print(f"子集关联数: 正向={int((assoc_raw==1).sum())}, 负向={int((assoc_raw==-1).sum())}")

# ============================================================
# 第二部分: 相似性矩阵对齐
# ============================================================
print("\n" + "=" * 60)
print("第二部分: 相似性矩阵对齐与组合")
print("=" * 60)

# 药物相似性: 对齐 SE 矩阵
se_idx_clean = [s.replace("se-", "", 1) for s in se_df.index]
drug_idx_map = {name: i for i, name in enumerate(se_idx_clean)}
drug_sim_se = np.zeros((n_drugs, n_drugs), dtype=np.float64)
se_vals = se_df.values
for i, d_i in enumerate(common_drugs):
    if d_i in drug_idx_map:
        si = drug_idx_map[d_i]
        for j, d_j in enumerate(common_drugs):
            if d_j in drug_idx_map:
                sj = drug_idx_map[d_j]
                drug_sim_se[i, j] = se_vals[si, sj]

print(f"药物副作用相似性: 均值={drug_sim_se.mean():.4f}, 非零率={np.count_nonzero(drug_sim_se)/drug_sim_se.size*100:.1f}%")

# 疾病相似性1: 语义相似性
ds_cols_clean = [c.replace("disease_semantic-", "", 1) for c in ds_df.columns]
dis_idx_map_ds = {name: i for i, name in enumerate(ds_cols_clean)}
disease_sim_semantic = np.zeros((n_diseases, n_diseases), dtype=np.float64)
ds_vals = ds_df.values
for i, d_i in enumerate(common_dis):
    if d_i in dis_idx_map_ds:
        si = dis_idx_map_ds[d_i]
        for j, d_j in enumerate(common_dis):
            if d_j in dis_idx_map_ds:
                sj = dis_idx_map_ds[d_j]
                disease_sim_semantic[i, j] = ds_vals[si, sj]

finite_mask = np.isfinite(disease_sim_semantic)
print(f"疾病语义相似性: 均值={disease_sim_semantic[finite_mask].mean():.4f}, 非零率={np.count_nonzero(disease_sim_semantic)/disease_sim_semantic.size*100:.1f}%, inf率={(~finite_mask).sum()/disease_sim_semantic.size*100:.1f}%")
max_finite_val = disease_sim_semantic[finite_mask].max() if finite_mask.any() else 10.0
disease_sim_semantic[~finite_mask] = max_finite_val
print(f"  已将 {(~finite_mask).sum()} 个 inf 值替换为 {max_finite_val:.4f}")

# 疾病相似性2: 表型相似性
dp_idx_clean = []
for s in dp_df.index:
    raw = s.replace("disease_phenotype-", "", 1)
    sp = raw.split()
    dp_idx_clean.append(sp[0] if len(sp) == 1 else None)

dis_idx_map_dp = {}
for i, name in enumerate(dp_idx_clean):
    if name is not None:
        dis_idx_map_dp[name] = i

disease_sim_phenotype = np.zeros((n_diseases, n_diseases), dtype=np.float64)
dp_vals = dp_df.values
for i, d_i in enumerate(common_dis):
    if d_i in dis_idx_map_dp:
        si = dis_idx_map_dp[d_i]
        row_i = dp_vals[si, :]
        # phenotype矩阵列需要映射
        for j, d_j in enumerate(common_dis):
            if d_j in dis_idx_map_dp:
                sj = dis_idx_map_dp[d_j]
                if sj < dp_vals.shape[1]:
                    disease_sim_phenotype[i, j] = row_i[sj]

print(f"疾病表型相似性: 均值={disease_sim_phenotype.mean():.4f}, 非零率={np.count_nonzero(disease_sim_phenotype)/disease_sim_phenotype.size*100:.1f}%")

# 组合相似性
drug_combined = drug_sim_se
disease_combined = np.maximum(disease_sim_semantic, disease_sim_phenotype)
print(f"\n组合药物相似性: 均值={drug_combined.mean():.4f}")
print(f"组合疾病相似性: 均值={disease_combined.mean():.4f}")

# ============================================================
# 第三部分: 可视化分析
# ============================================================
print("\n" + "=" * 60)
print("第三部分: 相似性数据可视化分析")
print("=" * 60)

# --- 药物相似性与疾病相似性 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# 药物相似性热力图 (采样)
rng = np.random.RandomState(42)
samp_drug = rng.choice(n_drugs, min(80, n_drugs), replace=False)
samp_drug = np.sort(samp_drug)
sub_drug = drug_combined[np.ix_(samp_drug, samp_drug)]
im0 = axes[0].imshow(sub_drug, cmap="YlOrRd", aspect="auto", interpolation="bilinear")
axes[0].set_title("Drug Side-Effect Similarity\n(Jaccard on SIDER)", fontweight="bold")
axes[0].set_xticks([]); axes[0].set_yticks([])
plt.colorbar(im0, ax=axes[0], fraction=0.046)

# 疾病语义相似性
samp_dis = rng.choice(n_diseases, min(60, n_diseases), replace=False)
samp_dis = np.sort(samp_dis)
sub_dsem = disease_sim_semantic[np.ix_(samp_dis, samp_dis)]
im1 = axes[1].imshow(sub_dsem, cmap="Blues", aspect="auto", interpolation="bilinear")
axes[1].set_title("Disease Semantic Similarity\n(Resnik, HPO)", fontweight="bold")
axes[1].set_xticks([]); axes[1].set_yticks([])
plt.colorbar(im1, ax=axes[1], fraction=0.046)

# 分布对比
ax = axes[2]
drug_vals = drug_combined[drug_combined > 0]
dis_sem_vals = disease_sim_semantic[disease_sim_semantic > 0]
dis_phe_vals = disease_sim_phenotype[disease_sim_phenotype > 0]
ax.hist(drug_vals, bins=50, alpha=0.5, color="#E53935", label="Drug SE similarity", density=True)
ax.hist(dis_sem_vals, bins=50, alpha=0.5, color="#1565C0", label="Disease semantic", density=True)
ax.hist(dis_phe_vals, bins=50, alpha=0.5, color="#00838F", label="Disease phenotype", density=True)
ax.set_xlabel("Similarity value"); ax.set_ylabel("Density")
ax.set_title("Similarity Distributions", fontweight="bold")
ax.legend(fontsize=8)
fig.suptitle("Similarity Matrices Overview", fontsize=14, y=1.01)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig1_similarities_overview.png"), dpi=300)
plt.close()
print("→ fig1_similarities_overview.png")

# --- 关联矩阵 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# 全貌二值图
sub_assoc = assoc_raw[:100, :80]
im = axes[0].imshow(sub_assoc, cmap="RdBu_r", aspect="auto", interpolation="nearest",
                     vmin=-1, vmax=1)
axes[0].set_xlabel("Disease index"); axes[0].set_ylabel("Drug index")
axes[0].set_title("Drug-Disease Association Matrix\n(partial, Red=Neg, Blue=Pos)", fontweight="bold")
plt.colorbar(im, ax=axes[0], fraction=0.046)

# 统计柱状图（对数坐标避免小类被压缩）
categories = ["Positive", "Negative", "Unknown"]
sizes = [n_pos, n_neg, n_zero]
colors_bar = ["#4CAF50", "#E53935", "#BDBDBD"]
bars = axes[1].bar(categories, sizes, color=colors_bar, edgecolor="black", linewidth=0.5)
axes[1].set_yscale("log")
axes[1].set_ylabel("Count (log scale)", fontweight="bold")
axes[1].set_title("Association Distribution (Full)", fontweight="bold")
for bar, val in zip(bars, sizes):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.1,
                f"{val:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")

fig.suptitle("Drug-Disease Association Overview", fontsize=14, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_association_overview.png"), dpi=300)
plt.close()
print("→ fig2_association_overview.png")

# ============================================================
# 第四部分: 特征抽取（留一法防泄漏）
# ============================================================
print("\n" + "=" * 60)
print("第四部分: 特征抽取（留一法防泄漏）")
print("=" * 60)


def extract_features(drug_sim, disease_sim, assoc_mat):
    n_d, n_di = assoc_mat.shape

    # 药物统计特征（排除自身对角线）
    drug_mean = np.zeros(n_d)
    drug_std = np.zeros(n_d)
    drug_median = np.zeros(n_d)
    drug_max_excl = np.zeros(n_d)
    for i in range(n_d):
        row = drug_sim[i, :]
        mask = np.ones(n_d, dtype=bool); mask[i] = False
        vals = row[mask]
        drug_mean[i] = vals.mean()
        drug_std[i] = vals.std()
        drug_median[i] = np.median(vals)
        drug_max_excl[i] = vals.max()

    # 疾病统计特征
    disease_mean = np.zeros(n_di)
    disease_std = np.zeros(n_di)
    disease_median = np.zeros(n_di)
    disease_max_excl = np.zeros(n_di)
    for j in range(n_di):
        row = disease_sim[j, :]
        mask = np.ones(n_di, dtype=bool); mask[j] = False
        vals = row[mask]
        disease_mean[j] = vals.mean()
        disease_std[j] = vals.std()
        disease_median[j] = np.median(vals)
        disease_max_excl[j] = vals.max()

    # 度
    drug_degree = (assoc_mat == 1).sum(axis=1)
    disease_degree = (assoc_mat == 1).sum(axis=0)

    # 已知关联索引（仅正向关联为"已知"）
    known_drugs_per_dis = [np.where(assoc_mat[:, jj] == 1)[0] for jj in range(n_di)]
    known_dis_per_drug = [np.where(assoc_mat[ii, :] == 1)[0] for ii in range(n_d)]

    total_pairs = n_d * n_di
    print(f"  抽取 {total_pairs} 个药物-疾病对的特征（留一法防泄漏）...")

    features = []
    labels = []

    for i in range(n_d):
        known_dis_i = known_dis_per_drug[i]
        for j in range(n_di):
            known_drugs_j = known_drugs_per_dis[j]

            # 药物侧：排除自身
            known_drugs_j_excl = known_drugs_j[known_drugs_j != i]
            if len(known_drugs_j_excl) > 0:
                drug_max_to_known = drug_sim[i, known_drugs_j_excl].max()
                drug_mean_to_known = drug_sim[i, known_drugs_j_excl].mean()
            else:
                drug_max_to_known = 0.0
                drug_mean_to_known = 0.0

            # 疾病侧：排除自身
            known_dis_i_excl = known_dis_i[known_dis_i != j]
            if len(known_dis_i_excl) > 0:
                dis_max_to_known = disease_sim[j, known_dis_i_excl].max()
                dis_mean_to_known = disease_sim[j, known_dis_i_excl].mean()
            else:
                dis_max_to_known = 0.0
                dis_mean_to_known = 0.0

            # Top-K 近邻
            if len(known_drugs_j_excl) >= 3:
                topk = min(5, len(known_drugs_j_excl))
                top_sims = np.sort(drug_sim[i, known_drugs_j_excl])[-topk:]
                drug_topk_mean = top_sims.mean()
                drug_topk_max = top_sims.max()
            elif len(known_drugs_j_excl) > 0:
                drug_topk_mean = drug_sim[i, known_drugs_j_excl].mean()
                drug_topk_max = drug_sim[i, known_drugs_j_excl].max()
            else:
                drug_topk_mean = 0.0
                drug_topk_max = 0.0

            feat = [
                drug_mean[i], drug_std[i], drug_max_excl[i], drug_median[i],
                disease_mean[j], disease_std[j], disease_max_excl[j], disease_median[j],
                drug_max_to_known, drug_mean_to_known,
                dis_max_to_known, dis_mean_to_known,
                drug_topk_mean, drug_topk_max,
                np.log1p(drug_degree[i]), np.log1p(disease_degree[j]),
            ]
            features.append(feat)
            labels.append(int(assoc_mat[i, j]))

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


X, y_all = extract_features(drug_combined, disease_combined, assoc_raw)
feature_names = [
    "drug_sim_mean", "drug_sim_std", "drug_sim_max", "drug_sim_median",
    "disease_sim_mean", "disease_sim_std", "disease_sim_max", "disease_sim_median",
    "drug_max_to_known", "drug_mean_to_known",
    "disease_max_to_known", "disease_mean_to_known",
    "drug_topk_mean", "drug_topk_max",
    "log1p_drug_degree", "log1p_disease_degree",
]
print(f"特征矩阵: {X.shape}, 标签: {y_all.shape}")

# ============================================================
# 第五部分: 预处理与训练
# ============================================================
print("\n" + "=" * 60)
print("第五部分: 分类器训练与评估")
print("=" * 60)

# 二分类: 已知关联 (1) vs 其余 (0 和 -1)
# 注意: -1 (负向关联) 表示临床失败或毒性，单独处理
y_binary = (y_all == 1).astype(np.int32)
n_pos_sample = y_binary.sum()
n_neg_sample = (1 - y_binary).sum()
print(f"二分类: 正样本={n_pos_sample}, 负样本={n_neg_sample}, 比例=1:{n_neg_sample/n_pos_sample:.1f}")

# 分层采样：保留所有正样本 + 负样本中混合 0 和 -1
pos_idx = np.where(y_binary == 1)[0]
neg_idx_0 = np.where((y_all == 0) & (y_binary == 0))[0]
neg_idx_m1 = np.where(y_all == -1)[0]
print(f"  其中 0 标签: {len(neg_idx_0)}, -1 标签: {len(neg_idx_m1)}")

# 采样：保留所有 -1 + 采样部分 0
neg_ratio = 4
n_neg_needed = len(pos_idx) * neg_ratio
# 优先使用 -1 标签，不够用 0 标签补
rng = np.random.RandomState(42)
if len(neg_idx_m1) >= n_neg_needed:
    neg_sampled = rng.choice(neg_idx_m1, n_neg_needed, replace=False)
else:
    neg_sampled = neg_idx_m1.copy()
    remaining = n_neg_needed - len(neg_idx_m1)
    neg_sampled = np.concatenate([neg_sampled, rng.choice(neg_idx_0, remaining, replace=False)])

selected = np.concatenate([pos_idx, neg_sampled])
rng.shuffle(selected)
X_sel = X[selected]
y_sel = y_binary[selected]
print(f"采样后: {X_sel.shape[0]} 样本, 正:{y_sel.sum()}, 负:{(1-y_sel).sum()}, 比例=1:{len(neg_sampled)/len(pos_idx):.1f}")

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel)

# 模型定义
models = {
    "Logistic Regression": LogisticRegression(
        C=1.0, solver="liblinear", max_iter=2000, random_state=42
    ),
    "SVM": SVC(
        kernel="rbf", C=1.0, gamma="scale",
        probability=True, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
}

# 5 折交叉验证
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

for name, model in models.items():
    print(f"\n训练 {name} ...")
    scores = cross_validate(
        model, X_scaled, y_sel, cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "average_precision": "average_precision",
        },
        return_train_score=False, n_jobs=-1, verbose=0,
    )
    cv_results[name] = scores
    print(f"  Accuracy:           {scores['test_accuracy'].mean():.4f} ± {scores['test_accuracy'].std():.4f}")
    print(f"  F1-score:           {scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}")
    print(f"  ROC AUC:            {scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}")
    print(f"  Average Precision:  {scores['test_average_precision'].mean():.4f} ± {scores['test_average_precision'].std():.4f}")

# 独立测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_sel, test_size=0.2, random_state=42, stratify=y_sel
)

roc_data = {}
pr_data = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc_val = auc(fpr, tpr)
    roc_data[name] = (fpr, tpr, roc_auc_val)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    ap_val = average_precision_score(y_test, y_prob)
    pr_data[name] = (recall, precision, ap_val)

    print(f"\n{name} 测试集评估:")
    print(f"  AUC: {roc_auc_val:.4f}")
    print(f"  AP:  {ap_val:.4f}")
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1: {f1_score(y_test, y_pred):.4f}")
    print(f"  MCC: {matthews_corrcoef(y_test, y_pred):.4f}")

# ============================================================
# 第六部分: 可视化
# ============================================================
print("\n" + "=" * 60)
print("第六部分: 结果可视化")
print("=" * 60)

# --- ROC 曲线 ---
fig, ax = plt.subplots(figsize=(8, 7))
colors_roc = {"Logistic Regression": C["lr"], "SVM": C["svm"], "Random Forest": C["rf"]}
linestyles = {"Logistic Regression": "-", "SVM": "--", "Random Forest": "-."}
for name, (fpr, tpr, roc_val) in roc_data.items():
    ax.plot(fpr, tpr, color=colors_roc[name], lw=2.5, linestyle=linestyles[name],
            label=f"{name} (AUC = {roc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Random (AUC = 0.5000)")
ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("False Positive Rate", fontweight="bold")
ax.set_ylabel("True Positive Rate", fontweight="bold")
ax.set_title("ROC Curves", fontweight="bold", fontsize=14)
ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle=":")

# 放大子图
ax_inset = ax.inset_axes([0.45, 0.45, 0.5, 0.5])
for name, (fpr, tpr, _) in roc_data.items():
    ax_inset.plot(fpr, tpr, color=colors_roc[name], lw=2, linestyle=linestyles[name])
ax_inset.set_xlim([-0.01, 0.25]); ax_inset.set_ylim([0.75, 1.01])
ax_inset.set_title("Zoom: low FPR", fontsize=8)
ax_inset.grid(True, alpha=0.3, linestyle=":")
fig.savefig(os.path.join(RESULTS_DIR, "fig3_roc_curves.png"), dpi=300)
plt.close()
print("→ fig3_roc_curves.png")

# --- PR 曲线 ---
fig, ax = plt.subplots(figsize=(8, 7))
for name, (recall, precision, ap_val) in pr_data.items():
    ax.plot(recall, precision, color=colors_roc[name], lw=2.5,
            linestyle=linestyles[name],
            label=f"{name} (AP = {ap_val:.4f})")
ax.set_xlim([-0.02, 1.02]); ax.set_ylim([-0.02, 1.02])
ax.set_xlabel("Recall", fontweight="bold")
ax.set_ylabel("Precision", fontweight="bold")
ax.set_title("Precision-Recall Curves", fontweight="bold", fontsize=14)
ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle=":")
fig.savefig(os.path.join(RESULTS_DIR, "fig4_pr_curves.png"), dpi=300)
plt.close()
print("→ fig4_pr_curves.png")

# --- CV指标对比 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
metric_names = ["test_accuracy", "test_f1", "test_roc_auc", "test_average_precision"]
metric_labels = ["Accuracy", "F1-score", "ROC AUC", "Avg Precision"]
bar_colors = [C["lr"], C["svm"], C["rf"]]
model_names_list = list(models.keys())

for ax_idx, model_name in enumerate(model_names_list):
    ax = axes[ax_idx]
    scores = cv_results[model_name]
    means = [scores[m].mean() for m in metric_names]
    stds = [scores[m].std() for m in metric_names]
    bars = ax.bar(metric_labels, means, color=bar_colors[ax_idx], alpha=0.85,
                  edgecolor="black", linewidth=0.5)
    ax.errorbar(metric_labels, means, yerr=stds, fmt="none", ecolor="black",
                capsize=5, linewidth=1)
    ax.set_ylim([0.3, 1.0])
    ax.set_title(model_name, fontweight="bold", fontsize=13)
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
fig.suptitle("Cross-Validation Performance Comparison", fontsize=15, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_cv_metrics.png"), dpi=300)
plt.close()
print("→ fig5_cv_metrics.png")

# --- AUC 对比 ---
fig, ax = plt.subplots(figsize=(8, 5))
names_short = ["Logistic\nRegression", "SVM", "Random\nForest"]
auc_vals = [roc_data[n][2] for n in models.keys()]
ap_vals = [pr_data[n][2] for n in models.keys()]
x_pos = np.arange(len(names_short))
bars1 = ax.bar(x_pos - 0.15, auc_vals, 0.28, color="#37474F", label="ROC AUC",
               edgecolor="black", linewidth=0.5)
bars2 = ax.bar(x_pos + 0.15, ap_vals, 0.28, color="#00ACC1", label="Avg Precision",
               edgecolor="black", linewidth=0.5)
for bar, val in zip(bars1, auc_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
for bar, val in zip(bars2, ap_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_xticks(x_pos); ax.set_xticklabels(names_short, fontsize=11)
ax.set_ylabel("Score", fontweight="bold")
ax.set_ylim([0, 1.05])
ax.set_title("AUC & AP Summary", fontweight="bold", fontsize=14)
ax.legend(loc="lower right", fontsize=11)
ax.grid(axis="y", alpha=0.3, linestyle=":")
fig.savefig(os.path.join(RESULTS_DIR, "fig6_auc_summary.png"), dpi=300)
plt.close()
print("→ fig6_auc_summary.png")

# --- CV 稳定性 ---
fig, ax = plt.subplots(figsize=(10, 6))
for name in model_names_list:
    fold_aucs = cv_results[name]["test_roc_auc"]
    ax.plot(range(1, 6), fold_aucs, marker="o", markersize=8, lw=2,
            color=colors_roc[name], linestyle=linestyles[name], label=name)
    ax.fill_between(range(1, 6),
                    fold_aucs - cv_results[name]["test_roc_auc"].std(),
                    fold_aucs + cv_results[name]["test_roc_auc"].std(),
                    alpha=0.15, color=colors_roc[name])
ax.set_xlabel("CV Fold", fontweight="bold")
ax.set_ylabel("ROC AUC", fontweight="bold")
ax.set_title("AUC Stability Across CV Folds", fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, linestyle=":")
ax.set_xticks(range(1, 6))
fig.savefig(os.path.join(RESULTS_DIR, "fig7_cv_stability.png"), dpi=300)
plt.close()
print("→ fig7_cv_stability.png")

# --- 混淆矩阵 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for idx, (name, model) in enumerate(models.items()):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    ax = axes[idx]
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred. Neg", "Pred. Pos"])
    ax.set_yticklabels(["True Neg", "True Pos"])
    ax.set_title(name, fontweight="bold", fontsize=13)
    for i in range(2):
        for j in range(2):
            text_color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=22, fontweight="bold", color=text_color)
plt.suptitle("Confusion Matrices on Test Set", fontsize=15, y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig8_confusion_matrices.png"), dpi=300)
plt.close()
print("→ fig8_confusion_matrices.png")

# --- 特征重要性（随机森林） ---
rf_model = models["Random Forest"]
rf_model.fit(X_train, y_train)
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 7))
colors_feat = ["#E53935" if "drug" in feature_names[i] else "#1565C0" for i in indices]
ax.barh(range(len(indices)), importances[indices], color=[colors_feat[i] for i in range(len(indices))],
        edgecolor="black", linewidth=0.3)
ax.set_yticks(range(len(indices)))
ax.set_yticklabels([feature_names[i] for i in indices])
ax.invert_yaxis()
ax.set_xlabel("Feature Importance", fontweight="bold")
ax.set_title("Random Forest Feature Importance", fontweight="bold", fontsize=14)
ax.grid(axis="x", alpha=0.3, linestyle=":")
fig.savefig(os.path.join(RESULTS_DIR, "fig9_feature_importance.png"), dpi=300)
plt.close()
print("→ fig9_feature_importance.png")

# ============================================================
# 第七部分: 保存结果
# ============================================================
print("\n" + "=" * 60)
print("第七部分: 保存评估汇总")
print("=" * 60)

summary_rows = []
for name in model_names_list:
    scores = cv_results[name]
    row = {
        "Classifier": name,
        "Accuracy_mean": scores["test_accuracy"].mean(),
        "Accuracy_std": scores["test_accuracy"].std(),
        "F1_mean": scores["test_f1"].mean(),
        "F1_std": scores["test_f1"].std(),
        "ROC_AUC_mean": scores["test_roc_auc"].mean(),
        "ROC_AUC_std": scores["test_roc_auc"].std(),
        "AP_mean": scores["test_average_precision"].mean(),
        "AP_std": scores["test_average_precision"].std(),
        "Test_AUC": roc_data[name][2],
        "Test_AP": pr_data[name][2],
    }
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(RESULTS_DIR, "evaluation_summary.csv"), index=False)
print(summary_df.round(4).to_string())
print(f"\n→ evaluation_summary.csv")

print("\n" + "=" * 60)
print("实验完成！所有结果已保存到 results/ 目录。")
print("数据集: PREDICT drug repurposing dataset v2.0.1")
print(f"规模: {n_drugs} 药物 × {n_diseases} 疾病")
print("=" * 60)
