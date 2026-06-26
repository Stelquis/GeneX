#!/usr/bin/env python3
# Fig 3 & 4 分析脚本 — DeepMethyGene 论文复现
# Fig 3: 基因 ±1Mb 窗口内 CpG 探针数量 vs 预测 R²
# Fig 4: 甲基化位点与 TSS 的平均距离 vs 预测 R²
# 读取 data/outputs/phase1_table1/ 中各模型结果，输出到 data/outputs/phase2_analysis/
#
# 用法:
#   原始: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 analysis_figures.py BRCA
#   PLUS: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 analysis_figures.py BRCA PLUS

import pandas as pd
import numpy as np
import json
from tqdm import tqdm
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

CANCER = sys.argv[1] if len(sys.argv) > 1 else "BRCA"


def resolve_gene_list_path(value):
    if not value:
        return os.environ.get("GENE_LIST_PATH", "../data/gene_list.csv")
    value = str(value).strip()
    if value.upper() == "PLUS":
        return "../data/gene_list_PLUS.csv"
    return value


GENE_LIST_PATH = resolve_gene_list_path(sys.argv[2] if len(sys.argv) > 2 else None)
DATA_DIR = f"../data/Cancer_Data/{CANCER}"
OUTPUT_BASE = "../data/outputs/phase2_analysis"
TABLE1_DIR = "../data/outputs/phase1_table1"

# ── 创建输出目录 ──
fig3_dir = f"{OUTPUT_BASE}/fig3_cpg_count"
fig4_dir = f"{OUTPUT_BASE}/fig4_tss_distance"
os.makedirs(fig3_dir, exist_ok=True)
os.makedirs(fig4_dir, exist_ok=True)

print(f"Analysis: CANCER={CANCER}")
print(f"Reading from: {TABLE1_DIR}/")
print(f"Writing to:   {OUTPUT_BASE}/")
print(f"Gene list:    {GENE_LIST_PATH}")

# ── 加载数据 ──
BRCA_meth_range = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth_range.csv")
promoter_range = pd.read_csv("../data/hg19_promoter.txt", sep="\t")
gene_list = pd.read_csv(GENE_LIST_PATH)

# ── 加载各模型结果 (新 outputs 路径) ──
results = {}
model_sources = {
    "DeepMethyGene": f"{TABLE1_DIR}/DeepMethyGene/predictions.tsv",
    "SVM": f"{TABLE1_DIR}/SVM/predictions.tsv",
    "RandomForest": f"{TABLE1_DIR}/RandomForest/predictions.tsv",
    "NoConvLayer": f"{TABLE1_DIR}/NoConvLayer/predictions.tsv",
    "geneEXPLORE": f"{TABLE1_DIR}/geneEXPLORE/predictions.tsv",
}

for model_name, path in model_sources.items():
    try:
        df = pd.read_csv(path, sep="\t")
        if "gene_id" in df.columns and "mean_r2" in df.columns:
            results[model_name] = df.set_index("gene_id")["mean_r2"]
            print(f"  {model_name}: {len(df)} genes loaded")
        else:
            print(f"  [WARN] {model_name}: unexpected columns {list(df.columns)}")
    except FileNotFoundError:
        print(f"  [WARN] {model_name}: file not found ({path}), skipping")

if not results:
    print("ERROR: No model results found. Run Phase 1 experiments first.")
    sys.exit(1)

# ── 逐基因分析 ──
rows = []
for gene in tqdm(gene_list["x"], desc="分析基因"):
    gene_info = promoter_range.loc[promoter_range["gene name"] == gene]
    if len(gene_info) != 1:
        continue

    chr_id = gene_info["chrID"].iloc[0]
    tss = int(gene_info["start"].iloc[0]) if gene_info["strand"].iloc[0] == "+" else int(gene_info["end"].iloc[0])

    chr_probes = BRCA_meth_range.loc[BRCA_meth_range["seqnames"] == chr_id]
    cpg_in_window = {}
    cpg_distances = []

    for ii in range(len(chr_probes)):
        pos = int(chr_probes.iloc[ii, 2])
        dist = abs(pos - tss)
        if dist <= 1e6:
            probe_name = chr_probes.iloc[ii, 6]
            cpg_in_window[probe_name] = dist
            cpg_distances.append(dist)

    row = {
        "gene": gene,
        "chromosome": chr_id,
        "tss": tss,
        "cpg_count_1mb": len(cpg_in_window),
        "cpg_mean_dist_to_tss": np.mean(cpg_distances) if cpg_distances else np.nan,
        "cpg_median_dist_to_tss": np.median(cpg_distances) if cpg_distances else np.nan,
    }

    for model_name in results:
        if gene in results[model_name].index:
            row[model_name] = results[model_name][gene]

    rows.append(row)

df = pd.DataFrame(rows)
print(f"\nAnalyzed {len(df)} genes")
print(f"Columns: {list(df.columns)}")

# ── Fig 3: CpG 数量 vs R² ──
print("\n=== Fig 3: CpG 数量 vs R² ===")
fig3_stats = {}

# 各模型与 cpg_count 的相关性
fig3_correlations = []
for col in results.keys():
    valid = df[[col, "cpg_count_1mb"]].dropna()
    if len(valid) > 0:
        corr = valid["cpg_count_1mb"].corr(valid[col])
        print(f"  Corr(cpg_count_1mb, {col}) = {corr:.4f}  (n={len(valid)})")
        fig3_correlations.append({"model": col, "correlation": round(corr, 4), "n": int(len(valid))})

fig3_stats["correlations"] = fig3_correlations

# DeepMethyGene vs geneEXPLORE 差异分析
if "DeepMethyGene" in df.columns and "geneEXPLORE" in df.columns:
    valid = df[["DeepMethyGene", "geneEXPLORE", "cpg_count_1mb"]].dropna()
    valid = valid.copy()
    valid["diff"] = valid["DeepMethyGene"] - valid["geneEXPLORE"]
    corr_diff = valid["cpg_count_1mb"].corr(valid["diff"])
    n_better = (valid["diff"] > 0).sum()
    n_worse = (valid["diff"] < 0).sum()
    print(f"  Corr(cpg_count_1mb, DMG-genEXP diff) = {corr_diff:.4f}  (n={len(valid)})")
    print(f"  DMG > geneEXPLORE: {n_better} genes, DMG < geneEXPLORE: {n_worse} genes")
    fig3_stats["dmg_vs_genesplore"] = {
        "corr_cpg_count_vs_diff": round(corr_diff, 4),
        "n_DMG_better": int(n_better),
        "n_genEXP_better": int(n_worse),
        "n_total": int(len(valid)),
    }

# 保存 Fig 3 数据
df[["gene", "cpg_count_1mb"] + [m for m in results.keys() if m in df.columns]].to_csv(
    f"{fig3_dir}/cpg_vs_r2.tsv", sep="\t", index=False
)
with open(f"{fig3_dir}/stats.json", 'w') as f:
    json.dump(fig3_stats, f, indent=2, ensure_ascii=False)
print(f"  Saved: {fig3_dir}/cpg_vs_r2.tsv + stats.json")

# ── Fig 4: TSS 距离 vs R² ──
print("\n=== Fig 4: TSS 距离 vs R² ===")
fig4_stats = {}

fig4_correlations = []
for col in results.keys():
    valid = df[[col, "cpg_mean_dist_to_tss"]].dropna()
    if len(valid) > 0:
        corr = valid["cpg_mean_dist_to_tss"].corr(valid[col])
        print(f"  Corr(cpg_mean_dist_to_tss, {col}) = {corr:.4f}  (n={len(valid)})")
        fig4_correlations.append({"model": col, "correlation": round(corr, 4), "n": int(len(valid))})

fig4_stats["correlations"] = fig4_correlations

if "DeepMethyGene" in df.columns and "geneEXPLORE" in df.columns:
    valid = df[["DeepMethyGene", "geneEXPLORE", "cpg_mean_dist_to_tss"]].dropna()
    valid = valid.copy()
    valid["diff"] = valid["DeepMethyGene"] - valid["geneEXPLORE"]
    corr_diff = valid["cpg_mean_dist_to_tss"].corr(valid["diff"])
    n_better = (valid["diff"] > 0).sum()
    n_worse = (valid["diff"] < 0).sum()
    print(f"  Corr(cpg_mean_dist_to_tss, DMG-genEXP diff) = {corr_diff:.4f}  (n={len(valid)})")
    print(f"  DMG > geneEXPLORE: {n_better} genes, DMG < geneEXPLORE: {n_worse} genes")
    fig4_stats["dmg_vs_genesplore"] = {
        "corr_tss_dist_vs_diff": round(corr_diff, 4),
        "n_DMG_better": int(n_better),
        "n_genEXP_better": int(n_worse),
        "n_total": int(len(valid)),
    }

df[["gene", "cpg_mean_dist_to_tss", "cpg_median_dist_to_tss"] + [m for m in results.keys() if m in df.columns]].to_csv(
    f"{fig4_dir}/tss_distance_vs_r2.tsv", sep="\t", index=False
)
with open(f"{fig4_dir}/stats.json", 'w') as f:
    json.dump(fig4_stats, f, indent=2, ensure_ascii=False)
print(f"  Saved: {fig4_dir}/tss_distance_vs_r2.tsv + stats.json")

# ═══════════════════════════════════════════════════════════════
# ── 绘图: Fig 3 & Fig 4 (箱线图) ──
# ── 论文色板匹配: seaborn tab10 ──
# ═══════════════════════════════════════════════════════════════
print("\n=== Generating figures ===")

from matplotlib.patches import Patch

has_both = "DeepMethyGene" in df.columns and "geneEXPLORE" in df.columns

# ── 论文精确配色 (seaborn tab10) ──
BLUE   = "#1f77b4"   # DMG > gE / Group1
ORANGE = "#ff7f0e"   # Group2
GREEN  = "#2ca02c"   # Group3
RED    = "#d62728"   # DMG < gE / Group4

# ── 公共: compare 值及分组 ──
if has_both:
    has_both_both = df["DeepMethyGene"].notna() & df["geneEXPLORE"].notna()
    cmp_df = df.loc[has_both_both].copy()
    cmp_df["compare"] = cmp_df["DeepMethyGene"] - cmp_df["geneEXPLORE"]

    def compare_group(v):
        if v <= 0:
            return "Group1"
        elif v <= 0.1:
            return "Group2"
        elif v <= 0.2:
            return "Group3"
        else:
            return "Group4"

    cmp_df["group"] = cmp_df["compare"].apply(compare_group)
    group_order = ["Group1", "Group2", "Group3", "Group4"]
    group_colors = [BLUE, ORANGE, GREEN, RED]
    group_labels = ["≤0", "0–0.1", "0.1–0.2", ">0.2"]

    def mannwhitney_p_str(a, b):
        """Mann-Whitney U 双尾 P 值，返回显著性标注字符串"""
        try:
            _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        except ValueError:
            return "ns"
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        else:
            return "ns"


# ═══════════════════════════════════════════════════════════════
# Fig 3A: CpG Number 的 DMG>gE vs DMG<gE 二组箱线图
# ═══════════════════════════════════════════════════════════════
if has_both:
    fig, ax = plt.subplots(figsize=(7, 5.5))

    better = cmp_df.loc[cmp_df["compare"] > 0, "cpg_count_1mb"].dropna()
    worse  = cmp_df.loc[cmp_df["compare"] < 0, "cpg_count_1mb"].dropna()

    box_data = [better.values, worse.values]
    n_better, n_worse = len(better), len(worse)

    if n_better >= 3 and n_worse >= 3:
        # 正常双组箱线图
        bp = ax.boxplot(box_data, positions=[0, 1], widths=0.5,
                         patch_artist=True,
                         boxprops=dict(edgecolor="black"),
                         capprops=dict(color="black"),
                         whiskerprops=dict(color="black"),
                         medianprops=dict(color="white", linewidth=2),
                         flierprops=dict(marker=".", markersize=3, alpha=0.4))
        bp["boxes"][0].set_facecolor(BLUE)
        bp["boxes"][1].set_facecolor(RED)

        _, p_mw = stats.mannwhitneyu(better, worse, alternative="two-sided")
        p_str = f"{p_mw:.3e}" if p_mw < 0.001 else f"{p_mw:.3f}"
        y_max = max(better.max(), worse.max())
        y_line = y_max * 1.05
        ax.plot([0, 0, 1, 1], [y_max * 1.02, y_line, y_line, y_max * 1.02],
                lw=1.0, color="black")
        ax.text(0.5, y_line, f"P = {p_str}", ha="center", va="bottom", fontsize=11)
        xlim = 2
    elif n_better >= 3:
        # 只有 DMG>gE 组有数据
        bp = ax.boxplot([better.values], positions=[0], widths=0.4,
                         patch_artist=True,
                         boxprops=dict(facecolor=BLUE, alpha=0.7, edgecolor="black"),
                         capprops=dict(color="black"),
                         whiskerprops=dict(color="black"),
                         medianprops=dict(color="white", linewidth=2),
                         flierprops=dict(marker=".", markersize=3, alpha=0.4))
        ax.text(0, better.max() * 1.03, "All genes DMG > gE",
                ha="center", fontsize=10, color="gray", fontstyle="italic")
        xlim = 1
    else:
        bp = ax.boxplot([worse.values], positions=[0], widths=0.4,
                         patch_artist=True,
                         boxprops=dict(facecolor=RED, alpha=0.7, edgecolor="black"),
                         capprops=dict(color="black"),
                         whiskerprops=dict(color="black"),
                         medianprops=dict(color="white", linewidth=2),
                         flierprops=dict(marker=".", markersize=3, alpha=0.4))
        ax.text(0, worse.max() * 1.03, "All genes DMG < gE",
                ha="center", fontsize=10, color="gray", fontstyle="italic")
        xlim = 1

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"DMG > gE\n(n={n_better})",
                         f"DMG < gE\n(n={n_worse})"], fontsize=10)
    ax.set_xlim(-0.5, xlim - 0.5)
    ax.set_ylabel("CPG Numbers (×10³)", fontsize=12)
    ax.set_title("Fig 3A: CpG count by prediction group", fontsize=13, fontweight="bold")
    ax.set_ylim(bottom=0)
    from matplotlib.ticker import FixedLocator, FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e3:.0f}"))

    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig3a_path = f"{fig3_dir}/fig3a_cpg_vs_r2.png"
    fig.savefig(fig3a_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig3a_path}")
else:
    print("  [SKIP] Fig 3A: need both DeepMethyGene & geneEXPLORE")


# ═══════════════════════════════════════════════════════════════
# Fig 3B: CpG Number 按 compare 四组箱线图 + 组间显著性
# ═══════════════════════════════════════════════════════════════
if has_both:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    box_data = []
    n_per = []
    for g in group_order:
        vals = cmp_df.loc[cmp_df["group"] == g, "cpg_count_1mb"].dropna().values
        box_data.append(vals)
        n_per.append(len(vals))

    # 过滤掉空组，避免 boxplot 报错
    valid_indices = [i for i, v in enumerate(box_data) if len(v) >= 3]
    positions_valid = np.array(valid_indices)
    box_data_valid = [box_data[i] for i in valid_indices]
    active_groups = [i for i in range(4) if n_per[i] > 0]

    bp = ax.boxplot(box_data_valid, positions=positions_valid, widths=0.5,
                     patch_artist=True,
                     boxprops=dict(edgecolor="black"),
                     capprops=dict(color="black"),
                     whiskerprops=dict(color="black"),
                     medianprops=dict(color="white", linewidth=2),
                     flierprops=dict(marker=".", markersize=3, alpha=0.4))
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor(group_colors[valid_indices[idx]])

    # 组间显著性 (仅有效组)
    sig_pairs = []
    for a in range(len(valid_indices)):
        for b in range(a+1, len(valid_indices)):
            ia, ib = valid_indices[a], valid_indices[b]
            p = mannwhitney_p_str(box_data_valid[a], box_data_valid[b])
            if p != "ns":
                sig_pairs.append((positions_valid[a], positions_valid[b], p))

    if sig_pairs:
        y_max_data = max(v.max() for v in box_data_valid)
        y_offsets = np.linspace(y_max_data * 1.02, y_max_data * 1.25, len(sig_pairs) + 1)
        for idx, (i, j, p_str) in enumerate(sig_pairs):
            y = y_offsets[idx]
            ax.plot([i, i, j, j], [y_max_data, y, y, y_max_data],
                    lw=0.8, color="gray")
            ax.text((i + j) / 2, y, p_str, ha="center", fontsize=9)

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(group_labels, n_per)], fontsize=9)
    ax.set_xlabel("compare = R²(DeepMethyGene) − R²(geneEXPLORE)", fontsize=11)
    ax.set_ylabel("CPG Numbers (×10³)", fontsize=12)
    ax.set_title("Fig 3B: CpG count by performance difference group", fontsize=13, fontweight="bold")
    ax.set_ylim(bottom=0)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1e3:.0f}"))

    legend_patches = [Patch(facecolor=c, label=lbl) for c, lbl in zip(group_colors, group_labels)]
    ax.legend(handles=legend_patches, fontsize=9, loc="upper right", title="compare")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig3b_path = f"{fig3_dir}/fig3b_cpg_diff.png"
    fig.savefig(fig3b_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig3b_path}")
else:
    print("  [SKIP] Fig 3B: need both DeepMethyGene & geneEXPLORE")


# ═══════════════════════════════════════════════════════════════
# Fig 4A: TSS 平均距离的 DMG>gE vs DMG<gE 二组箱线图
# ═══════════════════════════════════════════════════════════════
if has_both:
    fig, ax = plt.subplots(figsize=(7, 5.5))

    better_d = cmp_df.loc[cmp_df["compare"] > 0, "cpg_mean_dist_to_tss"].dropna()
    worse_d  = cmp_df.loc[cmp_df["compare"] < 0, "cpg_mean_dist_to_tss"].dropna()
    n_better_d, n_worse_d = len(better_d), len(worse_d)

    if n_better_d >= 3 and n_worse_d >= 3:
        box_data_d = [better_d.values, worse_d.values]
        bp = ax.boxplot(box_data_d, positions=[0, 1], widths=0.5,
                         patch_artist=True,
                         boxprops=dict(edgecolor="black"),
                         capprops=dict(color="black"),
                         whiskerprops=dict(color="black"),
                         medianprops=dict(color="white", linewidth=2),
                         flierprops=dict(marker=".", markersize=3, alpha=0.4))
        bp["boxes"][0].set_facecolor(BLUE)
        bp["boxes"][1].set_facecolor(RED)

        _, p_mw4 = stats.mannwhitneyu(better_d, worse_d, alternative="two-sided")
        p_str4 = f"{p_mw4:.3e}" if p_mw4 < 0.001 else f"{p_mw4:.3f}"
        y_max4 = max(better_d.max(), worse_d.max())
        y_line4 = y_max4 * 1.05
        ax.plot([0, 0, 1, 1], [y_max4 * 1.02, y_line4, y_line4, y_max4 * 1.02],
                lw=1.0, color="black")
        ax.text(0.5, y_line4, f"P = {p_str4}", ha="center", va="bottom", fontsize=11)
        xlim4 = 2
        y_bot = min(better_d.min(), worse_d.min()) * 0.98
    elif n_better_d >= 3:
        ax.boxplot([better_d.values], positions=[0], widths=0.4,
                    patch_artist=True,
                    boxprops=dict(facecolor=BLUE, alpha=0.7, edgecolor="black"),
                    capprops=dict(color="black"), whiskerprops=dict(color="black"),
                    medianprops=dict(color="white", linewidth=2),
                    flierprops=dict(marker=".", markersize=3, alpha=0.4))
        ax.text(0, better_d.max() * 1.03, "All genes DMG > gE",
                ha="center", fontsize=10, color="gray", fontstyle="italic")
        xlim4 = 1
        y_bot = better_d.min() * 0.98
    else:
        ax.boxplot([worse_d.values], positions=[0], widths=0.4,
                    patch_artist=True,
                    boxprops=dict(facecolor=RED, alpha=0.7, edgecolor="black"),
                    capprops=dict(color="black"), whiskerprops=dict(color="black"),
                    medianprops=dict(color="white", linewidth=2),
                    flierprops=dict(marker=".", markersize=3, alpha=0.4))
        ax.text(0, worse_d.max() * 1.03, "All genes DMG < gE",
                ha="center", fontsize=10, color="gray", fontstyle="italic")
        xlim4 = 1
        y_bot = worse_d.min() * 0.98

    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"DMG > gE\n(n={n_better_d})",
                         f"DMG < gE\n(n={n_worse_d})"], fontsize=10)
    ax.set_xlim(-0.5, xlim4 - 0.5)
    ax.set_ylabel("Average Distance", fontsize=12)
    ax.set_title("Fig 4A: TSS distance by prediction group", fontsize=13, fontweight="bold")
    ax.set_ylim(bottom=y_bot)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig4a_path = f"{fig4_dir}/fig4a_tss_vs_r2.png"
    fig.savefig(fig4a_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig4a_path}")
else:
    print("  [SKIP] Fig 4A: need both DeepMethyGene & geneEXPLORE")


# ═══════════════════════════════════════════════════════════════
# Fig 4B: TSS 平均距离按 compare 四组箱线图 + 组间显著性
# ═══════════════════════════════════════════════════════════════
if has_both:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    box_data_d4 = []
    n_per_d4 = []
    for g in group_order:
        vals = cmp_df.loc[cmp_df["group"] == g, "cpg_mean_dist_to_tss"].dropna().values
        box_data_d4.append(vals)
        n_per_d4.append(len(vals))

    valid_indices_d4 = [i for i, v in enumerate(box_data_d4) if len(v) >= 3]
    positions_valid_d4 = np.array(valid_indices_d4)
    box_data_valid_d4 = [box_data_d4[i] for i in valid_indices_d4]

    bp = ax.boxplot(box_data_valid_d4, positions=positions_valid_d4, widths=0.5,
                     patch_artist=True,
                     boxprops=dict(edgecolor="black"),
                     capprops=dict(color="black"),
                     whiskerprops=dict(color="black"),
                     medianprops=dict(color="white", linewidth=2),
                     flierprops=dict(marker=".", markersize=3, alpha=0.4))
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor(group_colors[valid_indices_d4[idx]])

    sig_pairs_d4 = []
    for a in range(len(valid_indices_d4)):
        for b in range(a+1, len(valid_indices_d4)):
            ia, ib = valid_indices_d4[a], valid_indices_d4[b]
            p = mannwhitney_p_str(box_data_valid_d4[a], box_data_valid_d4[b])
            if p != "ns":
                sig_pairs_d4.append((positions_valid_d4[a], positions_valid_d4[b], p))

    if sig_pairs_d4 and box_data_valid_d4:
        y_max_d4 = max(v.max() for v in box_data_valid_d4)
        y_offsets_d4 = np.linspace(y_max_d4 * 1.02, y_max_d4 * 1.25, len(sig_pairs_d4) + 1)
        for idx, (i, j, p_str) in enumerate(sig_pairs_d4):
            y = y_offsets_d4[idx]
            ax.plot([i, i, j, j], [y_max_d4, y, y, y_max_d4],
                    lw=0.8, color="gray")
            ax.text((i + j) / 2, y, p_str, ha="center", fontsize=9)

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(group_labels, n_per_d4)], fontsize=9)
    ax.set_xlabel("compare = R²(DeepMethyGene) − R²(geneEXPLORE)", fontsize=11)
    ax.set_ylabel("Average Distance", fontsize=12)
    ax.set_title("Fig 4B: TSS distance by performance difference group", fontsize=13, fontweight="bold")
    y_bot_d4 = min(v.min() for v in box_data_valid_d4) * 0.98 if box_data_valid_d4 else 0
    ax.set_ylim(bottom=y_bot_d4)

    ax.legend(handles=legend_patches, fontsize=9, loc="upper right", title="compare")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig4b_path = f"{fig4_dir}/fig4b_tss_diff.png"
    fig.savefig(fig4b_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {fig4b_path}")
else:
    print("  [SKIP] Fig 4B: need both DeepMethyGene & geneEXPLORE")

print(f"\nDone. All analysis outputs in {OUTPUT_BASE}/")
