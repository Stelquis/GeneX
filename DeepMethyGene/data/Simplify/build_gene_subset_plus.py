#!/usr/bin/env python3
"""构建数据集使用的代表性基因子集 (v2 优化版)。

完整运行命令:
    cd /workspace/DeepMethyGene/data/Simplify && /opt/venv/bin/python3 build_gene_subset_plus.py --cancer BRCA
    cd /workspace/DeepMethyGene/data/Simplify && /opt/venv/bin/python3 build_gene_subset_plus.py --cancer LUAD
    cd /workspace/DeepMethyGene/data/Simplify && /opt/venv/bin/python3 build_gene_subset_plus.py --cancer COAD
    cd /workspace/DeepMethyGene/data/Simplify && /opt/venv/bin/python3 build_gene_subset_plus.py --cancer GBM


输出文件:
    - data/gene_list_PLUS.csv
    - data/Simplify/selected_genes_PLUS.tsv
    - data/Simplify/excluded_genes_PLUS.tsv
    - data/Simplify/gene_profile_PLUS.tsv
    - data/Simplify/selection_report_PLUS.json

v2 优化要点 (相比 v1):
    1. 目标子集规模 300~600 (原 120~180), 更接近论文推荐的 300-500
    2. 主分层新增 10Mb CpG 数量维度 — 模型实际使用 10Mb 窗口构造输入特征
    3. 新增架构复杂度分层 — 基于模型自适应通道分配阈值 (input_size//10, //20)
    4. 更细的分层粒度: CpG 计数 5 桶, 表达波动 4 桶
    5. 尾部基因补充比例升至 5% (原 2%), 新增 10Mb TSS 距离极端值
    6. 主分层组合: cpg10_bucket × cpg1_bucket × dist1_bucket (原: cpg1 × dist1)

论文依据:
    - Fig 3: 1Mb CpG 数量影响预测性能, 低密度时 DeepMethyGene 优势更显著
    - Fig 4: TSS 平均距离影响预测性能, 近距离时 DeepMethyGene 优势更显著
    - 模型架构: out_channels_conv1 = max(1, min(64, input_size//10))
      out_channels_conv2 = max(1, min(32, input_size//20))
      其中 input_size = 10Mb 窗口内 CpG 数量, 这直接影响模型容量
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SIMPLIFY_DIR = DATA_DIR / "Simplify"

DEFAULT_FRACTION = 0.03
DEFAULT_SEED = 42
DEFAULT_MIN_CPG_10MB = 20
DEFAULT_TAIL_FRAC = 0.05


@dataclass
class GeneProfile:
    gene_id: str
    chromosome: str
    strand: str
    promoter_start: int
    promoter_end: int
    tss: int
    promoter_match_count: int
    expression_match_count: int
    cpg_count_1mb: int
    cpg_count_10mb: int
    mean_tss_distance_1mb: float
    median_tss_distance_1mb: float
    p90_tss_distance_1mb: float
    mean_tss_distance_10mb: float
    median_tss_distance_10mb: float
    p90_tss_distance_10mb: float
    expression_mean: float
    expression_std: float
    expression_iqr: float
    expression_cv: float
    usable_for_training: bool
    exclusion_reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建代表性基因子集")
    parser.add_argument("--cancer", default="BRCA", help="癌种名称，例如 BRCA、COAD、GBM、LUAD；默认 BRCA")
    parser.add_argument("--min-total", type=int, default=300, help="入选基因数下限")
    parser.add_argument("--max-total", type=int, default=600, help="入选基因数上限")
    return parser.parse_args()


def ensure_output_dir() -> None:
    SIMPLIFY_DIR.mkdir(parents=True, exist_ok=True)


def load_gene_list() -> List[str]:
    gene_list_path = DATA_DIR / "gene_list.csv"
    df = pd.read_csv(gene_list_path)
    if "x" not in df.columns:
        raise ValueError(f"gene_list.csv is missing column 'x': {gene_list_path}")
    return df["x"].astype(str).tolist()


def load_promoter_table() -> pd.DataFrame:
    promoter_path = DATA_DIR / "hg19_promoter.txt"
    promoter = pd.read_csv(promoter_path, sep="\t")
    expected = {"chrID", "start", "end", "gene name", "strand"}
    missing = expected.difference(promoter.columns)
    if missing:
        raise ValueError(f"promoter table missing columns: {sorted(missing)}")
    promoter = promoter.copy()
    promoter["start"] = pd.to_numeric(promoter["start"], errors="coerce")
    promoter["end"] = pd.to_numeric(promoter["end"], errors="coerce")
    promoter = promoter.dropna(subset=["start", "end", "gene name", "chrID", "strand"])
    return promoter


def load_expression_table(cancer: str) -> pd.DataFrame:
    expr_path = DATA_DIR / "Cancer_Data" / cancer / f"need_gene_exp_{cancer}.csv"
    expr = pd.read_csv(expr_path)
    if "Unnamed: 0" not in expr.columns:
        raise ValueError(f"expression table missing gene column: {expr_path}")
    expr = expr.rename(columns={"Unnamed: 0": "gene_id"}).set_index("gene_id")
    expr = expr.apply(pd.to_numeric, errors="coerce")
    return expr


def load_meth_ranges(cancer: str) -> Tuple[pd.DataFrame, set]:
    meth_range_path = DATA_DIR / "Cancer_Data" / cancer / f"{cancer}_data_meth_range.csv"
    meth_range = pd.read_csv(meth_range_path)
    if "Unnamed: 0" in meth_range.columns:
        meth_range = meth_range.rename(columns={"Unnamed: 0": "probe_id"})
    else:
        meth_range = meth_range.rename(columns={meth_range.columns[0]: "probe_id"})
    meth_range["probe_id"] = meth_range["probe_id"].astype(str)
    meth_range["start"] = pd.to_numeric(meth_range["start"], errors="coerce")
    meth_range = meth_range.dropna(subset=["seqnames", "start", "probe_id"])

    meth_path = DATA_DIR / "Cancer_Data" / cancer / f"{cancer}_data_meth.csv"
    meth_index = pd.read_csv(meth_path, usecols=[0]).iloc[:, 0].astype(str)
    meth_probe_set = set(meth_index.tolist())
    return meth_range, meth_probe_set


def build_chrom_lookup(meth_range: pd.DataFrame, meth_probe_set: set) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    chrom_lookup: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for chr_id, frame in meth_range.groupby("seqnames", sort=False):
        chr_frame = frame.loc[frame["probe_id"].isin(meth_probe_set)].copy()
        if chr_frame.empty:
            continue
        chr_frame = chr_frame.drop_duplicates(subset=["probe_id"], keep="first")
        chr_frame = chr_frame.sort_values("start")
        positions = chr_frame["start"].to_numpy(dtype=np.float64, copy=True)
        probe_ids = chr_frame["probe_id"].to_numpy(dtype=object, copy=True)
        chrom_lookup[str(chr_id)] = (positions, probe_ids)
    return chrom_lookup


def window_stats(positions: np.ndarray, center: int, radius: int) -> Tuple[int, float, float, float]:
    left = np.searchsorted(positions, center - radius, side="left")
    right = np.searchsorted(positions, center + radius, side="right")
    if right <= left:
        return 0, np.nan, np.nan, np.nan
    dist = np.abs(positions[left:right] - center)
    return int(dist.size), float(np.mean(dist)), float(np.median(dist)), float(np.percentile(dist, 90))


def safe_expression_stats(expr_values: np.ndarray) -> Tuple[float, float, float, float]:
    expr_values = np.asarray(expr_values, dtype=np.float64)
    expr_values = expr_values[np.isfinite(expr_values)]
    if expr_values.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(np.mean(expr_values))
    std = float(np.std(expr_values, ddof=1)) if expr_values.size > 1 else 0.0
    q25 = float(np.percentile(expr_values, 25))
    q75 = float(np.percentile(expr_values, 75))
    iqr = q75 - q25
    cv = float(std / (abs(mean) + 1e-12)) if np.isfinite(std) else np.nan
    return mean, std, iqr, cv


def build_profiles(
    genes: Iterable[str],
    promoter: pd.DataFrame,
    expr: pd.DataFrame,
    chrom_lookup: Dict[str, Tuple[np.ndarray, np.ndarray]],
    min_cpg_10mb: int,
) -> pd.DataFrame:
    promoter_lookup = promoter.groupby("gene name", sort=False)
    rows: List[GeneProfile] = []

    for gene_id in genes:
        promoter_rows = promoter_lookup.get_group(gene_id) if gene_id in promoter_lookup.groups else None
        if promoter_rows is None or len(promoter_rows) != 1:
            rows.append(
                GeneProfile(
                    gene_id=gene_id,
                    chromosome="",
                    strand="",
                    promoter_start=-1,
                    promoter_end=-1,
                    tss=-1,
                    promoter_match_count=0 if promoter_rows is None else len(promoter_rows),
                    expression_match_count=0,
                    cpg_count_1mb=0,
                    cpg_count_10mb=0,
                    mean_tss_distance_1mb=np.nan,
                    median_tss_distance_1mb=np.nan,
                    p90_tss_distance_1mb=np.nan,
                    mean_tss_distance_10mb=np.nan,
                    median_tss_distance_10mb=np.nan,
                    p90_tss_distance_10mb=np.nan,
                    expression_mean=np.nan,
                    expression_std=np.nan,
                    expression_iqr=np.nan,
                    expression_cv=np.nan,
                    usable_for_training=False,
                    exclusion_reason="promoter_missing_or_ambiguous",
                )
            )
            continue

        promoter_row = promoter_rows.iloc[0]
        chromosome = str(promoter_row["chrID"])
        strand = str(promoter_row["strand"])
        promoter_start = int(promoter_row["start"])
        promoter_end = int(promoter_row["end"])
        tss = promoter_start if strand == "+" else promoter_end

        expr_match_count = int((expr.index == gene_id).sum())
        if gene_id not in expr.index:
            rows.append(
                GeneProfile(
                    gene_id=gene_id,
                    chromosome=chromosome,
                    strand=strand,
                    promoter_start=promoter_start,
                    promoter_end=promoter_end,
                    tss=tss,
                    promoter_match_count=1,
                    expression_match_count=0,
                    cpg_count_1mb=0,
                    cpg_count_10mb=0,
                    mean_tss_distance_1mb=np.nan,
                    median_tss_distance_1mb=np.nan,
                    p90_tss_distance_1mb=np.nan,
                    mean_tss_distance_10mb=np.nan,
                    median_tss_distance_10mb=np.nan,
                    p90_tss_distance_10mb=np.nan,
                    expression_mean=np.nan,
                    expression_std=np.nan,
                    expression_iqr=np.nan,
                    expression_cv=np.nan,
                    usable_for_training=False,
                    exclusion_reason="expression_missing",
                )
            )
            continue

        expr_row = expr.loc[gene_id]
        if isinstance(expr_row, pd.DataFrame):
            expr_row = expr_row.iloc[0]
        expr_values = expr_row.to_numpy(dtype=np.float64, copy=True)
        expression_mean, expression_std, expression_iqr, expression_cv = safe_expression_stats(expr_values)

        chrom_data = chrom_lookup.get(chromosome)
        if chrom_data is None:
            rows.append(
                GeneProfile(
                    gene_id=gene_id,
                    chromosome=chromosome,
                    strand=strand,
                    promoter_start=promoter_start,
                    promoter_end=promoter_end,
                    tss=tss,
                    promoter_match_count=1,
                    expression_match_count=expr_match_count,
                    cpg_count_1mb=0,
                    cpg_count_10mb=0,
                    mean_tss_distance_1mb=np.nan,
                    median_tss_distance_1mb=np.nan,
                    p90_tss_distance_1mb=np.nan,
                    mean_tss_distance_10mb=np.nan,
                    median_tss_distance_10mb=np.nan,
                    p90_tss_distance_10mb=np.nan,
                    expression_mean=expression_mean,
                    expression_std=expression_std,
                    expression_iqr=expression_iqr,
                    expression_cv=expression_cv,
                    usable_for_training=False,
                    exclusion_reason="no_methylation_chromosome_match",
                )
            )
            continue

        positions, _probe_ids = chrom_data
        n10, mean10, med10, p9010 = window_stats(positions, tss, 10_000_000)
        n1, mean1, med1, p901 = window_stats(positions, tss, 1_000_000)

        usable = n10 >= min_cpg_10mb
        reason = "ok" if usable else f"too_few_cpg_10mb(<{min_cpg_10mb})"

        rows.append(
            GeneProfile(
                gene_id=gene_id,
                chromosome=chromosome,
                strand=strand,
                promoter_start=promoter_start,
                promoter_end=promoter_end,
                tss=tss,
                promoter_match_count=1,
                expression_match_count=expr_match_count,
                cpg_count_1mb=n1,
                cpg_count_10mb=n10,
                mean_tss_distance_1mb=mean1,
                median_tss_distance_1mb=med1,
                p90_tss_distance_1mb=p901,
                mean_tss_distance_10mb=mean10,
                median_tss_distance_10mb=med10,
                p90_tss_distance_10mb=p9010,
                expression_mean=expression_mean,
                expression_std=expression_std,
                expression_iqr=expression_iqr,
                expression_cv=expression_cv,
                usable_for_training=usable,
                exclusion_reason=reason,
            )
        )

    profile = pd.DataFrame([r.__dict__ for r in rows])
    return profile


MODEL_ARCH_THRESHOLDS: Tuple[int, ...] = (20, 200, 400, 640)
MODEL_ARCH_LABELS: Tuple[str, ...] = ("minimal", "low", "medium", "high", "max")


def arch_complexity_label(cpg10: int) -> str:
    """基于模型自适应通道分配阈值的架构复杂度分级.

    AdaptiveRegressionCNN:
      out_channels_conv1 = max(1, min(64, input_size // 10))
      out_channels_conv2 = max(1, min(32, input_size // 20))

    分级:
      minimal: < 20  CpGs  → conv1=1,  conv2=1  (极简模型)
      low:     20-199     → conv1=2-19, conv2=1-9
      medium:  200-399    → conv1=20-39, conv2=10-19
      high:    400-639    → conv1=40-63, conv2=20-31
      max:     ≥ 640      → conv1=64, conv2=32 (全容量)
    """
    for threshold, label in zip(MODEL_ARCH_THRESHOLDS, MODEL_ARCH_LABELS):
        if cpg10 < threshold:
            return label
    return MODEL_ARCH_LABELS[-1]


def rank_qcut(series: pd.Series, q: int, labels: List[str]) -> pd.Series:
    values = pd.Series(index=series.index, dtype=object)
    valid = series.dropna()
    if valid.empty:
        return values.fillna(labels[0])
    q = min(q, max(1, valid.nunique()))
    ranks = valid.rank(method="first")
    if q == 1:
        values.loc[valid.index] = labels[0]
        return values.fillna(labels[0])
    bins = pd.qcut(ranks, q=q, labels=labels[:q])
    values.loc[valid.index] = bins.astype(str)
    return values.fillna(labels[0])


def annotate_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """多维度基因分层标注.

    分层维度 (按重要性排序):
      1. 10Mb CpG 数量 — 模型实际输入维度, 决定架构容量
      2. 1Mb CpG 数量 — 论文 Fig 3 核心特征
      3. 1Mb TSS 平均距离 — 论文 Fig 4 核心特征
      4. 表达波动 — 预测难度指标
      5. 架构复杂度 — 模型通道分配等级
    """
    df = df.copy()

    # --- 10Mb CpG 数量 (模型实际输入, 5 桶) ---
    df["cpg10_bucket"] = ""
    zero10 = df["cpg_count_10mb"] == 0
    df.loc[zero10, "cpg10_bucket"] = "zero"
    nonzero10 = df.loc[~zero10, "cpg_count_10mb"]
    if not nonzero10.empty:
        df.loc[~zero10, "cpg10_bucket"] = rank_qcut(
            nonzero10.astype(float),
            q=4, labels=["low", "mid_low", "mid_high", "high"],
        )

    # --- 1Mb CpG 数量 (论文 Fig 3, 5 桶) ---
    df["cpg1_bucket"] = ""
    zero1 = df["cpg_count_1mb"] == 0
    df.loc[zero1, "cpg1_bucket"] = "zero"
    nonzero1 = df.loc[~zero1, "cpg_count_1mb"]
    if not nonzero1.empty:
        df.loc[~zero1, "cpg1_bucket"] = rank_qcut(
            nonzero1.astype(float),
            q=4, labels=["low", "mid_low", "mid_high", "high"],
        )

    # --- 1Mb TSS 平均距离 (论文 Fig 4, 4 桶) ---
    df["dist1_bucket"] = "no_1mb_cpg"
    has_dist = df["mean_tss_distance_1mb"].notna()
    if has_dist.any():
        df.loc[has_dist, "dist1_bucket"] = rank_qcut(
            df.loc[has_dist, "mean_tss_distance_1mb"].astype(float),
            q=3, labels=["near", "mid", "far"],
        )

    # --- 表达波动 (4 桶, 更细粒度) ---
    df["expr_bucket"] = rank_qcut(
        df["expression_std"].astype(float),
        q=4, labels=["low", "mid_low", "mid_high", "high"],
    )

    # --- 架构复杂度 (基于模型通道分配阈值, 5 级) ---
    df["arch_bucket"] = df["cpg_count_10mb"].apply(
        lambda x: arch_complexity_label(int(x)) if pd.notna(x) else "minimal"
    )

    # --- 合成主分层 (3 特征) ---
    df["main_bucket"] = (
        df["cpg10_bucket"].astype(str) + "|"
        + df["cpg1_bucket"].astype(str) + "|"
        + df["dist1_bucket"].astype(str)
    )
    # --- 细分层 (+ 表达波动) ---
    df["selection_bucket"] = (
        df["main_bucket"].astype(str) + "|"
        + df["expr_bucket"].astype(str)
    )
    return df


def stratified_pick(df: pd.DataFrame, target_total: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    selected_parts: List[pd.DataFrame] = []

    grouped = list(df.groupby("main_bucket", sort=True))
    bucket_sizes = {bucket: len(part) for bucket, part in grouped}
    total_available = sum(bucket_sizes.values())
    if total_available == 0:
        return df.iloc[0:0].copy()

    target_total = min(target_total, total_available)
    if len(grouped) > target_total:
        # 少见兜底情形：当目标数量小于主分层数时，只保留样本量最大的主分层。
        ordered = sorted(grouped, key=lambda item: (-len(item[1]), item[0]))
        chosen_groups = ordered[:target_total]
        for _, part in chosen_groups:
            selected_parts.append(part.sample(n=1, random_state=int(rng.integers(0, 2**32 - 1))))
        selected = pd.concat(selected_parts, ignore_index=True)
        return selected.drop_duplicates(subset="gene_id", keep="first")

    raw_quotas = {bucket: max(1, int(round(target_total * (size / total_available)))) for bucket, size in bucket_sizes.items()}
    raw_quotas = {bucket: min(quota, bucket_sizes[bucket]) for bucket, quota in raw_quotas.items()}

    current_total = sum(raw_quotas.values())
    if current_total > target_total:
        # 当前总配额超出目标时，优先从最大分层开始回收配额。
        ordered = sorted(raw_quotas.items(), key=lambda item: (-bucket_sizes[item[0]], item[0]))
        while current_total > target_total:
            changed = False
            for bucket, quota in ordered:
                if current_total <= target_total:
                    break
                if raw_quotas[bucket] > 1:
                    raw_quotas[bucket] -= 1
                    current_total -= 1
                    changed = True
            if not changed:
                break

    elif current_total < target_total:
        # 当前总配额不足目标时，把剩余名额分配给仍有容量的分层。
        spare_buckets = sorted(bucket_sizes.items(), key=lambda item: (-item[1], item[0]))
        while current_total < target_total:
            changed = False
            for bucket, size in spare_buckets:
                if current_total >= target_total:
                    break
                if raw_quotas[bucket] < size:
                    raw_quotas[bucket] += 1
                    current_total += 1
                    changed = True
            if not changed:
                break

    for bucket, part in grouped:
        quota = raw_quotas[bucket]
        if quota <= 0:
            continue
        expr_groups = list(part.groupby("expr_bucket", sort=True))
        if len(expr_groups) <= 1 or quota >= len(part):
            chosen = part.sample(n=min(quota, len(part)), random_state=int(rng.integers(0, 2**32 - 1))) if quota < len(part) else part.copy()
        else:
            expr_sizes = {name: len(sub) for name, sub in expr_groups}
            if quota >= len(expr_groups):
                sub_quotas = {name: 1 for name, _ in expr_groups}
                remaining = quota - len(expr_groups)
                if remaining > 0:
                    weights = {name: size / sum(expr_sizes.values()) for name, size in expr_sizes.items()}
                    extra = {name: int(round(remaining * weights[name])) for name in expr_sizes}
                    extra = {name: min(extra[name], expr_sizes[name] - 1) for name in expr_sizes}
                    extra_total = sum(extra.values())
                    while extra_total < remaining:
                        changed = False
                        for name, size in sorted(expr_sizes.items(), key=lambda item: (-item[1], item[0])):
                            if extra_total >= remaining:
                                break
                            if sub_quotas[name] + extra[name] < size:
                                extra[name] += 1
                                extra_total += 1
                                changed = True
                        if not changed:
                            break
                    for name in sub_quotas:
                        sub_quotas[name] += extra[name]
            else:
                # 如果配额不足以覆盖所有表达分层，则优先保留样本量最大的表达分层。
                ordered_expr = sorted(expr_groups, key=lambda item: (-len(item[1]), item[0]))
                sub_quotas = {name: 0 for name, _ in expr_groups}
                for name, _ in ordered_expr[:quota]:
                    sub_quotas[name] = 1

            picked = []
            for expr_name, sub in expr_groups:
                sub_quota = min(sub_quotas.get(expr_name, 0), len(sub))
                if sub_quota <= 0:
                    continue
                if sub_quota >= len(sub):
                    chosen_sub = sub.copy()
                else:
                    chosen_sub = sub.sample(n=sub_quota, random_state=int(rng.integers(0, 2**32 - 1)))
                picked.append(chosen_sub)
            chosen = pd.concat(picked, ignore_index=False) if picked else part.iloc[0:0].copy()
        selected_parts.append(chosen)

    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else df.iloc[0:0].copy()
    selected = selected.drop_duplicates(subset="gene_id", keep="first")
    return selected


def add_tail_genes(
    df: pd.DataFrame,
    selected: pd.DataFrame,
    seed: int,
    tail_frac: float,
    tail_limit: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    rng = np.random.default_rng(seed + 1)
    selected_ids = set(selected["gene_id"].astype(str))
    tail_sets: Dict[str, pd.Index] = {}

    def pick_tail(name: str, series: pd.Series, frac: float) -> None:
        nonlocal tail_sets
        valid = df.loc[series.notna(), ["gene_id"]].copy()
        if valid.empty:
            tail_sets[name] = pd.Index([])
            return
        n_tail = max(1, int(round(len(valid) * frac)))
        order = series.loc[valid.index].sort_values(kind="mergesort")
        if name.startswith("high_"):
            chosen_idx = order.tail(n_tail).index
        else:
            chosen_idx = order.head(n_tail).index
        tail_sets[name] = pd.Index(df.loc[chosen_idx, "gene_id"].astype(str))

    pick_tail("low_cpg1", df["cpg_count_1mb"].astype(float), frac=tail_frac)
    pick_tail("high_cpg1", df["cpg_count_1mb"].astype(float), frac=tail_frac)
    pick_tail("low_dist1", df["mean_tss_distance_1mb"].astype(float), frac=tail_frac)
    pick_tail("high_dist1", df["mean_tss_distance_1mb"].astype(float), frac=tail_frac)
    pick_tail("low_dist10", df["mean_tss_distance_10mb"].astype(float), frac=tail_frac)
    pick_tail("high_dist10", df["mean_tss_distance_10mb"].astype(float), frac=tail_frac)
    pick_tail("low_expr", df["expression_std"].astype(float), frac=tail_frac)
    pick_tail("high_expr", df["expression_std"].astype(float), frac=tail_frac)
    pick_tail("low_cpg10", df["cpg_count_10mb"].astype(float), frac=tail_frac)
    pick_tail("high_cpg10", df["cpg_count_10mb"].astype(float), frac=tail_frac)

    tail_rows = []
    tail_reason_map: Dict[str, List[str]] = {}
    for tail_name, tail_ids in tail_sets.items():
        for gene_id in tail_ids:
            tail_reason_map.setdefault(gene_id, []).append(tail_name)

    candidates: List[Tuple[int, pd.Series]] = []
    for gene_id, reasons in tail_reason_map.items():
        if gene_id in selected_ids:
            continue
        row = df.loc[df["gene_id"] == gene_id].iloc[0].copy()
        # 命中的尾部标签越多，说明该基因越极端、信息量也越高。
        candidates.append((len(reasons), row))

    if candidates and tail_limit > 0:
        rng.shuffle(candidates)
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, row in candidates[:tail_limit]:
            gene_id = str(row["gene_id"])
            if gene_id in selected_ids:
                continue
            reasons = tail_reason_map.get(gene_id, [])
            row["selection_reason"] = "tail:" + ";".join(sorted(reasons))
            tail_rows.append(row)

    if tail_rows:
        tail_df = pd.DataFrame(tail_rows)
        selected = pd.concat([selected, tail_df], ignore_index=True)
        selected = selected.drop_duplicates(subset="gene_id", keep="first")

    return selected, {name: len(ids) for name, ids in tail_sets.items()}


def summarize_frame(df: pd.DataFrame) -> Dict[str, float]:
    def q(series: pd.Series, value: float) -> Optional[float]:
        valid = pd.to_numeric(series, errors="coerce").dropna()
        if valid.empty:
            return None
        return float(valid.quantile(value))

    summary = {
        "n": int(len(df)),
        "cpg_count_1mb_mean": float(pd.to_numeric(df["cpg_count_1mb"], errors="coerce").mean()),
        "cpg_count_1mb_median": float(pd.to_numeric(df["cpg_count_1mb"], errors="coerce").median()),
        "cpg_count_10mb_mean": float(pd.to_numeric(df["cpg_count_10mb"], errors="coerce").mean()),
        "cpg_count_10mb_median": float(pd.to_numeric(df["cpg_count_10mb"], errors="coerce").median()),
        "expression_std_mean": float(pd.to_numeric(df["expression_std"], errors="coerce").mean()),
        "expression_std_median": float(pd.to_numeric(df["expression_std"], errors="coerce").median()),
        "mean_tss_distance_1mb_mean": float(pd.to_numeric(df["mean_tss_distance_1mb"], errors="coerce").mean()),
        "mean_tss_distance_1mb_p75": q(df["mean_tss_distance_1mb"], 0.75),
    }
    return summary


def main() -> None:
    args = parse_args()
    ensure_output_dir()

    genes = load_gene_list()
    promoter = load_promoter_table()
    expr = load_expression_table(args.cancer)
    meth_range, meth_probe_set = load_meth_ranges(args.cancer)
    chrom_lookup = build_chrom_lookup(meth_range, meth_probe_set)

    profile = build_profiles(genes, promoter, expr, chrom_lookup, DEFAULT_MIN_CPG_10MB)
    profile = annotate_buckets(profile)

    profile_path = SIMPLIFY_DIR / "gene_profile_PLUS.tsv"
    profile.to_csv(profile_path, sep="\t", index=False)

    eligible = profile.loc[profile["usable_for_training"]].copy()
    eligible = eligible.sort_values(["selection_bucket", "gene_id"]).reset_index(drop=True)

    target_total = int(round(len(genes) * DEFAULT_FRACTION))
    target_total = max(args.min_total, target_total)
    target_total = min(args.max_total, target_total)
    target_total = min(target_total, len(eligible))

    tail_limit = min(target_total, int(round(target_total * DEFAULT_TAIL_FRAC)))
    core_target_total = max(0, target_total - tail_limit)
    selected = stratified_pick(eligible, target_total=core_target_total, seed=DEFAULT_SEED)
    selected["selection_reason"] = selected.get("selection_reason", "stratified_core")
    if "selection_reason" not in selected.columns:
        selected["selection_reason"] = "stratified_core"
    else:
        selected["selection_reason"] = selected["selection_reason"].fillna("stratified_core")

    selected, tail_counts = add_tail_genes(
        eligible,
        selected,
        seed=DEFAULT_SEED,
        tail_frac=DEFAULT_TAIL_FRAC,
        tail_limit=tail_limit,
    )
    selected = selected.drop_duplicates(subset="gene_id", keep="first")
    selected = selected.sort_values(["gene_id"]).reset_index(drop=True)

    selected_path = SIMPLIFY_DIR / "selected_genes_PLUS.tsv"
    excluded_path = SIMPLIFY_DIR / "excluded_genes_PLUS.tsv"
    report_path = SIMPLIFY_DIR / "selection_report_PLUS.json"
    gene_list_plus_path = DATA_DIR / "gene_list_PLUS.csv"

    selected_cols = [
        "gene_id",
        "selection_bucket",
        "main_bucket",
        "cpg10_bucket",
        "arch_bucket",
        "selection_reason",
        "chromosome",
        "strand",
        "cpg_count_1mb",
        "cpg_count_10mb",
        "mean_tss_distance_1mb",
        "mean_tss_distance_10mb",
        "expression_std",
        "expression_mean",
    ]
    selected_out = selected[selected_cols].copy()
    selected_out.to_csv(selected_path, sep="\t", index=False)

    excluded = profile.loc[~profile["gene_id"].isin(selected["gene_id"]), ["gene_id", "exclusion_reason", "chromosome", "cpg_count_1mb", "cpg_count_10mb"]].copy()
    excluded.to_csv(excluded_path, sep="\t", index=False)

    gene_list_plus = pd.DataFrame({"x": selected["gene_id"].astype(str).tolist()})
    gene_list_plus.to_csv(gene_list_plus_path, index=False)

    bucket_counts = selected["selection_bucket"].value_counts().sort_index().to_dict()
    main_bucket_counts = selected["main_bucket"].value_counts().sort_index().to_dict()
    arch_bucket_counts = selected["arch_bucket"].value_counts().sort_index().to_dict()
    cpg10_bucket_counts = selected["cpg10_bucket"].value_counts().sort_index().to_dict()

    full_summary = summarize_frame(eligible)
    sel_summary = summarize_frame(selected)
    # 计算各维度分布偏差
    dist_divergence: Dict[str, float] = {}
    for key in full_summary:
        if key in sel_summary and full_summary[key] is not None and sel_summary[key] is not None:
            dist_divergence[f"{key}_delta"] = round(sel_summary[key] - full_summary[key], 4)

    report = {
        "cancer": args.cancer,
        "version": "v2",
        "seed": DEFAULT_SEED,
        "fraction": DEFAULT_FRACTION,
        "min_total": args.min_total,
        "max_total": args.max_total,
        "min_cpg_10mb": DEFAULT_MIN_CPG_10MB,
        "tail_frac": DEFAULT_TAIL_FRAC,
        "tail_limit": tail_limit,
        "gene_list_total": int(len(genes)),
        "profile_total": int(len(profile)),
        "eligible_total": int(len(eligible)),
        "selected_total": int(len(selected)),
        "tail_counts": tail_counts,
        "selection_bucket_counts": bucket_counts,
        "main_bucket_counts": main_bucket_counts,
        "arch_bucket_counts": arch_bucket_counts,
        "cpg10_bucket_counts": cpg10_bucket_counts,
        "full_summary": full_summary,
        "selected_summary": sel_summary,
        "distribution_divergence": dist_divergence,
        "files": {
            "gene_list_plus": str(gene_list_plus_path),
            "selected_genes": str(selected_path),
            "excluded_genes": str(excluded_path),
            "gene_profile": str(profile_path),
        },
        "selection_logic": [
            "unique promoter match only (1 gene_id → 1 promoter)",
            f"minimum 10Mb CpG count >= {DEFAULT_MIN_CPG_10MB} (ensures model trainability)",
            "primary strata: cpg10_bucket × cpg1_bucket × dist1_bucket (model input dim + paper Fig 3 + Fig 4)",
            "secondary balance: expression_std quartile within each main bucket",
            f"tail enrichment: {DEFAULT_TAIL_FRAC*100:.0f}% extreme genes from 10 CpG/distance/expression tails including 10Mb TSS distance",
            f"architecture tiers: {', '.join(MODEL_ARCH_LABELS)} (based on conv channel allocation thresholds)",
        ],
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"Saved gene list: {gene_list_plus_path}")
    print(f"Saved selected set: {selected_path}")
    print(f"Saved excluded set: {excluded_path}")
    print(f"Saved full profile: {profile_path}")
    print(f"Saved report: {report_path}")
    print(
        f"Selected {len(selected)} genes from {len(eligible)} eligible genes "
        f"(full list size: {len(genes)})"
    )


if __name__ == "__main__":
    main()
