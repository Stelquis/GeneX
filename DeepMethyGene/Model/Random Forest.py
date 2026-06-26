#!/usr/bin/env python3
# 随机森林回归 — 五折交叉验证预测基因表达 (joblib 并行版)
# 用法:
#   原始: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 "Random Forest.py" BRCA 16
#   PLUS: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 "Random Forest.py" BRCA 16 PLUS

from sklearn.metrics import r2_score
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np
import os, json
import sys
import warnings
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed
from tqdm import tqdm
from datetime import datetime

warnings.filterwarnings("ignore")

CANCER = sys.argv[1] if len(sys.argv) > 1 else "BRCA"
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 16    # 默认 16, 内存不足时可手动调小
def resolve_gene_list_path(value):
    if not value:
        return os.environ.get("GENE_LIST_PATH", "../data/gene_list.csv")
    value = str(value).strip()
    if value.upper() == "PLUS":
        return "../data/gene_list_PLUS.csv"
    return value


GENE_LIST_PATH = resolve_gene_list_path(sys.argv[3] if len(sys.argv) > 3 else None)
RF_N_ESTIMATORS = int(os.environ.get("RF_N_ESTIMATORS", "100"))
RF_MAX_FEATURES = os.environ.get("RF_MAX_FEATURES", "sqrt")
RF_MIN_SAMPLES_LEAF = int(os.environ.get("RF_MIN_SAMPLES_LEAF", "5"))
RF_MAX_DEPTH = int(os.environ.get("RF_MAX_DEPTH")) if os.environ.get("RF_MAX_DEPTH") else None
RF_WINDOW_BP = int(float(os.environ.get("RF_WINDOW_MB", "10")) * 1_000_000)
RF_MAX_CPGS_PER_GENE = int(os.environ["RF_MAX_CPGS_PER_GENE"]) if os.environ.get("RF_MAX_CPGS_PER_GENE") else None

DATA_DIR = f"../data/Cancer_Data/{CANCER}"
OUTPUT_DIR = f"../data/outputs/phase1_table1/RandomForest"
OUTPUT_PRED = f"{OUTPUT_DIR}/predictions.tsv"
OUTPUT_SUMMARY = f"{OUTPUT_DIR}/summary.json"
PARTIAL_DIR = f"{OUTPUT_DIR}/partial"
PROGRESS_FILE = f"{OUTPUT_DIR}/progress.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PARTIAL_DIR, exist_ok=True)


def load_progress(path, default=None):
    default = {} if default is None else default
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return default
    try:
        with open(path, "r") as handle:
            return json.load(handle)
    except Exception:
        return default


def save_progress(path, payload):
    temp_path = f"{path}.tmp"
    with open(temp_path, "w") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(temp_path, path)


def summarize_metric(values, fn):
    if not values:
        return None
    return round(float(fn(values)), 4)


def load_predictions(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=["gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"])
    try:
        data = pd.read_csv(path, sep="\t")
        if "gene_id" not in data.columns:
            raise ValueError("missing gene_id column")
        return data
    except Exception as exc:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] WARN: failed to read existing results ({exc}), starting fresh")
        return pd.DataFrame(columns=["gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"])


def save_predictions(path, frame):
    temp_path = f"{path}.tmp"
    frame.to_csv(temp_path, sep="\t", index=False)
    os.replace(temp_path, path)


def load_partial_chunks(partial_dir):
    frames = []
    if not os.path.isdir(partial_dir):
        return pd.DataFrame(columns=["gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"])
    for name in sorted(os.listdir(partial_dir)):
        if not name.endswith(".tsv"):
            continue
        try:
            chunk = pd.read_csv(os.path.join(partial_dir, name), sep="\t")
            if "gene_id" in chunk.columns:
                frames.append(chunk)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"])
    return pd.concat(frames, ignore_index=True)


def save_chunk_results(path, frame):
    temp_path = f"{path}.tmp"
    frame.to_csv(temp_path, sep="\t", index=False)
    os.replace(temp_path, path)


def remove_partial_chunks(partial_dir):
    if not os.path.isdir(partial_dir):
        return
    for name in os.listdir(partial_dir):
        if name.endswith(".tsv"):
            os.remove(os.path.join(partial_dir, name))


def merge_prediction_frames(*frames):
    valid_frames = [frame.copy() for frame in frames if frame is not None and len(frame) > 0]
    if not valid_frames:
        return pd.DataFrame(columns=["gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"])
    merged = pd.concat(valid_frames, ignore_index=True)
    merged["gene_id"] = merged["gene_id"].astype(str)
    merged = merged.drop_duplicates(subset="gene_id", keep="last").sort_values("gene_id")
    return merged.reset_index(drop=True)


def progress_payload(**kwargs):
    payload = {
        "experiment": "RandomForest",
        "cancer": CANCER,
        "outer_n_jobs": N_JOBS,
        "rf_internal_n_jobs": RF_INTERNAL_N_JOBS,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload.update(kwargs)
    return payload

START_TIME = datetime.now()
print(f"[{START_TIME.strftime('%H:%M:%S')}] RandomForest: cancer={CANCER}, outer_n_jobs={N_JOBS}")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Output → {OUTPUT_DIR}/")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Gene list → {GENE_LIST_PATH}")

# 单基因内的 RF 不并行 (外层已并行), n_jobs=1
RF_INTERNAL_N_JOBS = 1

# ── 断点续跑: 读取 predictions.tsv + partial/*.tsv + progress.json ──
existing = load_predictions(OUTPUT_PRED)
partial_existing = load_partial_chunks(PARTIAL_DIR)
recovered_partial_rows = 0
if len(partial_existing) > 0:
    merged_existing = merge_prediction_frames(existing, partial_existing)
    recovered_partial_rows = max(len(merged_existing) - len(existing), 0)
    save_predictions(OUTPUT_PRED, merged_existing)
    remove_partial_chunks(PARTIAL_DIR)
    existing = merged_existing
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] RECOVER: merged {len(partial_existing)} partial rows "
        f"({recovered_partial_rows} new genes) into predictions.tsv"
    )

completed_genes = set(existing["gene_id"].astype(str)) if len(existing) else set()
is_resume = len(completed_genes) > 0
if is_resume:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] RESUME: {len(completed_genes)} genes already done, skipping")

last_progress = load_progress(PROGRESS_FILE, {})
if last_progress:
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Last progress: "
        f"stage={last_progress.get('stage')}, chunk={last_progress.get('chunk_idx')}/{last_progress.get('n_chunks')}, "
        f"gene={last_progress.get('gene_id')}, processed={last_progress.get('genes_processed')}, "
        f"completed={last_progress.get('genes_completed')}"
    )

def cross_validation_random_forest(x, y, n_splits=5):
    """单基因五折交叉验证，返回 (mean_r2, [fold1..fold5])"""
    r2_scores = []

    for train_idx, val_idx in CV_SPLITS:
        x_train, x_val = x[train_idx], x[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            max_features=RF_MAX_FEATURES,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            max_depth=RF_MAX_DEPTH,
            random_state=42,
            n_jobs=RF_INTERNAL_N_JOBS
        )
        model.fit(x_train, y_train.ravel())

        y_pred = model.predict(x_val)
        r2 = r2_score(y_val, y_pred)
        r2_scores.append(round(r2, 6))

    return round(np.mean(r2_scores), 6), r2_scores


# ── 加载共享数据 ──
print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data...")
BRCA_exp = pd.read_csv(f"{DATA_DIR}/need_gene_exp_{CANCER}.csv")
BRCA_meth = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth.csv")
BRCA_meth_range = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth_range.csv")
promoter_range = pd.read_csv("../data/hg19_promoter.txt", sep="\t")

BRCA_meth_index = BRCA_meth["Unnamed: 0"].astype(str)
BRCA_meth = BRCA_meth.drop("Unnamed: 0", axis=1)
BRCA_meth.index = list(BRCA_meth_index)
BRCA_exp_index = list(BRCA_exp["Unnamed: 0"])
BRCA_exp = BRCA_exp.drop(["Unnamed: 0"], axis=1)
BRCA_exp.index = BRCA_exp_index
need_BRCA_exp_t = BRCA_exp.T
gene_list = pd.read_csv(GENE_LIST_PATH)
all_genes = list(gene_list["x"])
remaining = [g for g in all_genes if g not in completed_genes]

N_SAMPLES = len(need_BRCA_exp_t)
SAMPLE_PERMUTATION = np.random.RandomState(1).permutation(N_SAMPLES)
CV_SPLITS = list(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(N_SAMPLES)))

promoter_lookup = promoter_range.set_index("gene name")[["chrID", "start", "end"]].to_dict("index")

BRCA_meth_values = BRCA_meth.to_numpy(dtype=np.float32, copy=False)
BRCA_meth_row_lookup = {str(cpg_id): idx for idx, cpg_id in enumerate(BRCA_meth.index)}

gene_exp_lookup = {
    gene_name: need_BRCA_exp_t[gene_name].to_numpy(dtype=np.float32, copy=True)
    for gene_name in need_BRCA_exp_t.columns
}

if "Unnamed: 0" in BRCA_meth_range.columns:
    BRCA_meth_range["Unnamed: 0"] = BRCA_meth_range["Unnamed: 0"].astype(str)
else:
    BRCA_meth_range["Unnamed: 0"] = BRCA_meth_range.iloc[:, 0].astype(str)
BRCA_meth_range["start"] = pd.to_numeric(BRCA_meth_range["start"], errors="coerce")
chrom_cpg_lookup = {}
for chr_id, chr_frame in BRCA_meth_range.groupby("seqnames", sort=False):
    chr_positions = chr_frame["start"].to_numpy(dtype=np.float64, copy=True)
    chr_cpg_ids = chr_frame["Unnamed: 0"].to_numpy(dtype=object, copy=True)
    chrom_cpg_lookup[chr_id] = (chr_positions, chr_cpg_ids)

print(f"[{datetime.now().strftime('%H:%M:%S')}] Data loaded. {len(all_genes)} genes total, {len(completed_genes)} already done.")
print(f"[{datetime.now().strftime('%H:%M:%S')}] Genes to process this session: {len(remaining)}")
print(
    f"[{datetime.now().strftime('%H:%M:%S')}] RF params: "
    f"n_estimators={RF_N_ESTIMATORS}, max_features={RF_MAX_FEATURES}, "
    f"min_samples_leaf={RF_MIN_SAMPLES_LEAF}, max_depth={RF_MAX_DEPTH}, "
    f"window_bp={RF_WINDOW_BP}, max_cpg_per_gene={RF_MAX_CPGS_PER_GENE}"
)

save_progress(PROGRESS_FILE, progress_payload(
    stage="ready",
    recovered_partial_rows=recovered_partial_rows,
    n_genes_total=len(all_genes),
    n_genes_completed=len(completed_genes),
    n_genes_remaining=len(remaining),
    genes_processed=len(completed_genes),
    genes_completed=len(completed_genes),
))


def process_gene_rf(gene_name):
    """处理单个基因: 提取 CpG 特征 → 五折 RF → 返回结果。失败返回 None。"""
    gene_info = promoter_lookup.get(gene_name)
    if gene_info is None:
        return None

    chr_id = gene_info["chrID"]
    chrom_data = chrom_cpg_lookup.get(chr_id)
    if chrom_data is None:
        return None

    gene_start = int(gene_info["start"])
    gene_end = int(gene_info["end"])
    chr_positions, chr_cpg_ids = chrom_data
    mask = (chr_positions >= gene_start - RF_WINDOW_BP) & (chr_positions <= gene_end + RF_WINDOW_BP)
    nearby_cpg_ids = chr_cpg_ids[mask]

    if len(nearby_cpg_ids) == 0:
        return None

    if RF_MAX_CPGS_PER_GENE is not None and len(nearby_cpg_ids) > RF_MAX_CPGS_PER_GENE:
        center = (gene_start + gene_end) / 2.0
        distances = np.abs(chr_positions[mask] - center)
        keep_order = np.argsort(distances)[:RF_MAX_CPGS_PER_GENE]
        nearby_cpg_ids = nearby_cpg_ids[keep_order]

    meth_row_idx = [BRCA_meth_row_lookup[cpg_id] for cpg_id in nearby_cpg_ids if cpg_id in BRCA_meth_row_lookup]
    if not meth_row_idx:
        return None

    train_x = BRCA_meth_values[meth_row_idx].T
    train_x = np.ascontiguousarray(train_x[SAMPLE_PERMUTATION], dtype=np.float32)

    train_y = gene_exp_lookup.get(gene_name)
    if train_y is None:
        return None
    if train_y.ndim == 2 and train_y.shape[1] > 1:
        train_y = train_y.mean(axis=1)

    train_y = np.ascontiguousarray(train_y[SAMPLE_PERMUTATION], dtype=np.float32)

    mean_r2, folds = cross_validation_random_forest(train_x, train_y)
    return (gene_name, folds, mean_r2)


# ── 分块并行执行 (每块写盘一次，兼顾性能与进度可查) ──
CHUNK_SIZE = 100
result_frame = existing.copy()

if remaining:
    if len(result_frame) == 0:
        save_predictions(OUTPUT_PRED, result_frame)

    n_chunks = (len(remaining) + CHUNK_SIZE - 1) // CHUNK_SIZE
    for ci in range(0, len(remaining), CHUNK_SIZE):
        chunk = remaining[ci:ci + CHUNK_SIZE]
        chunk_idx = ci // CHUNK_SIZE + 1
        t0 = datetime.now()
        print(f"[{t0.strftime('%H:%M:%S')}] Chunk {chunk_idx}/{n_chunks} ({len(chunk)} genes, {N_JOBS} workers)...")

        save_progress(PROGRESS_FILE, progress_payload(
            stage="chunk_running",
            chunk_idx=chunk_idx,
            n_chunks=n_chunks,
            chunk_size=len(chunk),
            chunk_gene_start=chunk[0],
            chunk_gene_end=chunk[-1],
            genes_total=len(all_genes),
            genes_processed=len(completed_genes) + ci,
            genes_completed=len(result_frame),
            genes_remaining=len(remaining) - ci,
        ))

        chunk_results = []
        with tqdm(total=len(chunk), desc=f"  Chunk {chunk_idx}/{n_chunks}", unit="gene") as pbar:
            for result in Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
                delayed(process_gene_rf)(gene) for gene in chunk
            ):
                chunk_results.append(result)
                pbar.update(1)

        chunk_valid = [r for r in chunk_results if r is not None]
        chunk_failed = len(chunk) - len(chunk_valid)
        chunk_path = os.path.join(PARTIAL_DIR, f"chunk_{chunk_idx:04d}.tsv")
        chunk_frame = pd.DataFrame(
            [
                {
                    "gene_id": gene_name,
                    "fold1_r2": folds[0],
                    "fold2_r2": folds[1],
                    "fold3_r2": folds[2],
                    "fold4_r2": folds[3],
                    "fold5_r2": folds[4],
                    "mean_r2": mean_r2,
                }
                for gene_name, folds, mean_r2 in chunk_valid
            ]
        )

        if len(chunk_frame) > 0:
            save_chunk_results(chunk_path, chunk_frame)

        save_progress(PROGRESS_FILE, progress_payload(
            stage="chunk_checkpointed",
            chunk_idx=chunk_idx,
            n_chunks=n_chunks,
            chunk_size=len(chunk),
            chunk_success=len(chunk_valid),
            chunk_failed=chunk_failed,
            genes_total=len(all_genes),
            genes_processed=len(completed_genes) + ci + len(chunk),
            genes_completed=len(result_frame) + len(chunk_frame),
            genes_remaining=max(len(remaining) - ci - len(chunk), 0),
        ))

        result_frame = merge_prediction_frames(result_frame, chunk_frame)
        save_predictions(OUTPUT_PRED, result_frame)
        if os.path.exists(chunk_path):
            os.remove(chunk_path)

        done_processed = len(completed_genes) + ci + len(chunk)
        done_completed = len(result_frame)
        t1 = (datetime.now() - t0).total_seconds() / 60

        save_progress(PROGRESS_FILE, progress_payload(
            stage="chunk_done",
            chunk_idx=chunk_idx,
            n_chunks=n_chunks,
            chunk_size=len(chunk),
            chunk_success=len(chunk_valid),
            chunk_failed=chunk_failed,
            chunk_elapsed_minutes=round(t1, 2),
            genes_total=len(all_genes),
            genes_processed=min(done_processed, len(all_genes)),
            genes_completed=done_completed,
            genes_remaining=max(len(remaining) - ci - len(chunk), 0),
        ))

        print(
            f"  Chunk done in {t1:.1f} min. "
            f"Processed: {min(done_processed, len(all_genes))}/{len(all_genes)} | "
            f"Completed: {done_completed}/{len(all_genes)}"
        )
else:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] All genes already done, skipping.")

# ── 去重排序 (合并新旧结果) ──
if os.path.exists(OUTPUT_PRED) and os.path.getsize(OUTPUT_PRED) > 0:
    raw = merge_prediction_frames(load_predictions(OUTPUT_PRED))
    save_predictions(OUTPUT_PRED, raw)
    n_completed = len(raw)
    n_failed = len(all_genes) - n_completed
    r2_values = raw["mean_r2"].tolist()
else:
    n_completed = 0
    n_failed = len(all_genes)
    r2_values = []

# ── 计算聚合统计 ──
elapsed_h = round((datetime.now() - START_TIME).total_seconds() / 3600, 2)

summary = {
    "experiment": "RandomForest",
    "cancer": CANCER,
    "figure": "Table 1",
    "n_genes_total": len(all_genes),
    "n_genes_completed": n_completed,
    "n_genes_failed": n_failed,
    "mean_r2": summarize_metric(r2_values, np.mean),
    "median_r2": summarize_metric(r2_values, np.median),
    "std_r2": summarize_metric(r2_values, np.std),
    "max_r2": summarize_metric(r2_values, max),
    "min_r2": summarize_metric(r2_values, min),
    "wilcoxon_p_value_vs_DeepMethyGene": None,
    "wall_clock_hours": elapsed_h,
    "device": f"CPU {N_JOBS}-core parallel (RF n_jobs={RF_INTERNAL_N_JOBS})",
    "date_completed": datetime.now().strftime("%Y-%m-%d"),
    "assignee": "",
    "notes": (
        f"n_estimators={RF_N_ESTIMATORS}; max_features={RF_MAX_FEATURES}; "
        f"min_samples_leaf={RF_MIN_SAMPLES_LEAF}; max_depth={RF_MAX_DEPTH}; "
        f"window_bp={RF_WINDOW_BP}; max_cpg_per_gene={RF_MAX_CPGS_PER_GENE}; "
        f"outer {N_JOBS}-way + inner {RF_INTERNAL_N_JOBS}-way parallel; "
        f"progress=predictions.tsv+progress.json+partial/*.tsv"
        + (f"; resumed_from={len(completed_genes)}" if is_resume else "")
    )
}

save_progress(PROGRESS_FILE, progress_payload(
    stage="completed",
    n_genes_total=len(all_genes),
    n_genes_completed=n_completed,
    n_genes_failed=n_failed,
    genes_processed=len(all_genes),
    genes_completed=n_completed,
    mean_r2=summary["mean_r2"],
    wall_clock_hours=elapsed_h,
))

with open(OUTPUT_SUMMARY, 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

mean_r2_display = f"{summary['mean_r2']:.4f}" if summary["mean_r2"] is not None else "NA"
median_r2_display = f"{summary['median_r2']:.4f}" if summary["median_r2"] is not None else "NA"

print(f"\n[{'='*50}]")
print(f"  RandomForest completed.")
print(f"  Genes: {n_completed}/{len(all_genes)} (failed: {n_failed})")
print(f"  Mean R²: {mean_r2_display}  |  Median: {median_r2_display}")
print(f"  Wall clock: {elapsed_h:.1f} h")
print(f"  Output: {OUTPUT_DIR}/")
print(f"  predictions.tsv + summary.json")
print(f"[{'='*50}]")
