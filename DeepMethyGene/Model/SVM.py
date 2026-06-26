#!/usr/bin/env python3
# SVM 支持向量回归 — 五折交叉验证预测基因表达 (joblib 并行版)
# 用法:
#   原始: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 SVM.py BRCA 16
#   PLUS: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 SVM.py BRCA 16 PLUS

from sklearn.svm import SVR
from sklearn.metrics import r2_score
import pandas as pd
from sklearn.model_selection import KFold
import numpy as np
import os, json
import sys
import warnings
from joblib import Parallel, delayed
from datetime import datetime

warnings.filterwarnings("ignore")

CANCER = sys.argv[1] if len(sys.argv) > 1 else "BRCA"
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
def resolve_gene_list_path(value):
    if not value:
        return os.environ.get("GENE_LIST_PATH", "../data/gene_list.csv")
    value = str(value).strip()
    if value.upper() == "PLUS":
        return "../data/gene_list_PLUS.csv"
    return value


GENE_LIST_PATH = resolve_gene_list_path(sys.argv[3] if len(sys.argv) > 3 else None)

DATA_DIR = f"../data/Cancer_Data/{CANCER}"
OUTPUT_DIR = f"../data/outputs/phase1_table1/SVM"
OUTPUT_PRED = f"{OUTPUT_DIR}/predictions.tsv"
OUTPUT_SUMMARY = f"{OUTPUT_DIR}/summary.json"
PARTIAL_DIR = f"{OUTPUT_DIR}/partial"
PROGRESS_FILE = f"{OUTPUT_DIR}/progress.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PARTIAL_DIR, exist_ok=True)

# ── 进度 / 断点续跑 辅助函数 ──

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
        return pd.DataFrame(columns=[
            "gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"
        ])
    try:
        data = pd.read_csv(path, sep="\t")
        if "gene_id" not in data.columns:
            raise ValueError("missing gene_id column")
        return data
    except Exception as exc:
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] WARN: failed to read existing results "
            f"({exc}), starting fresh"
        )
        return pd.DataFrame(columns=[
            "gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"
        ])


def save_predictions(path, frame):
    temp_path = f"{path}.tmp"
    frame.to_csv(temp_path, sep="\t", index=False)
    os.replace(temp_path, path)


def load_partial_chunks(partial_dir):
    frames = []
    if not os.path.isdir(partial_dir):
        return pd.DataFrame(columns=[
            "gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"
        ])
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
        return pd.DataFrame(columns=[
            "gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"
        ])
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
        return pd.DataFrame(columns=[
            "gene_id", "fold1_r2", "fold2_r2", "fold3_r2", "fold4_r2", "fold5_r2", "mean_r2"
        ])
    merged = pd.concat(valid_frames, ignore_index=True)
    merged["gene_id"] = merged["gene_id"].astype(str)
    merged = merged.drop_duplicates(subset="gene_id", keep="last").sort_values("gene_id")
    return merged.reset_index(drop=True)


def progress_payload(**kwargs):
    payload = {
        "experiment": "SVM",
        "cancer": CANCER,
        "n_jobs": N_JOBS,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload.update(kwargs)
    return payload


START_TIME = datetime.now()
print(f"[{START_TIME.strftime('%H:%M:%S')}] SVM: cancer={CANCER}, n_jobs={N_JOBS}")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Output → {OUTPUT_DIR}/")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Gene list → {GENE_LIST_PATH}")


def cross_validation_SVM(x, y, n_splits=5):
    """单基因五折交叉验证，返回 (mean_r2, [fold1..fold5])"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    r2_scores = []

    for train_idx, val_idx in kf.split(x):
        x_train, x_val = x[train_idx], x[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = SVR(kernel='rbf')
        model.fit(x_train, y_train)

        y_pred = model.predict(x_val)
        r2 = r2_score(y_val, y_pred)
        r2_scores.append(round(r2, 6))

    return round(np.mean(r2_scores), 6), r2_scores


# ── 加载共享数据 (只读，joblib fork 后 COW 共享) ──
print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data...")
BRCA_exp = pd.read_csv(f"{DATA_DIR}/need_gene_exp_{CANCER}.csv")
BRCA_meth = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth.csv")
BRCA_meth_range = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth_range.csv")
promoter_range = pd.read_csv("../data/hg19_promoter.txt", sep="\t")

BRCA_meth_index = BRCA_meth["Unnamed: 0"]
BRCA_meth = BRCA_meth.drop("Unnamed: 0", axis=1)
BRCA_meth.index = list(BRCA_meth_index)
BRCA_exp_index = list(BRCA_exp["Unnamed: 0"])
BRCA_exp = BRCA_exp.drop(["Unnamed: 0"], axis=1)
BRCA_exp.index = BRCA_exp_index
need_BRCA_exp_t = BRCA_exp.T
gene_list = pd.read_csv(GENE_LIST_PATH)
all_genes = list(gene_list["x"])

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

remaining = [g for g in all_genes if g not in completed_genes]
print(
    f"[{datetime.now().strftime('%H:%M:%S')}] Data loaded. "
    f"{len(all_genes)} genes total, {len(completed_genes)} already done."
)
print(f"[{datetime.now().strftime('%H:%M:%S')}] Genes to process this session: {len(remaining)}")

save_progress(PROGRESS_FILE, progress_payload(
    stage="ready",
    recovered_partial_rows=recovered_partial_rows,
    n_genes_total=len(all_genes),
    n_genes_completed=len(completed_genes),
    n_genes_remaining=len(remaining),
    genes_processed=len(completed_genes),
    genes_completed=len(completed_genes),
))


def process_gene_svm(gene_name):
    """处理单个基因: 提取 CpG 特征 → 五折 SVR → 返回结果。失败返回 None。"""
    gene_info = promoter_range.loc[promoter_range["gene name"] == gene_name]
    if len(gene_info) != 1:
        return None

    # 定位该基因所在染色体的 CpG 探针
    chr_id = (
        gene_info["chrID"].iloc[0]
        if isinstance(gene_info["chrID"], pd.Series)
        else list(gene_info["chrID"])[0]
    )
    need_BRCA_meth_range = BRCA_meth_range.loc[BRCA_meth_range["seqnames"] == chr_id]
    need_BRCA_meth_range_index = need_BRCA_meth_range["Unnamed: 0"]
    need_BRCA_meth_range = need_BRCA_meth_range.drop("Unnamed: 0", axis=1)
    need_BRCA_meth_range.index = list(need_BRCA_meth_range_index)

    gene_start = int(gene_info["start"].iloc[0])
    gene_end = int(gene_info["end"].iloc[0])

    # 筛选 ±10Mb 窗口内的 CpG 探针
    need_cpg = {}
    for ii in range(len(need_BRCA_meth_range)):
        pos = int(need_BRCA_meth_range.iloc[ii, 1])
        if pos <= gene_end + 1e7 and pos >= gene_start - 1e7:
            need_cpg[need_BRCA_meth_range.iloc[ii, 5]] = pos

    if not need_cpg:
        return None

    need_BRCA_meth = BRCA_meth.loc[list(need_cpg.keys())]
    need_BRCA_meth_T = need_BRCA_meth.T
    a = pd.DataFrame(need_BRCA_exp_t[gene_name])

    if len(a.columns) == 1:
        y = need_BRCA_exp_t[gene_name]
        df = pd.concat([need_BRCA_meth_T, y], axis=1)
        data = df.sample(frac=1, random_state=1)
        train_x = data.drop([gene_name], axis="columns").values
        train_y = data[gene_name].values
        mean_r2, folds = cross_validation_SVM(train_x, train_y)
        return (gene_name, folds, mean_r2)
    else:
        best_folds, best_mean = None, -float('inf')
        for col_idx in range(len(a.columns)):
            y = a.iloc[:, col_idx]
            df = pd.concat([need_BRCA_meth_T, y], axis=1)
            data = df.sample(frac=1, random_state=1)
            train_x = data.drop([gene_name], axis="columns").values
            train_y = data[gene_name].values
            mean_r2, folds = cross_validation_SVM(train_x, train_y)
            if mean_r2 > best_mean:
                best_mean = mean_r2
                best_folds = folds
        return (gene_name, best_folds, best_mean) if best_folds else None


# ── 分块并行执行 (每块写盘一次，兼顾性能与进度可查) ──
CHUNK_SIZE = 500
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

        chunk_results = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(process_gene_svm)(gene) for gene in chunk
        )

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
    "experiment": "SVM",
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
    "device": f"CPU {N_JOBS}-core parallel",
    "date_completed": datetime.now().strftime("%Y-%m-%d"),
    "assignee": "",
    "notes": (
        f"SVR kernel=rbf; {N_JOBS}-way parallel; "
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
print(f"  SVM completed.")
print(f"  Genes: {n_completed}/{len(all_genes)} (failed: {n_failed})")
print(f"  Mean R²: {mean_r2_display}  |  Median: {median_r2_display}")
print(f"  Wall clock: {elapsed_h:.1f} h")
print(f"  Output: {OUTPUT_DIR}/")
print(f"  predictions.tsv + summary.json")
print(f"[{'='*50}]")
