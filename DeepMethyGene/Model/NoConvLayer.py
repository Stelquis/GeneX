#!/usr/bin/env python3
# NoConvLayer 消融模型 — DeepMethyGene 去除卷积层后的变体
# 论文 Table 1 报告 R² = 0.360 (完整模型 R² = 0.640)
# 移除了两个 Conv1d 和两个 ResidualBlock，仅保留:
#     输入 → Flatten → FC(512) → LeakyReLU → FC(1)
#
# 用法:
#   原始: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 NoConvLayer.py BRCA
#   PLUS: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 NoConvLayer.py BRCA PLUS

from scipy.stats import pearsonr
import pandas as pd
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import KFold
import os, random, torch, gc, json
import torch.nn as nn
import sys
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
CANCER = sys.argv[1] if len(sys.argv) > 1 else "BRCA"
DATA_DIR = f"../data/Cancer_Data/{CANCER}"
def resolve_gene_list_path(value):
    if not value:
        return os.environ.get("GENE_LIST_PATH", "../data/gene_list.csv")
    value = str(value).strip()
    if value.upper() == "PLUS":
        return "../data/gene_list_PLUS.csv"
    return value


GENE_LIST_PATH = resolve_gene_list_path(sys.argv[2] if len(sys.argv) > 2 else None)
OUTPUT_DIR = f"../data/outputs/phase1_table1/NoConvLayer"
OUTPUT_PRED = f"{OUTPUT_DIR}/predictions.tsv"
OUTPUT_SUMMARY = f"{OUTPUT_DIR}/summary.json"
MODEL_DIR = f"{OUTPUT_DIR}/model"
PROGRESS_FILE = f"{OUTPUT_DIR}/progress.json"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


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


def load_predictions(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=["gene_id", "mean_r2"])
    try:
        data = pd.read_csv(path, sep="\t")
        if "gene_id" not in data.columns:
            raise ValueError("missing gene_id column")
        return data
    except Exception as exc:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] WARN: failed to read existing results ({exc}), starting fresh")
        return pd.DataFrame(columns=["gene_id", "mean_r2"])


def summarize_metric(values, fn):
    if not values:
        return None
    return round(float(fn(values)), 4)


def progress_payload(**kwargs):
    payload = {
        "experiment": "NoConvLayer",
        "cancer": CANCER,
        "device": str(device),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    payload.update(kwargs)
    return payload


# ── 断点续跑 ──
existing = load_predictions(OUTPUT_PRED)
completed_genes = set(existing["gene_id"].astype(str)) if len(existing) else set()
is_resume = len(completed_genes) > 0
if is_resume:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] RESUME: {len(completed_genes)} genes already done, skipping")

last_progress = load_progress(PROGRESS_FILE, {})
if last_progress:
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Last progress: "
        f"gene={last_progress.get('gene_id')}, "
        f"stage={last_progress.get('stage')}"
    )

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

START_TIME = datetime.now()
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"[{START_TIME.strftime('%H:%M:%S')}] NoConvLayer: cancer={CANCER}, device={device}")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Output → {OUTPUT_DIR}/")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Gene list → {GENE_LIST_PATH}")


class NoConvLayerModel(nn.Module):
    """纯全连接回归模型 — DeepMethyGene 去除 Conv + ResBlock 后的变体。"""

    def __init__(self, input_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 1)
        self.leaky_relu = nn.LeakyReLU(0.01)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        return x


def cross_validation(model_class, x, y, patience, epochs, device, n_splits=5):
    """五折交叉验证，返回 (mean_r2, [fold1..fold5], best_state_dict, best_fold_idx)"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_splits = list(kf.split(x))
    r2_scores = []
    best_fold_r2 = -float('inf')
    best_fold_idx = 0
    best_fold_state = None

    for fold_idx, (train_idx, val_idx) in enumerate(fold_splits):
        x_train, x_val = x[train_idx], x[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
        y_train = torch.tensor(y_train, dtype=torch.float32).to(device)
        x_val = torch.tensor(x_val, dtype=torch.float32).to(device)
        y_val = torch.tensor(y_val, dtype=torch.float32).to(device)

        model = model_class(x_train.shape[2]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        best_val_loss = float('inf')
        patience_count = 0
        best_state = None

        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            train_loss = criterion(model(x_train), y_train)
            train_loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(x_val), y_val)
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_count = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_count += 1
                    if patience_count >= patience:
                        model.load_state_dict(best_state)
                        break

        model.eval()
        with torch.no_grad():
            y_pred = model(x_val)
            last_pre = [item[0] for item in y_pred.cpu().numpy().tolist()]
            last_val = [item[0] for item in y_val.cpu().numpy().tolist()]
            corr = pearsonr(last_pre, last_val)
            fold_r2 = round(corr[0] ** 2, 6)
            r2_scores.append(fold_r2)

        if fold_r2 > best_fold_r2:
            best_fold_r2 = fold_r2
            best_fold_idx = fold_idx
            best_fold_state = {k: v.cpu().clone() for k, v in best_state.items()}

        del model, optimizer, criterion
        torch.cuda.empty_cache()
        gc.collect()

    return round(np.mean(r2_scores), 6), r2_scores, best_fold_state, best_fold_idx


# ── 加载数据 ──
print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading data...")
BRCA_exp = pd.read_csv(f"{DATA_DIR}/need_gene_exp_{CANCER}.csv")
BRCA_meth = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth.csv")
BRCA_meth_range = pd.read_csv(f"{DATA_DIR}/{CANCER}_data_meth_range.csv")
promoter_range = pd.read_csv("../data/hg19_promoter.txt", sep="\t")
gene_list = pd.read_csv(GENE_LIST_PATH)

BRCA_meth_index = BRCA_meth["Unnamed: 0"]
BRCA_meth = BRCA_meth.drop("Unnamed: 0", axis=1)
BRCA_meth.index = list(BRCA_meth_index)
BRCA_exp_index = list(BRCA_exp["Unnamed: 0"])
BRCA_exp = BRCA_exp.drop(["Unnamed: 0"], axis=1)
BRCA_exp.index = BRCA_exp_index
need_BRCA_exp_t = BRCA_exp.T

all_genes = list(gene_list["x"])
remaining = [gene for gene in all_genes if gene not in completed_genes]
print(f"[{datetime.now().strftime('%H:%M:%S')}] Data loaded. {len(gene_list)} genes total, {len(completed_genes)} already done.")
print(f"[{datetime.now().strftime('%H:%M:%S')}] Genes to process this session: {len(remaining)}")

pred_f = open(OUTPUT_PRED, 'a')
if not is_resume:
    pred_f.write("gene_id\tfold1_r2\tfold2_r2\tfold3_r2\tfold4_r2\tfold5_r2\tmean_r2\n")
    pred_f.flush()

results = []

for gene_idx, gene_id in enumerate(tqdm(remaining), start=1):
    save_progress(PROGRESS_FILE, progress_payload(
        stage="gene_running",
        gene_id=gene_id,
        gene_index=gene_idx,
        genes_total=len(all_genes),
        genes_done=len(completed_genes) + gene_idx - 1,
        genes_remaining=len(remaining) - gene_idx + 1,
    ))

    gene_name = promoter_range.loc[promoter_range["gene name"] == gene_id]
    if len(gene_name) != 1:
        save_progress(PROGRESS_FILE, progress_payload(
            stage="gene_skipped",
            gene_id=gene_id,
            gene_index=gene_idx,
            reason="promoter_match_not_unique",
            genes_total=len(all_genes),
            genes_done=len(completed_genes) + gene_idx - 1,
            genes_remaining=len(remaining) - gene_idx,
        ))
        continue

    chr_id_val = list(gene_name["chrID"])[0]
    need_BRCA_meth_range = BRCA_meth_range.loc[BRCA_meth_range["seqnames"] == chr_id_val]
    need_BRCA_meth_range_index = need_BRCA_meth_range["Unnamed: 0"]
    need_BRCA_meth_range = need_BRCA_meth_range.drop("Unnamed: 0", axis=1)
    need_BRCA_meth_range.index = list(need_BRCA_meth_range_index)

    gene_start = int(gene_name["start"].iloc[0])
    gene_end = int(gene_name["end"].iloc[0])
    pos_col = pd.to_numeric(need_BRCA_meth_range.iloc[:, 1])
    mask = (pos_col >= gene_start - 1e7) & (pos_col <= gene_end + 1e7)
    nearby = need_BRCA_meth_range.loc[mask]
    need_cpg = dict(zip(nearby.iloc[:, 5], nearby.iloc[:, 1]))

    if not need_cpg:
        save_progress(PROGRESS_FILE, progress_payload(
            stage="gene_skipped",
            gene_id=gene_id,
            gene_index=gene_idx,
            reason="no_cpg_found",
            genes_total=len(all_genes),
            genes_done=len(completed_genes) + gene_idx - 1,
            genes_remaining=len(remaining) - gene_idx,
        ))
        continue

    need_BRCA_meth_sub = BRCA_meth.loc[list(need_cpg.keys())]
    need_BRCA_meth_T = need_BRCA_meth_sub.T
    expression_frame = pd.DataFrame(need_BRCA_exp_t[gene_id])

    best_folds, best_mean, best_state, best_fold_idx = None, -float('inf'), None, 0

    for col_idx in range(len(expression_frame.columns) if len(expression_frame.columns) > 1 else 1):
        y_col = need_BRCA_exp_t[gene_id] if len(expression_frame.columns) == 1 else expression_frame.iloc[:, col_idx]
        df = pd.concat([need_BRCA_meth_T, y_col], axis=1)
        data = df.sample(frac=1, random_state=1)
        train_x = data.drop([gene_id], axis="columns").values
        train_y = data[gene_id].values
        x = torch.tensor(train_x).float().unsqueeze(1).to(device)
        y = torch.unsqueeze(torch.tensor(train_y), dim=1).float().to(device)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

        mean_r2, folds, cur_state, cur_fold = cross_validation(
            NoConvLayerModel, x, y, patience=90, epochs=700, device=device,
        )

        if mean_r2 > best_mean:
            best_mean = mean_r2
            best_folds = folds
            best_state = cur_state
            best_fold_idx = cur_fold

    if best_folds:
        results.append((gene_id, best_folds, best_mean))
        pred_f.write(f"{gene_id}\t" + "\t".join(str(v) for v in best_folds) + f"\t{best_mean}\n")
        pred_f.flush()
        model_path = f"{MODEL_DIR}/{gene_id}.pth"
        torch.save({
            "gene": gene_id,
            "fold": best_fold_idx,
            "r2": best_folds[best_fold_idx],
            "state_dict": best_state,
            "input_size": x.shape[2],
        }, model_path)
        save_progress(PROGRESS_FILE, progress_payload(
            stage="gene_done",
            gene_id=gene_id,
            gene_index=gene_idx,
            best_mean=best_mean,
            best_fold_idx=best_fold_idx,
            genes_total=len(all_genes),
            genes_done=len(completed_genes) + gene_idx,
            genes_remaining=len(remaining) - gene_idx,
        ))

pred_f.close()

# ── 去重排序 ──
raw = pd.read_csv(OUTPUT_PRED, sep="\t")
raw = raw.drop_duplicates(subset="gene_id").sort_values("gene_id")
raw.to_csv(OUTPUT_PRED, sep="\t", index=False)
n_completed = len(raw)
n_failed = len(all_genes) - n_completed

# ── 汇总 ──
r2_values = raw["mean_r2"].tolist()
elapsed_h = round((datetime.now() - START_TIME).total_seconds() / 3600, 2)

summary = {
    "experiment": "NoConvLayer",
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
    "device": str(device),
    "date_completed": datetime.now().strftime("%Y-%m-%d"),
    "assignee": "",
    "notes": (
        f"CANCER={CANCER}; FC(512)→FC(1); epochs=700, patience=90; "
        f"gene-level resume only"
    ),
}

save_progress(PROGRESS_FILE, progress_payload(
    stage="completed",
    n_genes_total=len(all_genes),
    n_genes_completed=n_completed,
    n_genes_failed=n_failed,
    mean_r2=summary["mean_r2"],
    wall_clock_hours=elapsed_h,
))

with open(OUTPUT_SUMMARY, 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"\n[{'=' * 50}]")
print(f"  NoConvLayer ({CANCER}) completed.")
print(f"  Genes: {n_completed}/{len(all_genes)} (failed: {n_failed})")
print(f"  Mean R²: {summary['mean_r2']:.4f}  |  Median: {summary['median_r2']:.4f}")
print(f"  Wall clock: {elapsed_h:.1f} h")
print(f"  Output: {OUTPUT_DIR}/")
print(f"[{'=' * 50}]")
