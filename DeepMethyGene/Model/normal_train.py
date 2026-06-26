#!/usr/bin/env python3
# 正常样本训练 — 仅使用 BRCA 85 个正常样本训练 DeepMethyGene
# 论文 Figure 2A: R² = 0.628 (全部 873 样本为 R² = 0.640)
# 按 TCGA 条码中样本类型代码 "11" (Solid Tissue Normal) 筛选正常样本
#
# 用法:
#   默认: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 normal_train.py BRCA
#   PLUS: cd /workspace/DeepMethyGene/Model && /opt/venv/bin/python3 normal_train.py BRCA PLUS

from scipy.stats import pearsonr
import pandas as pd
import math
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
WINDOW_BP = 1_000_000


def resolve_gene_list_path(value):
    if not value:
        return os.environ.get("GENE_LIST_PATH", "../data/gene_list.csv")
    value = str(value).strip()
    if value.upper() == "PLUS":
        return "../data/gene_list_PLUS.csv"
    return value


GENE_LIST_PATH = resolve_gene_list_path(sys.argv[2] if len(sys.argv) > 2 else None)
OUTPUT_DIR = f"../data/outputs/phase3_normal/{CANCER}_normal"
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

# ── 断点续跑 ──
completed_genes = set()
is_resume = os.path.exists(OUTPUT_PRED) and os.path.getsize(OUTPUT_PRED) > 0
if is_resume:
    try:
        existing = pd.read_csv(OUTPUT_PRED, sep="\t")
        completed_genes = set(existing["gene_id"].astype(str))
        print(f"[{datetime.now().strftime('%H:%M:%S')}] RESUME: {len(completed_genes)} genes already done")
    except Exception:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] WARN: failed to read existing, starting fresh")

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
print(f"[{START_TIME.strftime('%H:%M:%S')}] normal_train: cancer={CANCER}, device={device}")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Output → {OUTPUT_DIR}/")
print(f"[{START_TIME.strftime('%H:%M:%S')}] Gene list → {GENE_LIST_PATH}")


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.leaky_relu = nn.LeakyReLU(0.01)

    def forward(self, x):
        residual = x
        out = self.leaky_relu(self.conv1(x))
        out = self.conv2(out)
        out += residual
        out = self.leaky_relu(out)
        return out


class AdaptiveRegressionCNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        out_channels_conv1 = max(1, min(64, input_size // 10))
        out_channels_conv2 = max(1, min(32, input_size // 20))
        self.conv1 = nn.Conv1d(1, out_channels_conv1, kernel_size=3, padding=1)
        self.resblock1 = ResidualBlock(out_channels_conv1)
        self.conv2 = nn.Conv1d(out_channels_conv1, out_channels_conv2, kernel_size=3, padding=1)
        self.resblock2 = ResidualBlock(out_channels_conv2)
        self.leaky_relu = nn.LeakyReLU(0.01)
        self._to_linear = None
        self._calculate_to_linear(input_size)
        self.fc1 = nn.Linear(self._to_linear, 512)
        self.fc2 = nn.Linear(512, 1)

    def _calculate_to_linear(self, L):
        x = torch.randn(1, 1, L)
        x = self.leaky_relu(self.conv1(x))
        x = self.resblock1(x)
        x = self.leaky_relu(self.conv2(x))
        x = self.resblock2(x)
        self._to_linear = x.numel() // x.size(0)

    def forward(self, x):
        x = self.leaky_relu(self.conv1(x))
        x = self.resblock1(x)
        x = self.leaky_relu(self.conv2(x))
        x = self.resblock2(x)
        x = x.view(x.size(0), -1)
        x = self.leaky_relu(self.fc1(x))
        x = self.fc2(x)
        return x


def cross_validation(model_class, x, y, patience, epochs, device, n_splits=5):
    """五折交叉验证，返回 (mean_r2, [fold1..fold5], best_state_dict, best_fold_idx)"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    r2_scores = []
    best_fold_r2 = -float('inf')
    best_fold_idx = 0
    best_fold_state = None

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(x)):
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

        pbar = tqdm(range(epochs), desc=f"Fold {fold_idx+1}/{n_splits}", leave=False)
        for epoch in pbar:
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
                        pbar.set_postfix({"train": f"{train_loss.item():.4f}",
                                          "val": f"{val_loss.item():.4f}",
                                          "best": f"{best_val_loss:.4f}",
                                          "stop@": epoch})
                        pbar.close()
                        break

            pbar.set_postfix({"train": f"{train_loss.item():.4f}",
                              "val": f"{val_loss.item():.4f}",
                              "best": f"{best_val_loss:.4f}",
                              "pat": f"{patience_count}/{patience}"})
        else:
            pbar.close()

        model.eval()
        with torch.no_grad():
            y_pred = model(x_val)
            last_pre = [i[0] for i in y_pred.cpu().numpy().tolist()]
            last_val = [i[0] for i in y_val.cpu().numpy().tolist()]
            r = pearsonr(last_pre, last_val)
            fold_r2 = round(r[0] ** 2, 6)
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

# ── 筛选正常样本 (TCGA 样本类型代码 11) ──
exp_cols = list(BRCA_exp.columns[1:])
normal_exp_cols = [
    c for c in exp_cols
    if len(c.split('-')) >= 4 and c.split('-')[3][:2] == '11'
]
meth_cols = list(BRCA_meth.columns[1:])
normal_meth_cols = [
    c for c in meth_cols
    if len(c.split('-')) >= 4 and c.split('-')[3][:2] == '11'
]
print(f"[{datetime.now().strftime('%H:%M:%S')}] Normal samples: {len(normal_exp_cols)} (exp), {len(normal_meth_cols)} (meth)")

BRCA_exp = BRCA_exp[["Unnamed: 0"] + normal_exp_cols]
BRCA_meth = BRCA_meth[["Unnamed: 0"] + normal_meth_cols]

# ── 准备矩阵 ──
BRCA_meth_index = BRCA_meth["Unnamed: 0"]
BRCA_meth = BRCA_meth.drop("Unnamed: 0", axis=1)
BRCA_meth.index = list(BRCA_meth_index)
BRCA_exp_index = list(BRCA_exp["Unnamed: 0"])
BRCA_exp = BRCA_exp.drop(["Unnamed: 0"], axis=1)
BRCA_exp.index = BRCA_exp_index
need_BRCA_exp_t = BRCA_exp.T

print(f"[{datetime.now().strftime('%H:%M:%S')}] Data loaded. {len(gene_list)} genes total, {len(completed_genes)} already done.")
print(f"[{datetime.now().strftime('%H:%M:%S')}] Gene list path: {GENE_LIST_PATH}")
all_genes = list(gene_list["x"])
remaining = [g for g in all_genes if g not in completed_genes]
print(f"[{datetime.now().strftime('%H:%M:%S')}] Genes to process: {len(remaining)}")
pred_f = open(OUTPUT_PRED, 'a')
if not is_resume:
    pred_f.write("gene_id\tfold1_r2\tfold2_r2\tfold3_r2\tfold4_r2\tfold5_r2\tmean_r2\n")
    pred_f.flush()

results = []

for gene_i, i in enumerate(tqdm(remaining), start=1):
    save_progress(PROGRESS_FILE, {
        "gene_id": i,
        "gene_index": gene_i,
        "genes_total": len(all_genes),
        "genes_done": len(completed_genes) + gene_i - 1,
        "genes_remaining": len(remaining) - gene_i + 1,
        "stage": "gene_running",
        "updated_at": datetime.now().isoformat(timespec="seconds")
    })

    gene_name = promoter_range.loc[promoter_range["gene name"] == i]
    if len(gene_name) != 1:
        save_progress(PROGRESS_FILE, {
            "gene_id": i,
            "gene_index": gene_i,
            "genes_total": len(all_genes),
            "genes_done": len(completed_genes) + gene_i,
            "genes_remaining": len(remaining) - gene_i,
            "stage": "gene_skipped_no_promoter_match",
            "updated_at": datetime.now().isoformat(timespec="seconds")
        })
        continue

    need_BRCA_meth_range = BRCA_meth_range.loc[
        BRCA_meth_range["seqnames"] == list(gene_name["chrID"])[0]
    ]
    need_BRCA_meth_range_index = need_BRCA_meth_range["Unnamed: 0"]
    need_BRCA_meth_range = need_BRCA_meth_range.drop("Unnamed: 0", axis=1)
    need_BRCA_meth_range.index = list(need_BRCA_meth_range_index)

    gene_start = int(gene_name["start"].iloc[0])
    gene_end = int(gene_name["end"].iloc[0])
    need_cpg = {}
    for ii in range(len(need_BRCA_meth_range)):
        pos = int(need_BRCA_meth_range.iloc[ii, 1])
        if pos <= gene_end + WINDOW_BP and pos >= gene_start - WINDOW_BP:
            need_cpg[need_BRCA_meth_range.iloc[ii, 5]] = pos

    if not need_cpg:
        save_progress(PROGRESS_FILE, {
            "gene_id": i,
            "gene_index": gene_i,
            "genes_total": len(all_genes),
            "genes_done": len(completed_genes) + gene_i,
            "genes_remaining": len(remaining) - gene_i,
            "stage": "gene_skipped_no_cpg",
            "updated_at": datetime.now().isoformat(timespec="seconds")
        })
        continue

    need_BRCA_meth_sub = BRCA_meth.loc[list(need_cpg.keys())]
    need_BRCA_meth_T = need_BRCA_meth_sub.T
    a = pd.DataFrame(need_BRCA_exp_t[i])

    if len(a.columns) == 1:
        y = need_BRCA_exp_t[i]
        df = pd.concat([need_BRCA_meth_T, y], axis=1)
        data = df.sample(frac=1, random_state=1)
        train_x = data.drop([i], axis="columns").values
        train_y = data[i].values
        x = torch.tensor(train_x).float().unsqueeze(1).to(device)
        y = torch.unsqueeze(torch.tensor(train_y), dim=1).float().to(device)
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
        mean_r2, folds, best_state, best_fold_idx = cross_validation(
            AdaptiveRegressionCNN, x, y, patience=90, epochs=700, device=device
        )
        results.append((i, folds, mean_r2))
        pred_f.write(f"{i}\t" + "\t".join(str(v) for v in folds) + f"\t{mean_r2}\n")
        pred_f.flush()
        model_path = f"{MODEL_DIR}/{i}.pth"
        torch.save({"gene": i, "fold": best_fold_idx, "r2": folds[best_fold_idx],
                      "state_dict": best_state, "input_size": x.shape[2]}, model_path)
    else:
        best_folds, best_mean, best_state, best_fold_idx = None, -float('inf'), None, 0
        for col_idx in range(len(a.columns)):
            y_col = a.iloc[:, col_idx]
            df = pd.concat([need_BRCA_meth_T, y_col], axis=1)
            data = df.sample(frac=1, random_state=1)
            train_x = data.drop([i], axis="columns").values
            train_y = data[i].values
            x = torch.tensor(train_x).float().unsqueeze(1).to(device)
            y = torch.unsqueeze(torch.tensor(train_y), dim=1).float().to(device)
            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)
            r2_val, folds, cur_state, cur_fold = cross_validation(
                AdaptiveRegressionCNN, x, y, patience=90, epochs=700, device=device
            )
            if r2_val > best_mean:
                best_mean = r2_val
                best_folds = folds
                best_state = cur_state
                best_fold_idx = cur_fold
        if best_folds:
            results.append((i, best_folds, best_mean))
            pred_f.write(f"{i}\t" + "\t".join(str(v) for v in best_folds) + f"\t{best_mean}\n")
            pred_f.flush()
            model_path = f"{MODEL_DIR}/{i}.pth"
            torch.save({"gene": i, "fold": best_fold_idx, "r2": best_folds[best_fold_idx],
                          "state_dict": best_state, "input_size": x.shape[2]}, model_path)

    save_progress(PROGRESS_FILE, {
        "gene_id": i,
        "gene_index": gene_i,
        "genes_total": len(all_genes),
        "genes_done": len(completed_genes) + gene_i,
        "genes_remaining": len(remaining) - gene_i,
        "stage": "gene_done",
        "updated_at": datetime.now().isoformat(timespec="seconds")
    })

# ── 去重排序 ──
pred_f.close()
raw = pd.read_csv(OUTPUT_PRED, sep="\t")
raw = raw.drop_duplicates(subset="gene_id").sort_values("gene_id")
raw.to_csv(OUTPUT_PRED, sep="\t", index=False)
n_completed = len(raw)
n_failed = len(all_genes) - n_completed

# ── 汇总 ──
r2_values = raw["mean_r2"].tolist()
elapsed_h = round((datetime.now() - START_TIME).total_seconds() / 3600, 2)

summary = {
    "experiment": "DeepMethyGene_normal",
    "cancer": CANCER,
    "figure": "Fig 2A",
    "gene_list_path": GENE_LIST_PATH,
    "n_genes_total": len(all_genes),
    "n_genes_completed": n_completed,
    "n_genes_failed": n_failed,
    "n_normal_samples_exp": len(normal_exp_cols),
    "n_normal_samples_meth": len(normal_meth_cols),
    "window_bp": WINDOW_BP,
    "mean_r2": round(np.mean(r2_values), 4),
    "median_r2": round(np.median(r2_values), 4),
    "std_r2": round(np.std(r2_values), 4),
    "max_r2": round(max(r2_values), 4),
    "min_r2": round(min(r2_values), 4),
    "wilcoxon_p_value_vs_DeepMethyGene": None,
    "wall_clock_hours": elapsed_h,
    "device": str(device),
    "date_completed": datetime.now().strftime("%Y-%m-%d"),
    "assignee": "",
    "notes": f"Normal samples only (code 11); {len(normal_exp_cols)} samples; 1Mb window; gene_list={os.path.basename(GENE_LIST_PATH)}; {'resumed' if is_resume else 'fresh'}"
}

with open(OUTPUT_SUMMARY, 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"\n[{'='*50}]")
print(f"  normal_train ({CANCER}) completed.")
print(f"  Normal samples: {len(normal_exp_cols)}")
print(f"  Genes: {n_completed}/{len(all_genes)} (failed: {n_failed})")
print(f"  Mean R²: {summary['mean_r2']:.4f}  |  Median: {summary['median_r2']:.4f}")
print(f"  Wall clock: {elapsed_h:.1f} h")
print(f"  Output: {OUTPUT_DIR}/")
print(f"[{'='*50}]")
