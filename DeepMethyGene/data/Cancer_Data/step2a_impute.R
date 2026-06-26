# =========================================================
# Step 2a: REMP 缺失值填补
# =========================================================
#
# 从 step1 产物中提取待填补的 cg 探针子集，
# 释放 meth.m 大矩阵后运行 grooMethy KNN 填补。
#
# REMP 通过探针数量判断芯片类型 (>27578 才是 450K)，
# 若待填补的 cg 探针数不足，则混入部分无缺失探针作为填充。
#
# 输入: step1_meth_m.Rdata
# 输出: step2a_imputed.Rdata (impute_idx, imputed)
#
# 用法: cd Cancer_Data/<癌种>/ && Rscript ../step2a_impute.R

library(REMP)

load("step1_meth_m.Rdata")  # meth.m, percent.na, n

cat("\n")
cat("==========================================\n")
cat("  [2a/3] Step 2a: REMP 缺失值填补\n")
cat("==========================================\n\n")

# ---- 筛选待填补探针 ----
impute.ind <- percent.na != 0 & percent.na <= 0.2

# 仅保留 cg 前缀的标准 450K 探针 (ch/rs 等会导致 REMP 误判芯片类型)
all_impute_idx <- which(impute.ind)
cg_idx <- grep("^cg", rownames(meth.m)[all_impute_idx])
impute_idx <- all_impute_idx[cg_idx]

cat(sprintf("待填补探针: %d cg / %d 跳过 (ch/rs)\n",
    length(impute_idx), length(all_impute_idx) - length(impute_idx)))

# ---- REMP 探针数检测：需 >27578 才能正确识别为 450K ----
GROOMETHY_THRESHOLD <- 27800L
filler_idx <- integer(0)
need_filler <- FALSE

if (length(impute_idx) < GROOMETHY_THRESHOLD) {
  need_filler <- TRUE

  # 从完全无缺失的 cg 探针中随机采样作为填充
  complete_idx <- which(percent.na == 0)
  cg_complete <- grep("^cg", rownames(meth.m)[complete_idx])
  complete_cg_idx <- complete_idx[cg_complete]

  n_needed <- GROOMETHY_THRESHOLD - length(impute_idx)
  set.seed(42)
  filler_idx <- sample(complete_cg_idx, min(n_needed, length(complete_cg_idx)))

  cat(sprintf("探针数(%d) < 450K 阈值(%d), 混入 %d 个无缺失探针作为填充\n",
      length(impute_idx), GROOMETHY_THRESHOLD, length(filler_idx)))
}

# ---- 提取合并子集后释放 meth.m ----
groo_idx <- c(impute_idx, filler_idx)
impute_subset <- meth.m[groo_idx, , drop = FALSE]
# 标记哪些行是真正需要填补的 (前 length(impute_idx) 行)
impute_mask <- seq_len(length(impute_idx))
rm(meth.m, percent.na, n); invisible(gc())
cat("已释放 meth.m\n")

# ---- grooMethy ----
temp <- grooMethy(impute_subset, verbose = TRUE)
all_imputed <- getM(temp)

# 只保留原始待填补探针的填补结果
imputed <- all_imputed[impute_mask, , drop = FALSE]
rm(temp, impute_subset, all_imputed); invisible(gc())

# ---- 保存 ----
save(impute_idx, imputed, file = "step2a_imputed.Rdata")
cat(sprintf("\n[OK] step2a_imputed.Rdata (%.0f MB)\n",
    file.size("step2a_imputed.Rdata") / 1e6))
