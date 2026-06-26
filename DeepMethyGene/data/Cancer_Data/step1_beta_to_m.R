# =========================================================
# Step 1: Beta → M 值转换
# =========================================================
#
# 加载原始甲基化数据，将 Beta 值转换为 M 值，统计缺失率。
#
# 输入: HumanMethylation450_<STUDY> (原始 TCGA 下载)
# 输出: step1_meth_m.Rdata (meth.m, percent.na, n)
#
# 用法: cd Cancer_Data/<癌种>/ && Rscript ../step1_beta_to_m.R <癌种>

library(data.table)

args <- commandArgs(trailingOnly = TRUE)
study <- if (length(args) >= 1) args[1] else "BRCA"

cat("\n")
cat("==========================================\n")
cat(sprintf("  [1/3] Step 1: Beta → M 值转换 (%s)\n", study))
cat("==========================================\n\n")

# ---- 加载数据 ----
cat(sprintf("加载 HumanMethylation450_%s ...\n", study))
meth.beta <- fread(paste0("HumanMethylation450_", study),
    header = TRUE, check.names = FALSE)
sj.names <- read.table(paste0("HumanMethylation450_", study),
    header = FALSE, row.names = 1, check.names = FALSE,
    nrows = 1, stringsAsFactors = FALSE)[1, ]

meth.beta <- data.frame(meth.beta)
rownames(meth.beta) <- meth.beta[, 1]
meth.beta <- meth.beta[, -1]
colnames(meth.beta) <- sj.names

cat(sprintf("  甲基化矩阵: %d 探针 x %d 样本\n", nrow(meth.beta), ncol(meth.beta)))

# ---- Beta → M 值 ----
cat("转换 Beta → M ...\n")
meth.m <- log2(meth.beta / (1 - meth.beta))
rm(meth.beta); invisible(gc())

# 处理边界值: beta=1 → M=Inf, beta=0 → M=-Inf
meth.m[meth.m == Inf]  <- 10
meth.m[meth.m == -Inf] <- -10

# ---- 缺失率 ----
cat("计算缺失率 ...\n")
n <- ncol(meth.m)
percent.na <- apply(meth.m, 1, function(x) sum(is.na(x)) / n)
cat(sprintf("  完全无缺失: %d / %d (%.1f%%)\n",
    sum(percent.na == 0), length(percent.na),
    100 * sum(percent.na == 0) / length(percent.na)))

# ---- 保存 ----
save(meth.m, percent.na, n, file = "step1_meth_m.Rdata")
cat(sprintf("\n[OK] step1_meth_m.Rdata (%.1f GB)\n",
    file.size("step1_meth_m.Rdata") / 1e9))
