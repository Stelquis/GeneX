# =========================================================
# Step 3: 表达对齐 + 注释 + 导出
# =========================================================
#
# 加载基因表达数据与填补后甲基化数据，
# 样本对齐 → 探针基因组注释 → 同义词搜索 →
# 探针-启动子映射 → 导出模型输入 CSV。
#
# 输入: HiSeqV2_<STUDY>, step2_imputed.Rdata, hg19_promoter.txt
# 输出: <study>.data.Rdata, probe.per.promoter_<study>.Rdata,
#       <study>_data_meth.csv, <study>_data_meth_range.csv,
#       need_gene_exp_<study>.csv
#
# 用法: cd Cancer_Data/<癌种>/ && Rscript ../step3_finalize.R <癌种>

library(data.table)
library(IlluminaHumanMethylation450kanno.ilmn12.hg19)
library(GenomicRanges)

args <- commandArgs(trailingOnly = TRUE)
study <- if (length(args) >= 1) args[1] else "BRCA"

cat("\n")
cat("==========================================\n")
cat(sprintf("  [3/3] Step 3: 表达对齐 + 注释 + 导出 (%s)\n", study))
cat("==========================================\n\n")

# ---- 3.1 基因表达 ----
cat("--- 3.1 加载基因表达数据 ---\n")
gene.exp0 <- read.table(paste0("HiSeqV2_", study),
    header = TRUE, row.names = 1, check.names = FALSE)
cat(sprintf("  表达矩阵: %d 基因 x %d 样本\n", nrow(gene.exp0), ncol(gene.exp0)))

gene.exp.mean <- rowMeans(gene.exp0)
cat(sprintf("  低表达 (mean<=1): %d\n", sum(gene.exp.mean <= 1)))
high.gene.exp <- gene.exp0[gene.exp.mean > 1, ]
rm(gene.exp0); invisible(gc())

# ---- 3.2 甲基化 ----
cat("--- 3.2 加载填补后甲基化数据 ---\n")
load("step2_imputed.Rdata")  # meth.m.imputed.no.na

# ---- 3.3 样本对齐 ----
cat("--- 3.3 对齐样本 ---\n")
common_samples <- intersect(colnames(meth.m.imputed.no.na), colnames(high.gene.exp))
cat(sprintf("  共同样本: %d\n", length(common_samples)))
meth0 <- meth.m.imputed.no.na[, common_samples]
gene.exp <- high.gene.exp[, common_samples]
rm(meth.m.imputed.no.na, high.gene.exp); invisible(gc())

# ---- 3.4 探针注释 ----
cat("--- 3.4 探针基因组注释 (450K hg19) ---\n")
probe <- getAnnotation(IlluminaHumanMethylation450kanno.ilmn12.hg19, what = "Locations")
probe.range <- GRanges(
    seqnames = probe$chr,
    ranges   = IRanges(probe$pos, width = 1, names = rownames(probe)),
    strand   = probe$strand,
    name     = rownames(probe)
)
id <- match(rownames(meth0), names(probe.range))
sort.non.na.id <- sort(id[!is.na(id)])
meth.range <- probe.range[sort.non.na.id]
meth <- meth0[names(meth.range), ]
rm(meth0, probe, probe.range); invisible(gc())

# ---- 3.5 同义词搜索 ----
cat("--- 3.5 同义词搜索 ---\n")
promoter <- read.delim("../hg19_promoter.txt")
promoter.range <- GRanges(
    seqnames = promoter$chrID,
    ranges   = IRanges(start = promoter$start, end = promoter$end),
    strand   = promoter$strand,
    gene.name = promoter$gene.name
)
source("../synonym_search.R")
syn.name <- synonym.search(promoter.range$gene.name, rownames(gene.exp))
gene.exp <- as.matrix(gene.exp)
rownames(gene.exp) <- syn.name

# ---- 3.6 保存 RData ----
cat(sprintf("--- 3.6 保存 %s.data.Rdata ---\n", study))
data <- list(meth = meth, gene.exp = gene.exp, meth.range = meth.range)
save(data, file = paste0(study, ".data.Rdata"))
cat(sprintf("  [OK] %s.data.Rdata (%.1f GB)\n", study,
    file.size(paste0(study, ".data.Rdata")) / 1e9))

# ---- 3.7 探针-启动子映射 ----
cat("--- 3.7 探针-启动子映射 (mclapply) ---\n")
probe.range <- data$meth.range
ids <- unique(subjectHits(findOverlaps(probe.range, promoter.range)))
sids <- sort(ids)
library(parallel)
probe.per.promoter <- mclapply(1:length(sids), function(curi) {
    num <- sids[curi]
    probe.range[queryHits(findOverlaps(probe.range, promoter.range[num]))]
}, mc.cores = min(20, detectCores()))
names(probe.per.promoter) <- promoter$gene.name[sids]
save(probe.per.promoter, file = paste0("probe.per.promoter_", study, ".Rdata"))
cat(sprintf("  [OK] probe.per.promoter_%s.Rdata (%.1f MB)\n", study,
    file.size(paste0("probe.per.promoter_", study, ".Rdata")) / 1e6))

# ---- 3.8 导出 CSV (Python 模型输入) ----
cat("--- 3.8 导出 CSV ---\n")

write.csv(data$meth, paste0(study, "_data_meth.csv"))
cat(sprintf("  [OK] %s_data_meth.csv (%d x %d)\n",
    study, nrow(data$meth), ncol(data$meth)))

write.csv(as.data.frame(data$meth.range), paste0(study, "_data_meth_range.csv"))
cat(sprintf("  [OK] %s_data_meth_range.csv (%d 行)\n",
    study, length(data$meth.range)))

write.csv(data$gene.exp, paste0("need_gene_exp_", study, ".csv"))
cat(sprintf("  [OK] need_gene_exp_%s.csv (%d x %d)\n",
    study, nrow(data$gene.exp), ncol(data$gene.exp)))

# ---- 统计 ----
gene.list2 <- promoter.range$gene.name[
    promoter.range$gene.name %in% rownames(data$gene.exp)]
gene.list2 <- gene.list2[gene.list2 %in% names(probe.per.promoter)]
cat(sprintf("\n模型中可用基因: %d\n", length(gene.list2)))

cat("\n==========================================\n")
cat("  Step 3 完成\n")
cat("==========================================\n")
