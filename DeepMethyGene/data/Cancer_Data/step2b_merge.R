# =========================================================
# Step 2b: 合并填补结果
# =========================================================
#
# 将 grooMethy 填补后的探针与原无缺失探针合并，
# 去除仍有缺失的探针，输出无缺失的 M 值矩阵。
#
# 策略: 不修改 meth.m (避免 copy-on-modify 复制 3.5GB)，
#       子集提取 + rbind 直接构造输出矩阵。
#
# 输入: step1_meth_m.Rdata + step2a_imputed.Rdata
# 输出: step2_imputed.Rdata (meth.m.imputed.no.na)
#
# 用法: cd Cancer_Data/<癌种>/ && Rscript ../step2b_merge.R

cat("\n")
cat("==========================================\n")
cat("  [2b/3] Step 2b: 合并填补结果\n")
cat("==========================================\n\n")

load("step1_meth_m.Rdata")    # meth.m, percent.na, n
load("step2a_imputed.Rdata")  # impute_idx, imputed

# ---- 计算保留行 ----
#   (a) 原本无缺失 (percent.na == 0) 且未在填补列表中
#   (b) 填补后的 cg 探针
keep_original <- which(percent.na == 0)
keep_original <- keep_original[!keep_original %in% impute_idx]
keep_all <- sort(c(keep_original, impute_idx))

cat(sprintf("原始无缺失: %d / 填补: %d / 共保留: %d\n",
    length(keep_original), length(impute_idx), length(keep_all)))

# ---- 构建输出矩阵 (不修改 meth.m) ----
meth.out <- meth.m[keep_original, , drop = FALSE]
colnames(imputed) <- colnames(meth.out)
meth.out <- rbind(meth.out, imputed)
rm(meth.m, imputed, keep_original, impute_idx); invisible(gc())

cat(sprintf("输出矩阵: %d 探针 × %d 样本\n", nrow(meth.out), ncol(meth.out)))

# ---- 校验 ----
any.na <- apply(meth.out, 1, function(x) any(is.na(x)))
if (sum(any.na) > 0) {
    cat(sprintf("仍有缺失的探针: %d / %d\n", sum(any.na), length(any.na)))
}
meth.m.imputed.no.na <- meth.out[!any.na, ]
rm(meth.out); invisible(gc())

# ---- 保存 ----
save(meth.m.imputed.no.na, file = "step2_imputed.Rdata")
cat(sprintf("最终无缺失: %d 探针\n", nrow(meth.m.imputed.no.na)))
cat(sprintf("[OK] step2_imputed.Rdata (%.1f GB)\n",
    file.size("step2_imputed.Rdata") / 1e9))
