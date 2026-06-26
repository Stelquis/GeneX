# =========================================================
# DeepMethyGene 最小 R 依赖安装
# =========================================================
#
# 本脚本仅安装 DeepMethyGene 项目实际需要的 R 包。
# 比 scripts/R.sh (Docker 构建用) 更精简：
#   - 不含 Rcpp/jsonlite/remotes/XML/matrixStats/foreach/doParallel 等辅助包
#   - 不含 Biobase/IRanges/S4Vectors/SummarizedExperiment 等 Bioc 上游 (由依赖链自动拉取)
#   - 不含 minfi/450kmanifest (仅预处理填补时需要，模型不需要)
#   - 不含 ChAMP (完全无关)
#
# 适用场景：已有 R 4.6+，仅需安装 DeepMethyGene 项目运行时依赖
# 完整 Docker 构建请使用 scripts/R.sh

cat("===========================================\n")
cat("DeepMethyGene R 依赖安装 (最小集)\n")
cat("===========================================\n\n")

# 设置 CRAN 镜像
options(repos = c(CRAN = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/"))

# =========================================================
# CRAN 包 (DeepMethyGene 直接依赖)
# =========================================================

required_packages <- c(
    "data.table",   # 高性能数据读写 (geneEXPLORE + 预处理)
    "glmnet",       # Elastic Net 回归 (geneEXPLORE)
    "R.utils"       # gzip 解压 (geneEXPLORE + 预处理)
)

cat("安装 CRAN 包...\n")
install.packages(required_packages, quiet = TRUE)
cat("CRAN 包安装完成\n\n")

# =========================================================
# BiocManager
# =========================================================

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    cat("安装 BiocManager...\n")
    install.packages("BiocManager", repos = "https://mirrors.tuna.tsinghua.edu.cn/CRAN/")
}

# 设置 Bioconductor 镜像
options(BioC_mirror = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor")

# =========================================================
# Bioconductor 包 (DeepMethyGene 直接依赖)
# =========================================================

cat("安装 Bioconductor 包...\n")
bioc_packages <- c(
    "GenomicRanges",                              # 基因组区间操作
    "REMP",                                       # 甲基化缺失值填补 (仅预处理)
    "IlluminaHumanMethylation450kanno.ilmn12.hg19" # 450K 探针注释 (仅预处理)
)

for (pkg in bioc_packages) {
    cat(sprintf("  安装 %s...\n", pkg))
    tryCatch({
        BiocManager::install(pkg, ask = FALSE, update = FALSE,
            dependencies = c("Depends", "Imports", "LinkingTo"))
        cat(sprintf("  %s 安装成功\n", pkg))
    }, error = function(e) {
        cat(sprintf("  %s 安装失败: %s\n", pkg, conditionMessage(e)))
    })
}

cat("\n===========================================\n")
cat("安装完成\n")
cat("===========================================\n")
