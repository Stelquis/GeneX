# =========================================================
# DeepMethyGene R 环境安装脚本
# Ubuntu 24.04 + R 4.6 + Bioconductor 3.23
# =========================================================

set -Eeuo pipefail

export DEBIAN_FRONTEND=noninteractive

CRAN_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/CRAN/"
BIOC_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/bioconductor"

R_LIBS_SITE="/opt/R/site-library"

export R_LIBS_SITE
export R_LIBS=""
export R_LIBS_USER=""

echo "========== 安装 R 环境 =========="

# =========================================================
# 安装 R
# =========================================================

apt-get update -qq

apt-get install -y -qq --no-install-recommends \
    ca-certificates curl gnupg

curl -fsSL \
    https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
    | gpg --dearmor \
    > /usr/share/keyrings/cran.gpg

echo \
"deb [signed-by=/usr/share/keyrings/cran.gpg] \
https://cloud.r-project.org/bin/linux/ubuntu noble-cran40/" \
> /etc/apt/sources.list.d/cran-r.list

apt-get update -qq

apt-get install -y -qq --no-install-recommends \
    r-base \
    r-base-dev

# =========================================================
# 系统依赖
# =========================================================

echo "========== 安装系统依赖 =========="

apt-get install -y -qq --no-install-recommends \
    build-essential \
    gfortran \
    cmake \
    pkg-config \
    git \
    libcurl4-openssl-dev \
    libssl-dev \
    libxml2-dev \
    libgit2-dev \
    libgsl-dev \
    libudunits2-dev \
    libbz2-dev \
    liblzma-dev \
    libpcre2-dev \
    libpng-dev \
    libjpeg-dev \
    libtiff-dev \
    libfontconfig1-dev \
    libharfbuzz-dev \
    libfribidi-dev \
    libfreetype6-dev \
    libx11-dev \
    libxt-dev \
    libicu-dev \
    libopenblas-dev \
    liblapack-dev \
    libhdf5-dev \
    libcairo2-dev \
    libglpk-dev \
    libmagick++-dev \
    libsqlite3-dev \
    libuv1-dev

# =========================================================
# 清理并初始化 R 库
# =========================================================

echo "========== 初始化 R 库 =========="

rm -rf /opt/R

mkdir -p "${R_LIBS_SITE}"

echo ".libPaths('${R_LIBS_SITE}')" >> /etc/R/Rprofile.site

# =========================================================
# 安装 R 包
# =========================================================

echo "========== 安装 R 包 =========="

cat >/tmp/install_r.R <<'EOF'

options(
    repos = c(CRAN = Sys.getenv("CRAN_MIRROR")),
    BioC_mirror = Sys.getenv("BIOC_MIRROR"),
    timeout = 7200,
    Ncpus = max(1, parallel::detectCores() - 1),
    install.packages.compile.from.source = "always"
)

Sys.setenv(
    MAKEFLAGS = paste0("-j", max(1, parallel::detectCores() - 1)),
    R_BUILD_VIGNETTES = "false",
    R_INSTALL_STAGED = "false"
)

.libPaths(Sys.getenv("R_LIBS_SITE"))

deps <- c("Depends", "Imports", "LinkingTo")

install_pkg <- function(pkgs, bioc = FALSE) {

    for (pkg in pkgs) {

        cat(sprintf("安装: %s\n", pkg))

        tryCatch({

            if (bioc) {

                BiocManager::install(
                    pkg,
                    ask = FALSE,
                    update = FALSE,
                    force = TRUE,
                    dependencies = deps,
                    quiet = TRUE
                )

            } else {

                install.packages(
                    pkg,
                    dependencies = deps,
                    type = "source",
                    quiet = TRUE
                )
            }

            if (!requireNamespace(pkg, quietly = TRUE)) {
                stop(pkg)
            }

        }, error = function(e) {

            stop(sprintf(
                "\n包安装失败: %s\n%s\n",
                pkg,
                conditionMessage(e)
            ))
        })
    }
}

# =========================================================
# BiocManager
# =========================================================

install.packages(
    "BiocManager",
    quiet = TRUE
)

# =========================================================
# CRAN 包
# =========================================================

cran_pkgs <- c(
    "Rcpp",
    "jsonlite",
    "remotes",
    "data.table",
    "glmnet",
    "R.methodsS3",
    "R.oo",
    "R.utils",
    "XML",
    "matrixStats",
    "foreach",
    "doParallel"
)

install_pkg(cran_pkgs)

# =========================================================
# Bioconductor 核心包
# =========================================================

bioc_core <- c(
    "Biobase",
    "GenomicRanges",
    "IRanges",
    "S4Vectors",
    "GenomeInfoDb",
    "BiocGenerics",
    "AnnotationDbi",
    "DelayedArray",
    "SummarizedExperiment"
)

install_pkg(bioc_core, TRUE)

# =========================================================
# 450K 甲基化生态
# =========================================================

methylation_pkgs <- c(
    "IlluminaHumanMethylation450kmanifest",
    "IlluminaHumanMethylation450kanno.ilmn12.hg19",
    "minfi",
    "REMP"
)

install_pkg(methylation_pkgs, TRUE)

# =========================================================
# ChAMP 依赖 (可选，DeepMethyGene 不需要)
# =========================================================

# champ_deps <- c(
#     "impute",
#     "limma",
#     "sva",
#     "missMethyl",
#     "DMRcate",
#     "Gviz",
#     "biovizBase",
#     "Hmisc"
# )
#
# install_pkg(champ_deps, TRUE)
#
# # =========================================================
# # 安装 ChAMP
# # =========================================================
#
# cat("安装: ChAMP\n")
#
# tryCatch({
#
#     BiocManager::install(
#         "ChAMP",
#         ask = FALSE,
#         update = FALSE,
#         force = TRUE,
#         dependencies = deps,
#         quiet = TRUE
#     )
#
# }, error = function(e) {
#
#     remotes::install_github(
#         "YuanTian1991/ChAMP",
#         upgrade = "never",
#         quiet = TRUE
#     )
# })
#
# if (!requireNamespace("ChAMP", quietly = TRUE)) {
#     stop("ChAMP 安装失败")
# }
#
# # =========================================================
# # 可选 legacy 包
# # =========================================================
#
# try(
#     BiocManager::install(
#         "IlluminaHumanMethylation450k.db",
#         ask = FALSE,
#         update = FALSE,
#         quiet = TRUE
#     ),
#     silent = TRUE
# )

# =========================================================
# 验证
# =========================================================

cat("\n========== 安装验证 ==========\n")

verify <- c(
    "jsonlite",
    "data.table",
    "glmnet",
    "R.utils",
    "GenomicRanges",
    "REMP",
    "IlluminaHumanMethylation450kmanifest",
    "IlluminaHumanMethylation450kanno.ilmn12.hg19",
    "minfi"
    # "ChAMP"
)

failed <- c()

for (pkg in verify) {

    if (requireNamespace(pkg, quietly = TRUE)) {

        cat(sprintf("[OK] %s\n", pkg))

    } else {

        failed <- c(failed, pkg)

        cat(sprintf("[失败] %s\n", pkg))
    }
}

if (length(failed) > 0) {

    cat("\n以下包安装失败:\n")
    print(failed)

    quit(status = 1)
}

cat("\nR 环境安装完成\n")

EOF

CRAN_MIRROR="${CRAN_MIRROR}" \
BIOC_MIRROR="${BIOC_MIRROR}" \
R_LIBS_SITE="${R_LIBS_SITE}" \
Rscript /tmp/install_r.R

# =========================================================
# 清理缓存
# =========================================================

echo "========== 清理缓存 =========="

rm -rf /tmp/*.tar.gz
rm -rf /tmp/downloaded_packages

apt-get clean

rm -rf /var/lib/apt/lists/*

echo "========== 全部完成 =========="