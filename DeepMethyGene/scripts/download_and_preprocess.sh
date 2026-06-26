#!/usr/bin/env bash
# =========================================================
# DeepMethyGene 数据下载 + 预处理 完整流程
# =========================================================
#
# 用法: bash scripts/download_and_preprocess.sh <癌种>
#   bash scripts/download_and_preprocess.sh BRCA
#   bash scripts/download_and_preprocess.sh COAD
#   bash scripts/download_and_preprocess.sh GBM
#   bash scripts/download_and_preprocess.sh LUAD
#
# 产物 (在 data/Cancer_Data/<癌种>/ 下):
#   <癌种>_data_meth.csv             甲基化矩阵
#   <癌种>_data_meth_range.csv        探针坐标
#   need_gene_exp_<癌种>.csv          表达矩阵
#   <癌种>.data.Rdata                 geneEXPLORE 用
#   probe.per.promoter_<癌种>.Rdata   探针-启动子映射

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CANCER_DIR="${PROJECT_DIR}/DeepMethyGene/data/Cancer_Data"

STUDY="${1:-BRCA}"
DATA_DIR="${CANCER_DIR}/${STUDY}"

mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

echo "=========================================="
echo "  DeepMethyGene 数据下载 + 预处理"
echo "  癌种: ${STUDY}"
echo "  数据目录: ${DATA_DIR}"
echo "=========================================="

# =========================================================
# 确保 hg19_promoter.txt 符号链接存在
# =========================================================
[ ! -e ../hg19_promoter.txt ] && ln -sf ../../hg19_promoter.txt ../hg19_promoter.txt

# =========================================================
# 1. 下载
# =========================================================
METH_FILE="HumanMethylation450_${STUDY}"
EXPR_FILE="HiSeqV2_${STUDY}"

if [ ! -f "${METH_FILE}" ]; then
    echo "[下载] 甲基化 450K (${STUDY}) ..."
    curl -#L -o "${METH_FILE}.gz" \
        "https://tcga.xenahubs.net/download/TCGA.${STUDY}.sampleMap/HumanMethylation450.gz"
    gunzip "${METH_FILE}.gz"
else
    echo "[跳过] ${METH_FILE} 已存在"
fi

if [ ! -f "${EXPR_FILE}" ]; then
    echo "[下载] 基因表达 HiSeqV2 (${STUDY}) ..."
    curl -#L -o "${EXPR_FILE}.gz" \
        "https://tcga.xenahubs.net/download/TCGA.${STUDY}.sampleMap/HiSeqV2.gz"
    gunzip "${EXPR_FILE}.gz"
else
    echo "[跳过] ${EXPR_FILE} 已存在"
fi

if [ ! -f ../Homo_sapiens.gene_info ]; then
    echo "[下载] NCBI 基因信息 (共享) ..."
    cd ..
    curl -#o Homo_sapiens.gene_info.gz \
        "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
    gunzip Homo_sapiens.gene_info.gz
    cd "${DATA_DIR}"
else
    echo "[跳过] Homo_sapiens.gene_info 已存在 (共享)"
fi

# =========================================================
# 2. 预处理 (从癌种子目录运行，脚本在上级目录)
# =========================================================
echo ""
Rscript ../step1_beta_to_m.R "${STUDY}"
Rscript ../step2a_impute.R
Rscript ../step2b_merge.R
Rscript ../step3_finalize.R "${STUDY}"

# =========================================================
# 3. 清理中间文件
# =========================================================
rm -f \
    "${METH_FILE}" "${EXPR_FILE}" \
    step1_meth_m.Rdata step2_imputed.Rdata step2a_imputed.Rdata

# =========================================================
# 完成
# =========================================================
echo ""
echo "=========================================="
echo "  预处理完成 (${STUDY})"
echo "=========================================="
echo ""
echo "产物:"
ls -lh "${STUDY}"_data_meth.csv "${STUDY}"_data_meth_range.csv \
      "need_gene_exp_${STUDY}.csv" \
      "${STUDY}.data.Rdata" "probe.per.promoter_${STUDY}.Rdata"
echo ""
echo "训练: cd ${PROJECT_DIR}/DeepMethyGene/Model && /opt/venv/bin/python3 DeepMethyGene.py ${STUDY}"
echo "清理: bash scripts/cleanup.sh ${STUDY}"
