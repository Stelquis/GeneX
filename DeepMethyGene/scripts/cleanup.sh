# =========================================================
# DeepMethyGene 实验结束清理脚本
# =========================================================
#
# 用法: bash scripts/cleanup.sh [癌种]
#   bash scripts/cleanup.sh          # 清理所有癌种
#   bash scripts/cleanup.sh BRCA     # 只清理 BRCA
#   bash scripts/cleanup.sh COAD     # 只清理 COAD
#
# 删除内容:
#   - Cancer_Data/<癌种>/ 中的大体积数据文件 (CSV / RData)
#   - 中间产物 (step1/step2 Rdata, 原始下载)
#   - Python 缓存 (__pycache__)
#   - R 历史文件 (.Rhistory, .RData)
#
# 保留内容:
#   - 模型运行结果 (result_r/)
#   - 模型代码 (Model/)
#   - 预处理脚本 (Cancer_Data/*.R)
#   - 静态数据 (gene_list.csv, hg19_promoter.txt)
#
# 重新开始:
#   bash scripts/download_and_preprocess.sh BRCA

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
CANCER_DIR="${PROJECT_DIR}/DeepMethyGene/data/Cancer_Data"

CANCER="${1:-}"

echo "=========================================="
echo "  DeepMethyGene 清理"
echo "=========================================="

# ── 确定要清理的癌种列表 ──
if [ -n "${CANCER}" ]; then
    STUDIES=("${CANCER}")
else
    STUDIES=(BRCA COAD GBM LUAD)
    echo "清理所有癌种: ${STUDIES[*]}"
fi

# ── 清理每个癌种子目录 ──
for STUDY in "${STUDIES[@]}"; do
    DATA_DIR="${CANCER_DIR}/${STUDY}"

    if [ ! -d "${DATA_DIR}" ]; then
        echo "[跳过] ${DATA_DIR}/ 不存在"
        continue
    fi

    echo ""
    echo "--- 清理 ${STUDY} ---"
    BEFORE=$(du -sh "${DATA_DIR}" 2>/dev/null | cut -f1)

    # 删除大体积数据文件
    rm -fv "${DATA_DIR}/${STUDY}_data_meth.csv"
    rm -fv "${DATA_DIR}/${STUDY}_data_meth_range.csv"
    rm -fv "${DATA_DIR}/need_gene_exp_${STUDY}.csv"
    rm -fv "${DATA_DIR}/${STUDY}.data.Rdata"
    rm -fv "${DATA_DIR}/probe.per.promoter_${STUDY}.Rdata"

    # 删除原始下载 (如有残留)
    rm -fv "${DATA_DIR}/HumanMethylation450_${STUDY}" 2>/dev/null || true
    rm -fv "${DATA_DIR}/HiSeqV2_${STUDY}" 2>/dev/null || true

    # 删除中间产物 (如有残留)
    rm -fv "${DATA_DIR}/step1_meth_m.Rdata"
    rm -fv "${DATA_DIR}/step2_imputed.Rdata"
    rm -fv "${DATA_DIR}/step2a_imputed.Rdata"

    AFTER=$(du -sh "${DATA_DIR}" 2>/dev/null | cut -f1)
    echo "${STUDY}/: ${BEFORE} → ${AFTER}"
done

# ── 删除共享的 NCBI 基因信息 ──
rm -fv "${CANCER_DIR}/Homo_sapiens.gene_info" 2>/dev/null || true

# ── Python 缓存 ──
echo ""
echo "--- 删除 Python 缓存 ---"
find "${PROJECT_DIR}/DeepMethyGene" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "${PROJECT_DIR}/DeepMethyGene" -type f -name "*.pyc" -delete 2>/dev/null || true
echo "[OK] Python 缓存已清理"

# ── R 临时文件 ──
echo ""
echo "--- 删除 R 临时文件 ---"
find "${PROJECT_DIR}/DeepMethyGene" -type f -name ".Rhistory" -delete 2>/dev/null || true
find "${PROJECT_DIR}/DeepMethyGene" -type f -name ".RData" -delete 2>/dev/null || true
echo "[OK] R 临时文件已清理"

# ── 完成 ──
echo ""
echo "=========================================="
echo "  清理完成"
echo "=========================================="
echo ""
echo "模型结果已保留在 result_r/"
echo ""
echo "重新获取数据并开始实验:"
echo "  bash scripts/download_and_preprocess.sh BRCA"
echo ""
