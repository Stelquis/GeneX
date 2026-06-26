#!/usr/bin/env bash
# =========================================================
# MoleculeFormer 环境安装脚本
# =========================================================
#
# 用法:
# bash MoleculeFormer/srcipts/setup_MoleculeFormer.sh
# 说明:
#   - 在已有 /opt/venv 虚拟环境基础上安装 MoleculeFormer 所需依赖
#   - 使用 uv 包管理器 (与 Dockerfile 保持一致)
#   - PyTorch、pandas、numpy、scikit-learn 等已在 Dockerfile 中预装
#
# 新增依赖:
#   rdkit            - 分子处理 (SMILES 解析、3D 构象、分子指纹)
#   torch_geometric  - 图神经网络 (GCN、MessagePassing)
#   einops           - EGNN 中的张量重排操作
#   skfp             - 多种分子指纹 (PubChem、MACCS、ECFP 等)
#   networkx         - 图结构辅助操作

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
VENV_PATH="/opt/venv"

echo "=========================================="
echo "  MoleculeFormer 环境安装"
echo "  项目路径: ${PROJECT_DIR}/MoleculeFormer"
echo "  虚拟环境: ${VENV_PATH}"
echo "=========================================="
echo ""

# =========================================================
# 检查虚拟环境是否存在
# =========================================================
if [ ! -d "${VENV_PATH}" ]; then
    echo "[错误] 虚拟环境 ${VENV_PATH} 不存在"
    echo "       请先构建 Docker 镜像或手动创建虚拟环境"
    exit 1
fi

# =========================================================
# 安装 rdkit
# =========================================================
echo "[1/5] 安装 rdkit ..."
uv pip install --python "${VENV_PATH}" rdkit
echo "  rdkit 安装完成"
echo ""

# =========================================================
# 安装 torch_geometric
# =========================================================
echo "[2/5] 安装 torch_geometric ..."
uv pip install --python "${VENV_PATH}" torch_geometric
echo "  torch_geometric 安装完成"
echo ""

# =========================================================
# 安装 einops
# =========================================================
echo "[3/5] 安装 einops ..."
uv pip install --python "${VENV_PATH}" einops
echo "  einops 安装完成"
echo ""

# =========================================================
# 安装 skfp (scikit-fingerprints)
# =========================================================
echo "[4/5] 安装 skfp ..."
uv pip install --python "${VENV_PATH}" scikit-fingerprints
echo "  skfp 安装完成"
echo ""

# =========================================================
# 安装 networkx
# =========================================================
echo "[5/5] 安装 networkx ..."
uv pip install --python "${VENV_PATH}" networkx
echo "  networkx 安装完成"
echo ""

# =========================================================
# 验证安装
# =========================================================
echo "=========================================="
echo "  验证安装"
echo "=========================================="
echo ""

"${VENV_PATH}/bin/python" -c "
import torch;                      print(f'PyTorch         {torch.__version__}')
import rdkit;                      print(f'RDKit           {rdkit.__version__}')
import torch_geometric;            print(f'PyG             {torch_geometric.__version__}')
import einops;                     print(f'einops          已安装')
import skfp;                       print(f'skfp            已安装')
import networkx;                   print(f'networkx        已安装')
import pandas;                     print(f'pandas          {pandas.__version__}')
import numpy;                      print(f'numpy           {numpy.__version__}')
import sklearn;                    print(f'scikit-learn    {sklearn.__version__}')
import tqdm;                       print(f'tqdm            已安装')
print()
print('所有依赖验证通过!')
"

echo ""
echo "=========================================="
echo "  MoleculeFormer 环境安装完成"
echo "=========================================="
echo ""
echo "运行训练:"
echo "  cd ${PROJECT_DIR}/MoleculeFormer"
echo "  /opt/venv/bin/python train_main.py"
echo ""
echo "后台运行:"
echo "  cd ${PROJECT_DIR}/MoleculeFormer"
echo "  nohup /opt/venv/bin/python train_main.py > training_log.log 2>&1 &"
echo ""
