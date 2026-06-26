# ===================================================================
# Dockerfile
# ===================================================================

# -----------------------------------------------------------------------------
# 第一部分: 基础镜像与环境变量
# -----------------------------------------------------------------------------

# 使用 Ubuntu 24.04 LTS 作为基础镜像
FROM ubuntu:24.04

# 环境变量配置
#   DEBIAN_FRONTEND=noninteractive: 禁用交互式提示，避免安装时卡住
#   LANG/LANGUAGE=C.UTF-8:          设置 UTF-8 编码，支持中文显示和输入
#   DOCKER_HOST:                    Docker 守护进程地址
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LANGUAGE=C.UTF-8 \
    DOCKER_HOST=unix:///var/run/docker.sock

# -----------------------------------------------------------------------------
# 第二部分: 系统源配置
# -----------------------------------------------------------------------------

# 步骤1: 配置腾讯云 APT 镜像源（使用 HTTP 避免证书问题，后续安装证书后再使用）
RUN rm -rf /var/lib/apt/lists/* && \
    echo "deb http://mirrors.cloud.tencent.com/ubuntu/ noble main restricted universe multiverse" > /etc/apt/sources.list && \
    echo "deb http://mirrors.cloud.tencent.com/ubuntu/ noble-updates main restricted universe multiverse" >> /etc/apt/sources.list && \
    echo "deb http://mirrors.cloud.tencent.com/ubuntu/ noble-backports main restricted universe multiverse" >> /etc/apt/sources.list && \
    echo "deb http://mirrors.cloud.tencent.com/ubuntu/ noble-security main restricted universe multiverse" >> /etc/apt/sources.list

# -----------------------------------------------------------------------------
# 第三部分: 系统工具安装
# -----------------------------------------------------------------------------

# 安装系统工具与编程语言环境
# 说明: 合并为单个 RUN 以减少镜像层数；--no-install-recommends 避免安装不必要的推荐包
#
# 分组说明:
#   基础系统工具:
#     git / curl                             版本控制与下载工具
#   Python 环境:
#     python3-full / python3-venv / python3-dev  Python 3.12 解释器与开发环境
#     python-is-python3                       将 python 命令映射到 python3
#     libssl-dev / zlib1g-dev                 Python 包编译依赖
#   网络与安全工具:
#     apt-transport-https / ca-certificates   APT HTTPS 支持与根证书
#   系统管理工具:
#     build-essential                         GCC/G++ 编译工具
#   AI 编程助手环境:
#     nodejs / npm                            Node.js 运行时与包管理器
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl && \
    update-ca-certificates && \
    curl -fsSL https://deb.nodesource.com/setup_22.x -o /tmp/nodesource_setup.sh && \
    bash /tmp/nodesource_setup.sh && \
    rm /tmp/nodesource_setup.sh && \
    apt-get install -y --no-install-recommends \
        git curl \
        python3-full python3-venv python3-dev python-is-python3 \
        apt-transport-https \
        build-essential \
        libssl-dev zlib1g-dev \
        nodejs && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    node --version && \
    npm --version

# -----------------------------------------------------------------------------
# 第四部分: GPU 运行时环境配置
# -----------------------------------------------------------------------------

# 说明: CNB GPU 节点已预装 NVIDIA 驱动和 CUDA 运行时
# 镜像不需要手动安装 CUDA，平台会自动注入 GPU 设备
# 只需设置环境变量让 PyTorch 能正确找到 CUDA

# 设置 NVIDIA 容器运行时环境变量
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# 设置 CUDA 环境变量（指向宿主机的 CUDA 路径，平台挂载时使用）
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# -----------------------------------------------------------------------------
# 第五部分: UV 安装与虚拟环境配置
# -----------------------------------------------------------------------------

# 安装 UV - 极速 Python 包管理器（比 pip 快 10-100 倍）
# 官网: https://github.com/astral-sh/uv
# 说明: 安装脚本将二进制文件输出到 /root/.local/bin，此处移动到 /usr/local/bin 以加入 PATH
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /root/.local/bin/uv /usr/local/bin/uv && \
    mv /root/.local/bin/uvx /usr/local/bin/uvx

# 设置 UV 缓存目录
ENV UV_CACHE_DIR=/opt/.uv-cache

# 使用 UV 创建虚拟环境，显式指定 Python 3.12 路径避免版本歧义
RUN uv venv /opt/venv --python /usr/bin/python3.12

# -----------------------------------------------------------------------------
# 第六部分: Python 依赖安装
# -----------------------------------------------------------------------------

# 说明: 预装开发工具及项目依赖到虚拟环境，避免每次启动时重复安装
#
# 开发工具:
#   pipenv        - Pipfile 依赖管理工具
#   ipython       - 增强型 Python 交互式解释器
#   jupyter       - Jupyter Notebook 支持
#
# DeepMethyGene 项目依赖:
#   torch         - PyTorch 深度学习框架
#   pandas        - 数据处理与分析
#   numpy         - 数值计算
#   scipy         - 科学计算
#   scikit-learn  - 机器学习算法
#   tqdm          - 进度条显示
#   matplotlib    - 数据可视化
#   cascade_forest - 深度森林模型 (sklearn 实现, 兼容 Python 3.12)

# PyTorch CUDA 12.4 版本 (兼容 12.8 驱动，若官方 cu128 索引未发布可使用该版本，稳定兼容)
RUN uv pip install --python /opt/venv \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# # PyTorch CPU 版本 (备选)
# RUN uv pip install --python /opt/venv \
#     --extra-index-url https://download.pytorch.org/whl/cpu \
#     torch==2.5.1+cpu torchvision==0.20.1+cpu torchaudio==2.5.1+cpu

# 安装其他 Python 依赖
RUN uv pip install --python /opt/venv \
    requests \
    pandas numpy scipy scikit-learn tqdm matplotlib

# -----------------------------------------------------------------------------
# 第七部分: R 依赖安装 
# -----------------------------------------------------------------------------

# R 包说明:
#   GenomicRanges - 处理基因组区间和坐标 (Bioc, 最新版)
#   REMP         - 甲基化数据插补 (Bioc, 最新版)
#   IlluminaHumanMethylation450kanno.ilmn12.hg19 - 450K 注释数据 (Bioc, 最新版)
#   450K 生态:    minfi
# CRAN 基础包:   jsonlite, BiocManager, data.table, glmnet, R.utils

# 复制并执行 R 依赖安装脚本
# 脚本包含: BiocManager, GenomicRanges, REMP,
#           IlluminaHumanMethylation450kanno.ilmn12.hg19, minfi
# COPY scripts/R.sh /tmp/R.sh
# RUN chmod +x /tmp/R.sh && bash /tmp/R.sh && rm /tmp/R.sh

# -----------------------------------------------------------------------------
# 第八部分: LaTeX 编译环境 (XeLaTeX) 安装
# -----------------------------------------------------------------------------

# 安装 TeX Live 核心包，支持 XeLaTeX 编译 .tex 生成 PDF
# 包说明:
#   texlive-xetex             - XeTeX 引擎，支持 Unicode 和系统字体
#   texlive-latex-recommended - LaTeX 推荐宏包集 (amsmath, booktabs, geometry 等)
#   texlive-fonts-recommended - 推荐字体包 (ec, cm-super，含基础中英文字体)
#   texlive-lang-chinese      - 中文字体支持 (ctex, xeCJK)
#   latexmk                   - 自动化编译工具 (自动处理多次编译、参考文献等)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        texlive-xetex \
        texlive-latex-recommended \
        texlive-fonts-recommended \
        texlive-lang-chinese \
        latexmk && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    xelatex --version && \
    latexmk --version

# -----------------------------------------------------------------------------
# 第九部分: code-server 与 VS Code 扩展
# -----------------------------------------------------------------------------

# 安装 code-server - 浏览器版 VS Code
# 说明: 官方 install.sh 自动下载最新版本并安装
#
# 扩展列表（按功能分类）:
#   语言支持:
#     ms-python.python              Python 语言支持（智能提示、调试、Linter）
#     Ikuyadeu.r                    R 语言支持（语法高亮、代码补全）
#   代码质量:
#     esbenp.prettier-vscode        代码格式化
#   文档预览:
#     cweijan.vscode-office         Office 文档预览（Word / Excel）
#     mathematic.vscode-pdf         PDF 文档预览与阅读
#   编辑器增强:
#     oderwat.indent-rainbow        缩进彩虹，代码层级可视化
#   AI 编程助手:
#     anthropic.claude-code         Claude Code AI 编程助手
#     tencent-cloud.coding-copilot  腾讯 AI 辅助编程
#     openai.chatgpt                ChatGPT AI 编程助手
#   CNB 平台扩展:
#     cnbcool.cnb-welcome           CNB 平台欢迎页
RUN curl -fsSL https://code-server.dev/install.sh | sh && \
    code-server --install-extension ms-python.python && \
    code-server --install-extension esbenp.prettier-vscode && \
    code-server --install-extension cweijan.vscode-office && \
    code-server --install-extension mathematic.vscode-pdf && \
    code-server --install-extension oderwat.indent-rainbow && \
    code-server --install-extension anthropic.claude-code && \
    code-server --install-extension tencent-cloud.coding-copilot && \
    code-server --install-extension openai.chatgpt && \
    code-server --install-extension cnbcool.cnb-welcome

# -----------------------------------------------------------------------------
# 第十部分: CodeX CLI 配置
# -----------------------------------------------------------------------------

# 配置文件会在容器启动时通过 init-codex.sh 脚本动态生成

# 创建 CodeX 配置目录（空目录，内容由启动脚本填充）
RUN mkdir -p /root/.codex /home/admin/.codex

# 复制 CodeX 初始化脚本
COPY scripts/init-codex.sh /usr/local/bin/init-codex.sh
RUN chmod +x /usr/local/bin/init-codex.sh

# -----------------------------------------------------------------------------
# 第十一部分: Claude Code CLI 配置 + 汉化包
# -----------------------------------------------------------------------------

# 安装 Claude Code CLI (需要 Node.js 22+)
RUN npm install -g @anthropic-ai/claude-code

# 复制 Claude Code 初始化脚本
COPY scripts/init-claude.sh /usr/local/bin/init-claude.sh
RUN chmod +x /usr/local/bin/init-claude.sh

# 安装 Claude Code 汉化包（非官方社区扩展）
# 说明: 克隆仓库、打包并安装汉化扩展，使用 --allow-star-activation 避免交互确认
RUN node --version && \
    npm --version && \
    git clone --depth 1 https://github.com/zstings/claude-code-zh-cn.git /tmp/claude-code-zh-cn && \
    cd /tmp/claude-code-zh-cn && \
    npm install && \
    npx vsce package --no-dependencies --allow-star-activation && \
    code-server --install-extension ./claude-code-zhcn-*.vsix && \
    rm -rf /tmp/claude-code-zh-cn

# -----------------------------------------------------------------------------
# 第十二部分: 环境变量配置
# -----------------------------------------------------------------------------

# Python 运行时环境变量
ENV PYTHONPATH=/workspace
ENV PYTHONUNBUFFERED=1

# CUDA 环境变量（由平台运行时提供）
ENV CUDA_HOME=/usr/local/cuda
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
ENV PATH=/usr/local/cuda/bin:${PATH}

# 使用虚拟环境
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# -----------------------------------------------------------------------------
# 第十三部分: 配置文件复制
# -----------------------------------------------------------------------------

# 复制 VS Code 设置到容器
# 路径说明: code-server 的机器级（Machine）设置目录
# 作用: 预配置编辑器主题、字体、Python 解释器路径等，开箱即用
COPY settings.jsonc /root/.local/share/code-server/Machine/settings.json

# -----------------------------------------------------------------------------
# 第十四部分: 工作目录与启动命令
# -----------------------------------------------------------------------------

# 设置容器默认工作目录
# 说明: 与 CNB 平台代码挂载点保持一致，启动后直接进入项目根目录
WORKDIR /workspace

# 移除固定 CMD，由 CNB .cnb.yml 或启动命令动态指定，避免覆盖运行时参数
# 原 CMD ["/bin/bash"] 已删除，无需在 Dockerfile 中固定启动命令