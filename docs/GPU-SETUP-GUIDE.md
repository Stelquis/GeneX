# CNB GPU 配置指南

本文档记录了在 CNB 平台上配置 GPU 开发环境的完整经验。

---

## 一、CNB GPU 节点类型

| 标签 | 架构 | CPU | 显存 | 最大使用时间 |
|------|------|-----|------|--------------|
| `cnb:arch:amd64:gpu` | amd64 | 固定 16 核 | **48GB (共享)** | 4 小时 |
| `cnb:arch:amd64:gpu:L40` | amd64 | 固定 16 核 | 48GB (共享) | 4 小时 |
| `cnb:arch:amd64:gpu:H20` | amd64 | 固定 32 核 | 96GB (共享) | 4 小时 |

> ⚠️ **注意**：H20 已停产，不推荐使用。

---

## 二、配额计算

### 你的 GPU 配额

| 类型 | 月配额 | 可用时长 | 说明 |
|------|--------|----------|------|
| **云原生开发-GPU** | 1,600 核时 | **约 100 小时** | 16核 × 单次4小时 × 25次 |
| 云原生构建-GPU | 160 核时 | 约 10 小时 | CI/CD 自动化任务 |

**计算公式**：
```
可用时长 = 月配额 ÷ 16核（固定）
```

---

## 三、开发 GPU vs 构建 GPU

### 🔧 开发 GPU（Development GPU）

**适用场景**：交互式开发、调试、手动训练

- 启动 VSCode 在线 IDE
- 手动运行代码、调试模型
- 实时查看训练过程
- **我们用这个跑模型训练**

### ⚙️ 构建 GPU（Build GPU）

**适用场景**：自动化 CI/CD、批量任务

- 代码 push 后自动触发
- 运行完自动结束
- 适合无人值守的自动化任务

**判断标准**：
| 需要手动敲代码、调试？ | ✅ 开发 GPU |
| push 代码后自动跑？ | ✅ 构建 GPU |
| 需要 VSCode 界面？ | ✅ 开发 GPU |

---

## 四、显存信息

- **总显存**：48 GB
- **模式**：共享（多用户共享同一 GPU）
- **实际可用**：可能少于 48GB

---

## 五、关键限制

1. **⏰ 单次最大 4 小时** - 超时自动终止
2. **💾 显存共享** - 48GB 是共享的
3. **🔒 CPU 固定** - GPU 节点 CPU 核数不可配置

---

## 六、配置文件（双版本管理）

项目维护两套 `.cnb.yml`，通过重命名切换：

| 文件 | 说明 | 镜像 Tag | GPU |
|------|------|----------|-----|
| `.cnb.yml` | **当前启用（CPU 版）** | `genex:cpu-latest` | ❌ 无 |
| `.cnb.yml-gpu` | GPU 备用版本 | `genex:latest` | ✅ L40 |

```bash
# 切换到 CPU 版本
mv .cnb.yml .cnb-cpu.yml && mv .cnb.yml-gpu .cnb.yml

# 切换到 GPU 版本
mv .cnb.yml .cnb.yml-gpu && mv .cnb-cpu.yml .cnb.yml
```

> CNB 平台只识别根目录下的 `.cnb.yml`，因此通过重命名即可在 CPU / GPU 环境间切换。

---

### 1. .cnb.yml（纯 CPU 开发环境）

```yaml
main:
  push:
    # Docker 镜像构建与推送（推送到 cpu-latest 标签）
    - services:
        - docker
      stages:
        - name: docker build
          script: |
            docker build -t docker.cnb.cool/orionseeker/genex:cpu-latest .
        - name: docker push
          script: |
            docker push docker.cnb.cool/orionseeker/genex:cpu-latest

# CPU 开发环境（无 GPU 标签 → 默认 CPU 节点）
$:
  vscode:
    - name: GeneX-CPU
      docker:
        image: docker.cnb.cool/orionseeker/genex:cpu-latest
      services:
        - vscode
        - docker
      stages:
        - name: verify
          script: |
            /opt/venv/bin/python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
        - name: setup moleculeformer
          script: |
            bash scripts/setup_moleculeformer.sh
        - name: ready
          script: |
            echo "CPU训练环境就绪"
```

### 2. .cnb.yml-gpu（GPU 开发环境）

```yaml
main:
  push:
    # Docker 镜像构建与推送（推送到 latest 标签）
    - services:
        - docker
      stages:
        - name: docker build
          script: |
            docker build -t docker.cnb.cool/orionseeker/genex:latest .
        - name: docker push
          script: |
            docker push docker.cnb.cool/orionseeker/genex:latest

# GPU 开发环境
$:
  vscode:
    - name: GeneX
      runner:
        tags: cnb:arch:amd64:gpu:L40    # 指定 L40 GPU 节点
      docker:
        image: docker.cnb.cool/orionseeker/genex:latest
      services:
        - vscode
        - docker
      stages:
        - name: verify-gpu
          script: |
            nvidia-smi
            /opt/venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available())"
        - name: ready
          script: |
            echo "GPU训练环境就绪"
```

> **核心差异**：CPU 版无 `runner.tags`（自动分配普通节点），GPU 版指定 `cnb:arch:amd64:gpu:L40`。

### 3. MoleculeFormer 依赖安装脚本

CPU 版在启动时会自动运行 `scripts/setup_moleculeformer.sh`，安装以下额外依赖（PyTorch 基座已在 Dockerfile 中预装）：

| 包 | 用途 |
|----|------|
| `rdkit` | SMILES 解析、3D 构象、分子指纹 |
| `torch_geometric` | 图神经网络层 (GCN, MessagePassing) |
| `einops` | EGNN 张量变换 |
| `scikit-fingerprints` | PubChem/MACCS/ECFP 等多种分子指纹 |
| `networkx` | 图结构辅助操作 |

### 4. Dockerfile（PyTorch CUDA 版，兼容 CPU 运行）

```dockerfile
# Ubuntu 24.04 + Python 3.12
FROM ubuntu:24.04

# PyTorch CUDA 12.4 版（CPU 环境自动降级运行）
RUN uv pip install --python /opt/venv \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 基础依赖
RUN uv pip install --python /opt/venv \
    pandas numpy scipy scikit-learn tqdm matplotlib
```

> GPU 版 PyTorch 内置 `torch.cuda.is_available()` 自动检测，无 GPU 时回退到 CPU，因此**一套环境同时适配两种场景**。

---

## 七、运行时 GPU 检测

```python
import torch

# 自动检测并选择设备
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"✅ 使用 GPU: {torch.cuda.get_device_name(0)}")
    print(f"   GPU 数量: {torch.cuda.device_count()}")
else:
    device = torch.device("cpu")
    print("⚠️ 使用 CPU")

# 将模型和数据移到设备
model = model.to(device)
data = data.to(device)
```

---

## 八、断点续训（应对 4 小时限制）

由于单次最多 4 小时，需要实现断点续训：

```python
import torch
import os
import signal
import sys

checkpoint_dir = "/workspace/DeepMethyGene/checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

def save_checkpoint(epoch, model, optimizer, gene_idx):
    """保存训练检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'gene_idx': gene_idx,
    }, f"{checkpoint_dir}/checkpoint_gene_{gene_idx}.pt")

def signal_handler(signum, frame):
    """捕获退出信号，保存检查点"""
    print("⚠️ 收到退出信号，保存检查点...")
    save_checkpoint(current_epoch, model, optimizer, current_gene)
    sys.exit(0)

# 注册信号处理器
signal.signal(signal.SIGTERM, signal_handler)

# 训练循环
for gene_idx, gene in enumerate(genes):
    # 加载检查点（如果存在）
    checkpoint_path = f"{checkpoint_dir}/checkpoint_gene_{gene_idx}.pt"
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"🔄 从检查点恢复: gene {gene_idx}, epoch {start_epoch}")
    else:
        start_epoch = 0
    
    for epoch in range(start_epoch, num_epochs):
        train_one_epoch()
        
        # 定期保存检查点
        if epoch % 10 == 0:
            save_checkpoint(epoch, model, optimizer, gene_idx)
```

---

## 九、配额使用预估

根据 `DeepMethyGene/Result.md` 的 GPU 训练需求：

| 任务 | RTX 3090/4090 预估 | CNB GPU 预估 |
|------|-------------------|--------------|
| DeepMethyGene (BRCA) | ~11 h | ~15-20 h |
| NoConvLayer | ~17 h | ~20-25 h |
| 跨数据集 (每个) | ~15 h | ~20 h |
| 正常样本 | ~1 h | ~1-2 h |
| **合计** | **~74 h** | **~95-120 h** |

### ⚠️ 风险提醒

- 月配额只有 **100 小时**
- 实际需要可能 **120 小时**
- **建议**：先小规模测试（100 基因）实测速度

---

## 十、常见问题

### Q1: 如何验证 GPU 是否可用？

```bash
# 在 CNB 终端运行
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### Q2: 4 小时不够怎么办？

实现断点续训，分多次运行：
1. 第一次：训练基因 0-100
2. 第二次：从检查点恢复，继续训练

### Q3: 显存不足怎么办？

- 减小 batch size
- 使用混合精度训练 (`torch.cuda.amp`)
- 减少同时训练的基因数量

### Q4: 如何节省配额？

- 调试时用 **CPU 节点**（核时充足）
- 正式训练时才用 **GPU 节点**
- 实现断点续训，避免重复训练

---

## 十一、参考文档

- [CNB 构建节点配置文档](https://docs.cnb.cool/zh/build/build-node.html)
- `CNB-README.md` - 项目协作设计文档
- `DeepMethyGene/Result.md` - GPU 训练时间预估

---

**最后更新**: 2026-05-26
