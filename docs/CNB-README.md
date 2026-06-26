# 云原生开发协作设计文档

## 一、仓库结构关系

```
orionseeker/GeneX (主仓库)
       │
       ├── A/GeneX (成员A的Fork)
       ├── B/GeneX (成员B的Fork)
       ├── C/GeneX (成员C的Fork)
       └── D/GeneX (成员D的Fork)
```

Git 远程仓库约定：
- `origin` → 成员自己的 Fork 仓库
- `upstream` → 主仓库 orionseeker/GeneX

## 二、代码存储与镜像关系

CNB 有两层存储：

- **镜像层 (Image)** → 存储在 `docker.cnb.cool/orionseeker/genex:latest`（镜像存储在源仓库中）
  - 包含开发环境（Node.js、Python、Ubuntu 等）
- **代码层 (Code)** → 存储在各成员的 Fork 仓库主页
  - 成员推送代码到自己的 Fork 仓库，不会丢失

成员打开 CNB 时（分为两步）：
1. 拉取源仓库 latest 镜像启动开发环境
2. 代码从自己的 Fork 仓库拉取

## 三、构建触发规则

**触发构建条件（需同时满足）：**
- ✓ `git remote get-url origin` 包含 `orionseeker/GeneX` (主仓库)
- ✓ 本次提交涉及配置文件变更

> 说明：主仓库只使用 main 分支，无需额外判断分支

**跳过构建场景：**
- ✗ Fork 仓库推送（任意分支）
- ✗ 主仓库推送但无配置文件变更

**构建逻辑（使用 git 命令，避免环境变量不可靠问题）：**
1. 检查是否为 orionseeker/GeneX 主仓库
2. 检查本次提交是否涉及配置文件变更
3. 仅当两者同时满足时才执行构建

**配置变更文件列表：**
- Dockerfile
- .cnb.yml

## 四、版本策略

镜像标签策略：使用 latest 单一版本
- 每次 main 分支构建直接覆盖 latest
- 简化版本管理，减少镜像仓库存储

## 五、模块隔离策略（避免冲突）

**协作原则：每人负责独立模块，不修改他人代码**

目录结构示例：
```
├── src/
│   ├── components/      # 公共组件（需协商修改）
│   ├── features/
│   │   ├── ui/          # A 负责
│   │   ├── api_v2/      # B 负责
│   │   └── utils_v2/    # C 负责
│   └── shared/          # 公共工具（需协商修改）
└── tests/               # 测试文件
```

**冲突避免方法：**
1. 新功能使用新目录（如 api_v2 而非修改 api）
2. 保持旧模块可用，作为过渡
3. 新模块稳定后，删除旧模块

## 六、完整协作工作流

**成员 A 开发新功能流程：**
1. 在自己的 Fork (A/GeneX) 创建功能分支
2. 编写代码，推送到自己的 Fork
   - 不触发构建，仅保存代码
3. 提交 PR 到主仓库 orionseeker/GeneX
4. 管理员 Review 并合并到 main
   - 触发构建，镜像更新
5. 其他成员同步最新代码

**成员 B 获取最新代码：**

方法一：CNB 网页
- 进入自己的 Fork 仓库
- 点击 "Sync fork" → "Sync fork" 按钮
