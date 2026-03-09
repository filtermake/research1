# CLAUDE.md - Claude Code 项目指令

## 项目概述
基于 BenchMARL 框架的多智能体强化学习（MARL）研究项目。使用 BenchMARL 进行算法实验、环境测试和性能评估。

## 技术栈
- Python 3.12，包管理器 uv
- BenchMARL（Facebook Research）— 本地分支在 `benchmarl/`
- PyTorch, TorchVision, PettingZoo, VMAS
- Hydra 配置管理

## 项目结构
```
benchmarl/           # BenchMARL 本地分支（上游更新需手动合并）
  algorithms/        # MARL 算法（IPPO, MAPPO, QMIX, VDN 等）
  environments/      # 环境实现（VMAS, PettingZoo, MAgent 等）
  models/            # 神经网络模型（MLP, CNN, GRU, LSTM 等）
  conf/              # Hydra 配置文件
    task/            # 任务配置（YAML）
  benchmark/         # 基准测试框架
  experiment/        # 实验管理和回调
examples/            # 示例脚本
  running/           # 实验运行脚本
  evaluating/        # 评估脚本
models/              # 本地模型存储（不提交）
outputs/             # Hydra 输出（不提交）
multirun/            # Hydra 多次运行输出（不提交）
```

## 协作分工
- **@filtermake**（维护者）：创建 Issue、审查 PR、合并代码
- **@manbaaa-out**（开发者/Claude）：认领 Issue、开发、提交 PR；也接受维护者在聊天中直接提出的修改需求

## 开发流程

### 基于 Issue 的开发（解决 Issue 必须走此流程）
1. 由 @filtermake 在 GitHub 上创建 Issue，描述需求或问题
2. 开发者从 `main` 创建功能分支：`feature/<简短描述>`
3. 实现功能，使用清晰的中文提交信息
4. 推送分支并创建 PR，描述中写 `Closes #<Issue编号>` 关联 Issue
5. @filtermake 进行代码审查并合并到 `main`
6. 合并后删除功能分支

### 直接修改（维护者在聊天中提出的需求）
1. 开发者从 `main` 创建功能分支：`feature/<简短描述>`
2. 实现修改，使用清晰的中文提交信息
3. 推送分支并创建 PR（无需关联 Issue）
4. @filtermake 审查并合并到 `main`
5. 合并后删除功能分支

## 代码规范
- 遵循 BenchMARL 现有代码风格（分支文件保留 Meta 版权头）
- 新的自定义代码不需要 Meta 版权头
- 自定义环境放在 `benchmarl/environments/myenv/`
- 自定义 Hydra 任务配置放在 `benchmarl/conf/task/`
- 实验运行脚本放在 `examples/running/`
- 函数签名使用类型注解
- 配置使用 dataclass（BenchMARL 模式）

## Git 规范
- 分支命名：`feature/<描述>`, `fix/<描述>`, `docs/<描述>`
- 提交信息：使用中文，首行简洁（<72字符）
- PR 目标分支：`main`

### Issue 规范
- 标题简洁明了，如"添加 QMIX 算法实验脚本"
- 正文包含：背景说明、具体需求、验收标准（可选）
- 使用标签分类：`enhancement`（新功能）、`bug`（缺陷）、`documentation`（文档）

### PR 规范
- 标题遵循 Conventional Commits：`feat:` / `fix:` / `refactor:` / `docs:`
- 正文包含：概要、具体变更、关联 Issue（如有则写 `Closes #编号`）
- 提交信息使用中文

## 常用命令
```bash
# 环境管理
uv sync                              # 安装依赖
source .venv/bin/activate             # 激活虚拟环境

# 运行实验（示例）
python examples/running/<script>.py   # 运行实验脚本
```

## 重要说明
- `benchmarl/` 是 BenchMARL 的本地分支，上游更新需要手动合并
- Hydra 输出在 `outputs/` 和 `multirun/`，不要提交
- 训练检查点和保存的模型不要提交到仓库
- `models/` 目录仅用于本地模型存储
- `.venv` 由 uv 管理，不要提交
