# research1

基于 [BenchMARL](https://github.com/facebookresearch/BenchMARL) 框架的多智能体强化学习（MARL）研究项目。

## 环境配置

需要 Python 3.12+，使用 [uv](https://docs.astral.sh/uv/) 管理依赖：

```bash
uv sync
source .venv/bin/activate
```

## 项目结构

```
benchmarl/        # BenchMARL 本地分支
examples/         # 实验运行和评估脚本
  running/        # 运行脚本
  evaluating/     # 评估脚本
```

## 开发流程

详见 [CLAUDE.md](CLAUDE.md) 中的完整开发规范。

## 协作者

- [@filtermake](https://github.com/filtermake) — 维护者
- [@manbaaa-out](https://github.com/manbaaa-out) — 开发者
