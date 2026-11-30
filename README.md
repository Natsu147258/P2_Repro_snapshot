# P2_Repro_snapshot

P²（2604.12896v1）复刻工程的**离线快照**，由本机自动单向同步而来，用于换机 / 硬盘故障时的恢复。

仓库里放**两套**东西，按目录区分：

| 目录 | 是什么 | 源 |
|---|---|---|
| `code/` `docs/` | **P² 复刻主体**：复刻脚本 + 复现文档（复刻上游 perception-programs 的流程与表格核对） | `G:\P2_Repro` |
| `route_improve/` | **改进路线版**：路线一（Route 1）的独立工作区，问题条件化 P² / 稀疏网格 / 按需补充点读数这条改进线的方案与记录 | `F:\AI work\codex work` |

## 同步规则

每轮同步搬以下内容（`auto_push.ps1` 用 robocopy /MIR 镜像）：

| 来源 | 仓库内目录 | 内容 |
|---|---|---|
| `G:\P2_Repro\code\` | `code/` | 全部复刻脚本（*.py、requirements.txt），95 个 |
| `G:\P2_Repro\docs\` | `docs/` | 复现文档、表格核对、图，31 个 |
| `G:\P2_Repro\.frontier_env.template` | `.frontier_env.template` | 环境变量模板（空值） |
| `F:\AI work\codex work\` | `route_improve/` | 改进路线版：`docs/ROUTE1_EXECUTION_PLAN.md` 及其后续文件 |

当前合计 **130 个文件**（复刻主体 129 + 改进路线版 1）。

**不会**同步：`deploy/`、`data/`、`results*/`、`logs/`、`env/`、`venv/`、`vs_env/`、`upstream/`、`_backup/`、`_scratch/`、`_trash/`、`_deploy_pkg/`、`.workbuddy/`、`codex work\github-upload/`（旧的 89 文件上传包，与一份重复）、任何 `*.log` / `*.pyc` / `__pycache__`。

**私密文件硬性排除**：`.frontier_env`、`.p2_env`、`.env` —— 带 API key，永远不进仓库。
**WorkBuddy 记忆文件**（`MEMORY.md`、每日日志、`automations/`）不在任何同步路径内。

## 注意

- `/MIR` 是镜像：源目录里**删掉**的文件，仓库里也会在下一轮被删掉（这是想要的效果，仓库 = 源的影子）。
- 本仓库是快照，不是工作副本。不要在克隆目录里直接改代码，改了会被下一轮同步覆盖。
- 单文件超过 100MB 会推不上去（GitHub 限制）；目前纳入的内容总共约 1.2MB。

## 恢复方式

```
git clone https://github.com/Natsu147258/P2_Repro_snapshot.git
```

再把 `data/`、模型权重、`venv/` 按原流程重新拉一遍即可（云机部署脚本在源机 `G:\P2_Repro\deploy\`，不在本快照内）。
