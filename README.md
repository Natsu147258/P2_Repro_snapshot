# P2_Repro_snapshot

P²（2604.12896v1）复刻工程的**离线代码快照**，由本机 `G:\P2_Repro` 自动单向同步而来，用于换机 / 硬盘故障时的恢复。

## 同步规则

每轮同步只搬以下内容（`auto_push.ps1` 用 robocopy /MIR 镜像）：

| 来源 | 说明 |
|---|---|
| `G:\P2_Repro\code\` | 全部复刻脚本（*.py、requirements.txt），95 个 |
| `G:\P2_Repro\docs\` | 复现文档、表格核对、Route1 记录、图，31 个 |
| `G:\P2_Repro\.frontier_env.template` | 环境变量模板（空值） |

合计 129 个文件（95 + 31 + 3 个根文件）。

**不会**同步：`deploy/`、`data/`、`results*/`、`logs/`、`env/`、`venv/`、`vs_env/`、`upstream/`、`_backup/`、`_scratch/`、`_trash/`、`_deploy_pkg/`、`.workbuddy/`、任何 `*.log` / `*.pyc` / `__pycache__`。

**私密文件硬性排除**：`.frontier_env`、`.p2_env`、`.env` —— 带 API key，永远不进仓库。

## 注意

- `/MIR` 是镜像：源目录里**删掉**的文件，仓库里也会在下一轮被删掉（这是想要的效果，仓库 = 源的影子）。
- 本仓库是快照，不是工作副本。不要在克隆目录里直接改代码，改了会被下一轮同步覆盖。
- 单文件超过 100MB 会推不上去（GitHub 限制）；目前纳入的目录总共约 2MB。

## 恢复方式

```
git clone https://github.com/Natsu147258/P2_Repro_snapshot.git
```

再把 `data/`、模型权重、`venv/` 按原流程重新拉一遍即可（云机部署脚本在源机 `G:\P2_Repro\deploy\`，不在本快照内）。
