# Fig.7 · 平均每样本 token（复刻状态）

## 一、结论先说

| 项 | 状态 |
|---|---|
| P² 侧 token（GPT-5 Mini 通道） | **不可用**，中转 usage 双口径交替 |
| Visual Sketchpad 侧 token | **未跑**，缺 VS 流水线调用日志 |
| 论文 Fig.7 的两条柱 | **两条都缺**，本图无法复刻 |
| 可替代证据 | 开源模型逐条 `n_out_tokens`（可信），见第三节 |

## 二、为什么中转的 token 不能用

同一任务、同一种输入结构，`prompt_tokens` 出现两簇取值，且时间上交错（非某时刻切换）：

| 任务 | 模式 | n | 低簇 | 高簇 | 干净条目 | 污染条目 |
|---|---|---|---|---|---|---|
| Multi-view Reasoning | standard | 133 | 386 | 4762 | 51 | **82** |
| Multi-view Reasoning | pp | 133 | 2682 | 7058 | 50 | **83** |
| Multi-view Reasoning | tool | 133 | 562 | 4938 | 50 | **83** |
| Relative Depth | standard | 346 | 293 | 4669 | 113 | **233** |
| Relative Depth | pp | 346 | 3686 | 8128 | 119 | **227** |
| Visual Correspondence | standard | 172 | 316 | 4824 | 56 | **116** |
| Visual Correspondence | pp | 172 | 2192 | 7723 | 59 | **113** |
| Jigsaw | standard | 150 | 252 | 4688 | 60 | **90** |
| Jigsaw | pp | 150 | 603 | 5043 | 51 | **99** |
| Object Localization | standard | 122 | 215 | 4665 | 42 | **80** |
| Object Localization | pp | 122 | 579 | 5145 | 47 | **75** |
| Semantic Correspondence | standard | 139 | 411 | 4853 | 42 | **97** |
| Semantic Correspondence | pp | 139 | 779 | 5208 | 54 | **85** |

拿 Relative Depth standard 举例：输入是 1 张 448px 图 + 一句 system + 一道四选一，
真实 prompt 应在 300 token 上下；同批里有 4669 的条目，差值 4376 既不是图像也不是文本，
只能是渠道把 reasoning/缓存计进了 prompt。**取低簇当下界**也只能得到量级，不能出图。


## 三、开源侧也没有完整 token 记录

本地 runner 只有 `46_run_depth.py` 写了 `n_out_tokens`，
其余四任务的 runner（`72_run_jigsaw.py` / `74_run_tasks_qwen.py` / InternVL 任务脚本）
当时只记 `sec`，没记 token。所以连「用开源模型侧证」这条路也只剩深度一格：

| 任务 | 模式 | n | 输出中位 | 输出均值 |
|---|---|---|---|---|
| Relative Depth | standard | 692 | 59 | 1154 |
| Relative Depth | tool | 692 | 48 | 307 |
| Relative Depth | pp | 692 | 258 | 2966 |

深度这一格反而说明一件容易被误读的事：**单轮对比下 P² 比 Standard 更贵**（输出 59 → 258 token，因为要逐格抄网格；输入还多了整段程序文本）。

论文 Fig.7 里 P² 之所以『省』，省的是 Visual Sketchpad 的**多轮重发**（每轮把图像和历史再传一遍），不是省单轮。
这是结构性的：我们没有 VS 的调用日志，就无法把这条对比补出来，**任何用 standard 冒充 VS 的做法都会把结论做成相反的**。

---

*生成：`code/120_fig7_tokens.py`；数据：`results/frontier/openai_gpt-6.2-sol/` + `results/*.jsonl`*
