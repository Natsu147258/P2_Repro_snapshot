# 路线一执行计划与协作分工

日期：2026-11-29

项目：Perception Programs / P² 复刻

## 目标

验证问题条件化的 P² 是否能只向模型提供回答当前深度问题所需的候选网格信息，在减少语言输入 token 的同时保持准确率。若证据区间无法区分候选点，再补充候选点读数，检验按需补充是否比单纯裁剪更有效。

首轮范围限定为 HardBLINK 相对深度任务。主要方法对照为完整 100 格 P²、候选点所在格的稀疏 P²、稀疏 P² 加按需点读数。加入同格数相同的随机网格对照，判断收益是否来自问题相关的证据选择。

现有标注文件提供点坐标，代码将其写入 P² 的坐标块。这些坐标来自现有图像标注流程，不是自然语言问题文本直接提供的坐标。四种实验条件都必须复用同一批点位标注，报告中说明点位生成来源及其耗时。

## 当前进度与必须先解决的问题

WorkBuddy 已实现相关网格和按需补充生成器，并在 InternVL3.5-2B 的 3 点任务上跑出一版探索性结果。

| 条件 | 共同样本 n=113 的准确率 | 当前报告的输入文本 token 中位数 |
|---|---:|---:|
| 完整 P² | 43/113，38.1% | 4,396 |
| 相关网格 P² | 62/113，54.9% | 562 |
| 按需补充 P² | 62/113，54.9% | 632 |

上述数字来自 2026-11-25 的 WorkBuddy 汇总，尚不能作为因果结论。旧完整结果由 code/46_run_depth.py 生成，该脚本默认 max_new_tokens 为 8192，原始结果没有逐条保存预算。相关网格和按需补充结果由 code/61_run_depth_internvl.py 生成，该脚本目前固定 max_new_tokens 为 4600。正式比较前必须在相同预算、相同生成参数和相同 qid 上重跑完整基线。若无法证明历史全量任务覆盖参数与新实验一致，就不复用历史全量结果。

当前结果还存在以下限制。

- 3 点任务全量基线有 115 条记录，其中 2 条未答。子集和自适应各有 114 条，三组共同 qid 为 113 条。汇总同时报告共同样本结果和完整 115 条分母结果，缺失条目按未答保留。
- 4 点相关网格结果只有 16/119 条，属于未完成批次。4 点自适应及 5 点子集、自适应尚无完整结果。
- 现有 prompt_sha 由 system prompt 单独计算，不能证明图像、问题、坐标块和 P² 文本完全匹配。新 runner 应分别保存 system_sha、完整输入 prompt_sha、生成参数、模型修订版和方法版本。
- 当前 InternVL tokenizer 数字只统计问题、坐标块和 P² 文本。图像 token 与深度模型生成深度图的开销必须分开报告。
- 自适应点读数来自已经生成的稠密深度场。本实验不会减少深度模型的整图推理量，只能测模型输入文本和语言模型生成过程的变化。
- 3 点任务中自适应和相关网格准确率相同，当前结果没有显示自适应有额外收益。下一轮要单独判断它是否值得保留。

因此，现有 3 点结果只作为选题和实现的先导证据。确认性实验从匹配生成预算的 3 点复跑开始。

## 实验条件与控制

| 条件 | 深度信息输入 | 目的 |
|---|---|---|
| Full | 原有 10×10 全部 100 格 | 复刻基线 |
| Relevant subset | 仅保留候选点所在格，重复格去重 | 测问题相关的证据筛选 |
| Adaptive | 先给相关网格区间。区间不能唯一确定最近点时，再补充仍可能最近的候选点读数 | 测按需补充是否超过单纯裁剪 |
| Random-K | 保留数量与 Relevant subset 相同的随机网格，随机种子预先固定 | 测问题相关筛选是否优于同等长度的随机压缩 |

各组固定同一模型权重、图像、问题、候选点标注、system prompt、生成参数、答案解析器和数据顺序。Full、Relevant subset、Adaptive 的唯一方法变量是深度 P² 文本。Random-K 也保持同样的头部格式和坐标块。

第一轮先按预先固定的 30 个 3 点 qid 做流程试跑，并覆盖区间可判、区间不可判及同格候选样本。该轮只用于发现实现和日志问题，不作为论文效果结论。通过 Muse 检查后，重跑完整 3 点集。确认 3 点设置通过预注册门槛后，再跑 2B 的 4 点、5 点，合计 346 条。随后用 Qwen 做 3 点匹配试验，重点记录输出撞顶率。Qwen 3 点显示稳定收益后再扩展到 4 点、5 点。4B 作为可选迁移验证，先做 3 点小批次。

历史结果必须按同一 protocol 处理。若运行参数、输入 hash、模型修订版或评分脚本不能确认，就将历史结果留作背景，另跑新基线。

## 指标与预注册判定

主要指标是 Full 与 Relevant subset 在 346 条 2B 样本上的配对准确率差，以及语言输入文本 token 中位数比例。所有点数分组另行报告。准确率差使用配对 bootstrap 95% 置信区间和精确 McNemar 检验。缺失、未答和撞顶分开计数，并将缺失样本按完整数据集分母报告。

主要成功门槛建议预先登记为：Relevant subset 相对 Full 的准确率差 95% 区间下界高于 -3 个百分点，且输入文本 token 中位数至少减少 70%。这项门槛适用于相同样本、相同生成参数的匹配结果。随机对照报告与 Relevant subset 的配对差异。Qwen 结果单独报告撞顶率变化，不能用 2B 结果推断 Qwen。

Adaptive 仅在它相对 Relevant subset 带来可重复的准确率改善，且额外 token 与耗时可接受时保留为主方法。若改善集中在同格或区间重叠样本，按这些预先定义的分层报告。若没有增益，保留为负面消融结果，并把核心方法聚焦到相关网格 P²。

本轮结论只讨论输入 token、语言模型准确率、生成 token、撞顶率和实测时延。深度模型整图推理计算量不因文本裁剪而减少，除非后续实现并实际测试了按需视觉工具调用。

## WorkBuddy 窗口分工

开 3 个 WorkBuddy 聊天窗口。它们不代表 3 个 GPU 并行任务。每个文件只有一个写入负责人，模型跑批由窗口 3 串行排队。

| 窗口 | 负责人 | 工作内容 | 输出与验收目标 |
|---|---|---|---|
| W1 现状审计 | 只读审计员 | 核对现有 3 点结果、生成预算、prompt hash、qid 完整性、历史结果与 runner 版本 | docs/route1_audit.md。列证据路径和明确的通过/未通过项，不改代码和实验结果 |
| W2 方法与 runner | 唯一代码写入者 | 修正预算可配置与完整输入 hash 日志，统一 InternVL / Qwen 的方法开关和输出格式；补 subset、same-cell、点读数的本地烟测 | 仅改 code/ 下的路线一代码。每条记录保存 dpp_mode、budget、model revision、generation config、完整输入 hash 和 tokenizer 版本 |
| W3 跑批与汇总 | 唯一实验输出写入者 | 运行 30 条流程试跑，过 Gate 1 后运行 2B 3 点全量、2B 4/5 点，再按预算运行 Qwen 3 点 | 新结果写到 results/route1_v2/，不覆盖旧结果。生成 docs/route1_v2_report.md 和逐批 run manifest |

W1 与 W2 可以并行只读审计和改码。W3 等 W2 的烟测通过且 Muse 签出 Gate 1 后启动。W1 只写 route1_audit.md，W2 只写 code/ 中获准文件，W3 只写新的结果目录、run manifest 和新报告。任何窗口不得改写旧正式结果。

### W1 可直接发给 WorkBuddy 的任务

> 只读审计 G:/P2_Repro 的路线一已有实现和结果。重点逐项核对 code/46_run_depth.py 与 code/61_run_depth_internvl.py 的生成预算、点位与网格变换、结果 schema、完整 prompt hash，以及 3 点/4 点/5 点结果的 qid 覆盖。现有 3 点 full 文件由 46 runner 生成，默认预算 8192，新 subset/adaptive 由 61 runner 生成，预算 4600。请用源代码、日志和逐条 JSONL 证明或修正这项判断。输出 docs/route1_audit.md，列每项证据、影响、是否需要重跑。不要编辑代码、旧结果或总报告，不要调用 GPU/API，不要仅凭已有汇总数字下结论。

### W2 可直接发给 WorkBuddy 的任务

> 你是路线一唯一代码写入窗口。先读 docs/ROUTE1_EXECUTION_PLAN.md 与 docs/route1_audit.md。只实现匹配实验需要的最小变更。让 InternVL 和 Qwen runner 都支持 full/subset/adaptive/random-k，预算由参数显式传入，结果记录 model revision、完整输入 prompt hash、system hash、dpp mode、生成参数、token 统计、耗时和状态。旧结果不得覆盖。增加本地无 GPU/API 烟测，验证 patch 边界与上游一致、subset 只含候选点所在格、同格点去重、adaptive 只对仍可能最近的候选补读数、随机组每题恰好 K 格。先提交代码 diff 与烟测结果给 Muse 检查，通过后再交给跑批窗口。不要运行完整数据。

### W3 可直接发给 WorkBuddy 的任务

> 你是路线一唯一跑批与结果写入窗口。等 W2 代码冻结并通过 Muse Gate 1 后，先使用独立输出后缀完成预先登记的 30 条 3 点流程试跑。所有条件必须使用相同模型版本、预算、qid、图像、问题与点位标注。Muse Gate 2 通过后，按计划完成 InternVL 2B 的 3/4/5 点配对实验，再运行 Qwen 3 点验证撞顶变化。只写 results/route1_v2/ 和 docs/route1_v2_report.md，不覆盖旧 JSONL，不得更改样本后重算显著性。每批先写 manifest，记录起止、样本数、缺项、预算、模型 revision、输出路径和错误。统计结果同时报共同 qid 与完整分母。

## Muse 的监督方式

Muse 作为独立只读监督员，不运行模型、不改代码、不生成实验结果。每个阶段把计划、diff、manifest、结果校验报告和原始 JSONL 路径交给 Muse。它必须给出 PASS、FAIL 或 CONDITIONAL，并引用具体文件、行号或 qid，未过门时 W3 不启动下一批。

> 你是路线一的独立审计员 Muse。只读评审，不修改代码、不运行 API/GPU，也不替 WorkBuddy 汇总未验证结论。检查当前阶段的协议、diff、manifest 和 JSONL。逐项核实：所有组是否同一 qid / 模型 revision / generation config / budget；system hash 和完整 prompt hash 是否分开；缺失、未答、撞顶是否计数；候选坐标来源是否写清；full/subset/adaptive/random-k 的信息是否符合定义；token 指标是否把文本、图像和输出分开；是否误称节省了深度模型计算；统计是否配对且没有事后改样本。输出 PASS、FAIL 或 CONDITIONAL，逐项附证据路径和行号，并列出必须修复项。没有原始证据支持的结论标为未验证。

## 阶段门与 Codex 最终审核

| Gate | Muse 检查 | 通过条件 |
|---|---|---|
| Gate 0 协议冻结 | 方法定义、30 条 qid 清单、主指标和 -3pp 非劣界 | 运行之前冻结条件、预算和样本选择规则 |
| Gate 1 代码烟测 | diff、patch ID、hash 与输出 schema | 同一输入可重现同一生成文本，四种方法只改变预定义的 P² 深度证据 |
| Gate 2 匹配试跑 | 30 条四组 manifest 和逐条结果 | qid、模型版本、预算一致，缺失均已解释，没有数据覆盖 |
| Gate 3 全量运行 | 346 条 2B 与 Qwen 批次 | qid 覆盖、撞顶、预算和准确率汇总均可从 JSONL 重算 |
| Gate 4 论文结果 | 统计报告、token 账本、代码和许可清单 | 主张与数据一致，负面结果和限制均保留 |

Muse 最后一次审阅通过后，由 Codex 独立检查代码 diff、原始 JSONL、样本覆盖、prompt 与预算 manifest，并从逐条记录重新计算准确率、token 中位数、配对置信区间、McNemar 和撞顶率。Codex 再核对正文表格和图形使用的数字，扫描要发布的快照中是否包含密钥、个人路径、模型权重或受限制数据。Codex 完成这轮审核后，才把快照标为可上传。

## GitHub 快照范围与当前阻塞

G:/P2_Repro 当前约 22.18 GB，其中 data 约 9.26 GB，venv 约 7.95 GB，vs_env 约 1.44 GB，结果约 0.73 GB。根目录 .frontier_env 明确含 API key 和云机登录配置，.p2_env 也应按敏感配置处理。完整目录不能原样作为普通 Git 仓库上传。

GitHub 可上传快照只包含与复刻和路线一有关且通过检查的 code/*.py、路线一和复刻说明文档、必要的依赖及上游版本清单、经过检查的路线一 pilot 输出。快照排除 data、模型权重、venv、vs_env、_trash、_deploy_pkg、_scratch、logs、私密 env、远程控制/API 密钥探测脚本、完整上游克隆和无关实验原始输出。数据下载与权重获取写成来源说明，不把它们打进仓库。

已核实 AISmartPerception/perception-programs 是公开仓库，但当前连接显示 pull=true、push=false。GitHub CLI gh 未安装，连接的仓库列表为空。因此当前环境无法向这个仓库推送文件或创建分支。代码和文档快照先准备在 F:/AI work/codex work/github-upload/P2_Repro_snapshot。要完成远端上传，需要提供一个当前连接有写入权限的仓库，或为连接账号开放目标仓库写权限。

## 参考实现

ZoomSearch 的公开实现提供 training-free 的 query-guided coarse-to-fine 搜索。它将高分辨图像拆成网格，使用搜索模型与视觉语言模型逐级保留相关 crop，并通过置信度与步数约束继续细化。P² 路线一可以借鉴其“问题相关证据筛选、固定上限、保留中间轨迹”的实验设计，但本项目首轮使用已有 HardBLINK 点位与深度网格，不依赖 ZoomSearch 的检索权重，也不声称减少深度模型整图推理。ZoomSearch 仓库根目录未提供 tests 目录，当前参考的是其公开实现和 README，不把其基准数值外推到 HardBLINK。

参考：

- ZoomSearch 源码与 README：https://github.com/kiki-zyq/ZoomSearch
- P² 复刻工程：G:/P2_Repro
- 论文复刻上游：AISmartPerception/perception-programs
