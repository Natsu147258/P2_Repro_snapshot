# 闭源行的替代实验方案（2026-11-20 定）

## 0. 一句话

论文的两个闭源行（**GPT-5 Mini**、**Gemini 2.5 Pro**）不复现；改用**同家族最新可用快照**
跑 Standard 与 P²，做「同一模型加 P² 前后」的对照。这批结果单独成表，标题写
**"替代模型扩展实验（substitute extension）"**，不得与论文数字并列成"复现 vs 论文"。

## 1. 为什么只能替代，不能复现

| 项 | 论文用的快照 | 现在状态 | 结论 |
|---|---|---|---|
| GPT 行 | `gpt-5-mini-2025-08-07`（上游 `run_gpt.py` 写死） | 属 GPT-5 代，已被 6.x 取代；是否仍可调未验证 | 即便可调，也不是"最新"，用户已指定用最新 |
| Gemini 行 | `gemini-2.5-pro` | **官方已弃用**：2026-11-02 公告，2026-12-01 起 API 请求全部自动路由到 `gemini-3.8-flash` 并按 flash 计费 | **客观上已不可能复现**（除非有历史快照配额） |

Gemini 这条是硬事实，不是我们偷懒：`gemini-2.5-pro` 这个字符串在 12/1 之后指向的已经不是
论文那个模型了。所以论文 Gemini 行只能标注「未复现（模型已下线）」，替代实验另行给出。

## 2. 版本冻结规则（用户要求，硬约束）

- `--model` 必须写**完整快照 id**；能带日期后缀就带（如 `gpt-6.2-sol-2026-11-17`）。
- 每条结果 JSON 记录：`model` / `backend` / `ts`（调用时间）/ SDK 版本。
- 开跑后不得换版本；中途出新模型也不换。若必须换，旧结果整批归档到 `results/frontier/_SUPERSEDED_<旧id>/`，
  新旧不混算。

## 3. 候选与成本（按 6 任务 × 2 设置 ≈ 2124 次调用估算）

价格取自 2026-11 官方公告（USD / 百万 token）。成本估算假设：每条输入 ≈2.5k token
（2–3 张 336px 图 + 4–6k 字符 P² 文本）、输出 ≈2.5k token。

| 候选 | 输入/输出 | 估算总成本 | 定位 | 备注 |
|---|---|---|---|---|
| `gpt-6.2-sol` | $2 / $10 | **≈$64** | 高效档，对应论文 GPT-5 Mini 的"轻量"位 | 推荐 |
| `gpt-6.2-astra` | $8 / $40 | ≈$255 | 前沿旗舰 | 与 Mini 档不可比，但能力最接近论文 P² 想证明的"推理上限" |
| `gemini-4-neon` | $3 / $15 | **≈$96** | 中档 workhorse（2026-11-18 发布） | 推荐，最接近 2.5 Pro 的中间档位 |
| `gemini-4-hydrogen` | $1.5 / ? | ≈$70 | Flash 档（接替 3.8 Flash） | 与 2.5 Pro 档位不对应 |
| `gemini-4-argon` | 待查 | ≈$130+ | 旗舰（对应 Pro/Ultra） | 与 2.5 Pro 档位最对应，但贵 |

**推荐组合：`gpt-6.2-sol` + `gemini-4-neon`**，合计约 **$160**。
理由：两者都与论文原行的档位（Mini / Pro 之间的中档）最接近，成本可控，
且都是 2026-11 当月发布、短期内不会再被弃用。

### 已冻结（2026-11-20 用户确认，不得中途更换）

```
GPT    行 : gpt-6.2-sol        （OpenAI, 2026-11-17 发布）
Gemini 行 : gemini-3.7-flash   （Google；2026-11-21 修正，见下方"为什么不是 neon"）
```

开跑时若 API 返回的 `model` 字段与上述不一致（例如被静默路由到别的版本），
该批结果作废重跑，不允许"跑完再说"。

#### 为什么 Gemini 行从 `gemini-4-neon` 改成 `gemini-3.7-flash`

2026-11-21 实测三家中转 key，`gemini-4-neon` **在该站点从未上架**，不存在可跑通道。
逐档探测结果（`api.qiuqiutoken.net`）：

| 请求的模型 | 站点返回 | 是否可跑 |
|---|---|---|
| `gemini-4-neon` | 不在模型列表内 | ✗ |
| `gemini-4-argon` / `-medium` / `-low` | `No available channel for model gemini-4-argon-high` | ✗ |
| `gemini-4-carbon` / `-high/-medium/-low` | `No available channel` | ✗ |
| `gemini-4-hydrogen` / `-high/-medium/-low` | `No available channel for model gemini-4-hydrogen-xhigh` | ✗ |
| `gemini-3.8-flash` | `No available channel for model gemini-3.8-flash-high` | ✗ |
| `gemini-3.5-flash` | 通，但被静默改路由到 `gemini-3.5-flash-lite` | △ 降级，不可用 |
| **`gemini-3.7-flash`** | 返回 `model=gemini-3.7-flash`，输出含完整 thinking（实测 2 条 out≈3251 tok） | **✓ 唯一可用** |
| `gemini-3.1-flash-lite` | 通，但 flash-lite 档 | △ 过弱 |

另有一个 key 的分组（`Gemini-AS 官转`/`Gemini专用-外接供应商`）能看到 argon/carbon，
但上游账号池为空：所有 Gemini 请求返回 `503 No available Gemini accounts`。

**结论与代价**：只能用 flash 档。这与论文的 Gemini 2.5 Pro（Pro 档）**不同档位**，
因此该行在报告中的定性是"**flash 档替代实验**"，不能用来替代 2.5 Pro 的结论。
若后续站点开通 argon/carbon 通道，再补一行 Pro 档结果，两行分别冻结、分别呈现。

#### 另一条必须写进报告的事实：GPT 行没有推理链

`gpt-6.2-sol` 经该中转返回的输出仅 48–86 token（纯 `(B)`），reasoning 被渠道剥离；
而 `gemini-3.7-flash` 的输出含完整 thinking。两行的"P² 增益"因此不可直接横向比较，
表格脚注需注明。

## 4. 跑什么

| 任务 | 条数 | Standard | P² | Raw Tool | prompt 来源 |
|---|---|---|---|---|---|
| MVR | 133 | ✅ | ✅ | ✅ | 上游 `run_gpt.py` / `run_gemini.py` 逐字 |
| Depth（3/4/5 点） | 346 | ✅ | ✅ | ✅（深度图） | **我方组装**（上游无闭源深度脚本） |
| VisCorr | 172 | ✅ | ✅ | ⬜ | 我方组装（P² 文本用根目录母版） |
| Semantic | 139 | ✅ | ✅ | ✅ | 上游 `run_gemini.py` 有完整三模式 |
| ObjLoc | 122 | ✅ | ✅ | ⬜ | 我方组装 |
| Jigsaw | 150 | ✅ | ✅ | ⬜ | 我方组装 |
| **合计** | **1062** | | | | |

"我方组装"= system 用上游 MVR 的 vanilla / P² 两句原文，题目拼法照上游
`prompt + "\n" + question`，P² 文本用根目录 `generate_perception_program.py` 的产物。
报告里每张表都标注哪些格子是逐字上游、哪些是组装。

图像预处理统一照上游：**最长边 resize 到 336**（`run_gpt.py` / `run_gemini.py` 都这么做）。

## 5. 报告怎么分开（用户要求）

报告出两张表，物理隔开，标题不同：

```
表 A · 原论文闭源行（不复现，仅列论文数字）
  GPT-5 Mini   Standard / Raw Tool / P²  ← 来自 arXiv，加脚注"未复现"
  Gemini 2.5 Pro Standard / Raw Tool / P² ← 同上，脚注"模型已于 2026-12-01 下线"

表 B · 替代模型扩展实验（同一模型 P² 前后对比）
  gpt-6.2-sol        Standard → P²  Δ
  gemini-4-neon      Standard → P²  Δ
  脚注：替代模型非论文模型，不得与表 A 纵向比较绝对分数；
        只比较"同模型加 P² 的增益方向与幅度"。
```

禁止出现的写法：「GPT-6.2 复现了论文的 86.47」「我们复现了 GPT 行」。
允许的写法：「gpt-6.2-sol 上 P² 带来 +X pp，方向与论文闭源行一致」。

## 6. 前置条件（当前阻塞）

1. **API key**：OpenAI 与 Google 各一个。放 `G:/P2_Repro/.frontier_env`：
   ```
   OPENAI_API_KEY=sk-...
   GEMINI_API_KEY=...
   ```
2. **网络出口**：实测本机与云机**均无法直连** `api.openai.com` / `generativelanguage.googleapis.com`
   （`curl` 全 000 超时；本机环境里的 `127.0.0.1:2609` 也不通）。需要一个能出去的代理。
   三种走法任选：
   - 本机开代理，把端口告诉我 → `export HTTPS_PROXY=http://127.0.0.1:<port>`
   - 给一个可用的中转 endpoint → `--base-url https://...`
   - 在海外机器上跑（代码不依赖 GPU，`numpy/pandas/PIL` 就够）

## 7. 执行命令（key + 网络就绪后）

```bash
# 干跑：只验证消息构造，不发请求（已验证通过）
python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
    --tasks mvr --modes standard,pp,tool --dry-run --limit 3

# 正式跑（先 MVR 小样本校准，确认能出数再放全量）
python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
    --tasks mvr --modes standard,pp,tool --limit 5
python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
    --tasks mvr,semantic,objloc,viscorr,jigsaw --modes standard,pp --resume
python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
    --tasks depth --modes standard,pp,tool --resume     # 需 data/hardblink
```

输出：`results/frontier/{backend}_{model}/{task}_{mode}.jsonl`，
每条含 `pred / correct / prompt_tokens / completion_tokens / finish_reason / ts`。
断点续跑看 `pred` 非空即跳过。
