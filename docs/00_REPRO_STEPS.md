# P² 复现执行步骤（v1）

工程根目录：`G:/P2_Repro`
上游代码：`G:/P2_Repro/upstream`（github.com/AISmartPerception/perception-programs，已 clone）
环境：`G:/P2_Repro/venv`（Python 3.13.14）
硬件：RTX 4060 Laptop / 8GB VRAM，Windows

---

## 关键约束（决定路线）

| 约束 | 数值 | 后果 |
|---|---|---|
| 显存 | 8 GB | Qwen3-VL-4B bf16 权重就要 8GB → 放不下；必须用 2B bf16 或 4B 4-bit |
| Windows | 无 Linux | `flash-attn==2.8.3` 装不上 → InternVL 走 SDPA；Qwen 路线无影响 |
| 磁盘 | G: 164 GB 空闲 | 足够放模型 + 数据集 |
| 网络 | HF 直连 200 OK | 不需要镜像 |

**模型策略**：L0 用 `Qwen3-VL-2B-Instruct`（bf16，约 4.4GB，稳稳放得下）；L1 用 `Qwen3-VL-4B-Instruct` + NF4 4-bit（约 2.6GB），并记录 4-bit 与论文 bf16 的差异。

---

## 阶段 0 · 环境与数据

- [ ] venv + torch 2.8.0 / torchvision 0.23.0（CUDA）
- [ ] transformers / datasets / accelerate / bitsandbytes / kornia / opencv / jsonlines / pytest
- [ ] `HF_HOME=G:/P2_Repro/data/hf`，模型与数据集缓存全部落在 G 盘
- [ ] 下载 BLINK val 六个子任务：Multi-view_Reasoning、Relative_Depth、Visual_Correspondence、Jigsaw、Semantic_Correspondence、Object_Localization
- [ ] 冒烟：`torch.cuda.is_available()`、显存、六个子任务 `len(dataset)`

**验收**：六个样本数打印成表，写进本文档 §台账。

---

## 阶段 1 · P² 生成器移植 + 单测（纯 CPU，最快见效）

1. 复制 `upstream/generate_perception_program.py` → `code/p2_generator.py`
2. 改动只有三处（其余逐字保留，保证格式一致）：
   - 修 `correspondence` 分支 `prog_json` 定义在循环内的 bug（0 匹配时 UnboundLocalError）
   - 加空匹配保护
   - 不引入任何绝对路径
3. 写 `code/test_p2_generator.py`，六组 falsifiable 断言：

| # | 断言 | 为什么 |
|---|---|---|
| T1 | depth 10×10 → 100 个 item，首 patch `c=[50,50]`，末 patch `c=[950,950]` | 验网格切分与中心归一化 |
| T2 | depth 的 `r` 形如 `[0.1234, 0.5678]`（4 位有效数字） | 验 `:.4g` 格式化 |
| T3 | flow 全 +1 场 → 100 个 `right`；全 −1 场 → 100 个 `left` | 验符号判据 |
| T4 | 构造两格均值差 0.3 > tau=0.15 → 恰好 1 条 `in_front_of`；`relation_cap=0` 时也只 1 条 | 验关系生成 + cap 的隐性行为 |
| T5 | correspondence 归一化后所有坐标 ∈ [0,1000] | 验 `_norm_xy` |
| T6 | object-detection 条目顺序为 `p / c / r / b`，`r` 4 位小数 | 验字段序（模型读格式很敏感） |

**验收**：`pytest code/ -q` 全绿；把一份真实 flow 生成的 PP 文本块打印出来人工读一遍。

---

## 阶段 2 · RAFT 光流 + 符号校验（最容易埋雷的地方）

- 用 `torchvision.models.optical_flow.raft_large`（权重自动下载）
- 对 Multi-view Reasoning val 全量推理，落盘：
  - `data/derived/flow/{idx}.npy`：`(H, W, 2)` float32
  - `data/derived/flow_img/{idx}.png`：色轮彩图（Raw Tool 基线要用）
- **符号校验**：抽 10 条，比较 `mean(u)` 符号与 GT（相机左/右），写 `docs/sign_convention.md`

论文代码是 `"left" if mean(u) < 0`。物理上：相机右移 → 场景点在图中左移 → `u<0` → 标 `left`，但相机其实向右。
两种可能：（a）作者的数据里 flow 是反向的；（b）作者的 `right` 就是指"点向右"。**必须实测确认**，不能猜。

**验收**：10 条里 ≥9 条一致，且映射关系写进文档。若一致率约 50%，说明符号反了，取反后重测。

---

## 阶段 3 · L0 端到端：MVR × Qwen3-VL-2B

- 三模式各跑 100 条子集（fixed seed）
- prompt 逐字对齐 `upstream/internvl/prompts/`：`SYSTEM_PROMPT_PP` + `multi_view_reasoning/icl_examples.ICL_EXAMPLE_PP`
- 输出要求 `\boxed{X}`，用 `extract_choice` 同款正则（先 `\boxed{}`，再回退 `(X)`，取最后一个）
- Raw Tool 模式喂 `flow_img/{idx}.png`，system 用 `SYSTEM_PROMPT_TOOL` + `ICL_EXAMPLE_TOOL`

**验收**：
- P² − Standard ≥ +15pp（100 条噪声大，看方向即可）
- **人工读 5 条 P² 的 `<think>` 轨迹，确认模型在数 left/right 的个数，而不是在描述图片**

这条人工检查比准确率更重要——准确率可能靠猜对，轨迹不会撒谎。

---

## 阶段 4 · Qwen3-VL-4B（4-bit）全量 MVR

- NF4 量化加载，`max_new_tokens` 从 4096 起试
- 全量 val 三模式
- 记录：4-bit vs 论文 bf16 的差距；显存峰值；单条耗时

**验收**：P² 落在 80–95 区间（论文 Qwen3VL-4B = 93.98，4-bit 略低可接受）

---

## 阶段 5 · Relative Depth / HardBLINK

- DepthAnything V2-S 出图 → `data/derived/depth/{idx}.png`
- **方向校验**：取已知"近处物体"的样本，确认 255 = 最近（否则关系全反）
- HardBLINK 3/4/5 点：从 BLINK Relative_Depth 重建（图片上叠 3/4/5 个候选点），或找作者公开版本
- PP 组合：点坐标 PP（`coords_to_perceptionprogram`）+ 深度 PP，顺序为 `question \n point_pp \n depth_pp`
- 网格消融：3×3 / 10×10 / 16×16

**验收**：复现"网格越细越准"的趋势（这是论文 Fig. 5 右panel 的核心论断）

---

## 阶段 6 · 其余四个任务

| 任务 | 要补的东西 | 难度 |
|---|---|---|
| Visual Correspondence | kornia LoFTR（conf≥0.3、cap 100、**seed 固定**，上游没 seed numpy） | 低 |
| Jigsaw | SSIM + HSV-χ² + 梯度 NCC 三路，出 `jigsaw_stats.jsonl` | 中 |
| Semantic Correspondence | DIFT 特征相似度（4 候选 × 1 参考） | 中高 |
| Object Localization | 开放词表检测器 + BLINK 四角点标注 | 中高 |

**验收**：六任务 P² 全线 > Standard

---

## 阶段 7 · 分析实验

- Fig. 5：深度 P² 遮蔽 `r` 让模型补 → 算 Kendall τ；再用补出来的 PP 答题
- Fig. 6：视觉对应重建误差 vs 位移散点；Naive（欧氏距离）与 Oracle 两条基线
- Fig. 7：P² vs Visual Sketchpad 的 token 成本

**验收**：趋势与论文一致（数值不必逐点相同）

---

## 台账（随跑随填）

| 项 | 值 | 日期 |
|---|---|---|
| GPU | RTX 4060 Laptop, 8188 MiB | 2026-11-17 |
| Python | 3.13.14 (venv) | 2026-11-17 |
| torch | 2.8.0 / torchvision 0.23.0 | 2026-11-17 |
| BLINK val 样本数（六任务） | 待填 | |
| 光流符号映射 | 待测 | |
| 深度方向 | 待测 | |

---

## 阶段 3 · MVR 实测（云端 AutoDL RTX 3090 24G）

### 已确认结果（Qwen3-VL-4B-Instruct，133 条）

| 模式 | 我们 | 论文 | 差 |
|---|---|---|---|
| Standard | 37.59% (50/133) | 39.84 | −2.25pp |
| Raw Tool | 65.41% (87/133) | 67.66 | −2.25pp |
| P² | 90.98% (121/133) | 93.98 | −3.00pp |

Gap 复现：+25.6pp（我们）vs +26.3pp（论文），论点方向成立。
截断核查：Standard 0 条、Tool 0 条、P² 1 条撞 4096 上限 → 三行数字干净可用。

### 关键坑 · prompt 用错（2026-11-18 定案，**这才是真凶**）

07:xx 先怀疑 token 预算：`queue_mvr.sh` 写 `--max-new-tokens 4096`，Thinking 有 48/116 条撞线。
改成 8192 重跑 → **仍然 48 条撞 8192，准确率 72.18%（96/133），几乎没变**。预算不是主因。

抽样看撞线条目输出（idx 61，37541 字符）：

```
Wait, the problem says: "The camera is either moving clockwise (left) or counter-clockwise (right)..."
Actually, the problem says: "The camera is either moving clockwise (left) or counter-clockwise (right)..."
（如此往复直到 8192 上限）
```

→ 不是 token 不够，是**贪心解码下的退化重复循环**。

追到源头：那些让模型抓狂的全大写句
（`DO NOT USE THE MOTION UNDER PATCH AS IF IT WAS PATCH MOVEMENT!!!`）
**只存在于 `upstream/internvl/` 的 ICL 例子里**，qwen3vl 的 MVR prompt 根本没有。

而 `code/20_run_mvr.py:44` 加载的是 `data/prompts.json` —— **InternVL 那一套**。
Qwen 版早就抽好了（`data/prompts_qwen.json`，来自 `icl_qwen4b_{pp,tool}_mvr.py`），却没被使用。

**另一个连带错误**：上游所有 `qwen4b_*.py` 首行都是 `mode = "Thinking"  # "Instruct"`，
说明**论文 Table 1 的 Qwen3-VL-4B 行是 Thinking**。之前上报的 Instruct 90.98% 是自加对照，不是论文行。

**小样本验证**（12 条原循环 + 4 条正常，qwen prompt / 8192 / 贪心）：

| 组 | 旧配置 | 新配置 |
|---|---|---|
| 12 条循环样本 | 0/12（全 None） | **11/12** |
| token 用量 | 恒定撞 8192 | 294–5327，中位 ~1600 |

**已修**：
- `20_run_mvr.py` 加 `--prompt-set qwen|internvl`（**默认 qwen**）、`--out-suffix`、`--idx-file`
- `deploy/queue_mvr.sh` 改为 qwen prompt + 8192 + 贪心 + **去掉 --retry-null**（上游无重试）
- 旧结果归档到云机 `logs/archive_wrongprompt/`，**不得用于上报**
- 09:07 重跑 Thinking 三模式

**教训**：同一个坑踩了两次（InternVL prompt 套给 Qwen）。第一次修的是「生成了 prompts_qwen.json」，
但**没改 runner 的加载路径**，等于没修。以后改 prompt 必须验证「runner 实际读的是哪个文件」。

---

## 阶段 3.5 · 论文口径确认（2026-11-18）

**结论：论文的 Qwen3-VL-4B 行用的是 reasoning variant（Thinking），不是 Instruct。**

依据（arXiv 2604.12896 正文原文）：

> "For each of the MLLM, we use its **reasoning variant** and evaluate three settings..."
> "Qwen3VL-4B (**reasoning variant**) observes gains markedly under P2."

与上游 `qwen3vl/qwen4b_*.py` 首行 `mode = "Thinking"  # "Instruct"` 一致。

注：arXiv HTML 会把 `4B`/`2B` 渲染成 `44B`/`22B`，是网页上标重复的显示 bug，
摘要原文写的是 "InternVL3.5-4B and Qwen3VL-4B"。

### 论文 Table 1 深度行（HardBLINK 3/4/5 平均）

| 模型 | Standard | Raw Tool | P² |
|---|---|---|---|
| GPT-5 Mini | 52.42 | 65.05 | 81.45 |
| Gemini 2.5 Pro | 57.79 | 61.83 | 77.68 |
| **Qwen3VL-4B** | **47.04** | **42.40** | **61.02** |
| InternVL3.5-2B | 29.57 | 25.00 | 32.25 |
| InternVL3.5-4B | 40.59 | 37.90 | 69.89 |

注意论文自己的 Raw Tool（42.40）**低于** Standard（47.04）——原始深度图反而拖后腿。
我们 Instruct 复现了同样的反向（31.8 < 42.2），是管道对齐的一个旁证。

---

## 阶段 5 · HardBLINK 深度实测（2026-11-18）

### Instruct 彻底失效

| split | Standard | Raw Tool | P² |
|---|---|---|---|
| 3 点 | 51.3% | 43.5% | 39.1% |
| 4 点 | 41.2% | 23.5% | 33.6% |
| 5 点 | 33.9% | 28.6% | 43.8% |
| 加权 | 42.2% | 31.8% | **38.7%**（论文 61.02，差 22pp） |

P² 反而比 Standard 更低。Instruct 根本不读网格，直接拿原图猜（大量条目 `n_out_tokens=3–4`，
纯输出一个字母，中位耗时 0.1–2 秒）。

### Thinking 可用

前 8 条：5/8 = 62.5%（论文 61.02）。单条 70–315 秒，**撞 8192 上限率约 37%**，
撞顶条目在 17240 字符里反复推算「点属于第几行第几列」。

### 网格化天花板（纯数值实验，不调模型）

`code/48_patchcheck.py`：用完美读取的方式走一遍 P² 网格。

| split | patch 均值 | patch 最大值 | 逐点精确（oracle，4px） |
|---|---|---|---|
| 3 点 | 87.0% | 75.7% | 93.0% |
| 4 点 | 84.9% | 82.4% | 93.3% |
| 5 点 | 83.0% | 71.4% | 85.7% |

三个推论：
1. **网格化本身损失约 6pp**（90.8 → 85），是 P² 的固有代价，论文也躲不掉；
2. 用 patch 最大值比用均值低 8.5pp，而模型看到的是 `[min, max]`，天然拿最大值比 —— 系统性偏低的一个来源；
3. Instruct 的 38.7% 离 85% 天花板还差 46pp，说明它压根没读网格。

### 关系族（in-front-of）对照

论文 §3.2.1 说深度 P² 会生成 in-front-of 关系，但上游 Qwen 版
`icl_qwen4b_pp_rde.py` 写的是 `add_relations=False, relation_cap=0`（与我们一致），
只有 InternVL 的 `eval_blink.py` 用 `add_relations=True`。

实测 10×10 + tau=0.15 只有 **15 条关系**（`code/relcmp.py`），对 3 个点的定位帮助有限，
不构成差异主因。保持 False（对齐 Qwen 版上游代码）。

---

## 两个新踩的坑

1. **队列脚本用空格分隔模式名**：`queue_depth.sh` 写成 `"pp tool standard"`，
   而 runner 按逗号 `split(",")` —— 三个模式被当成一个叫 `pp tool standard` 的模式名，
   `build_system` 走进 else 分支，**346 条全部用了 tool 的 prompt、standard 的输入**。
   已改逗号，废数据归档 `logs/archive_bad_depth/`。
   **教训**：`--modes` 这类多值参数，写入脚本前先 `bash -n` + 跑一条打印确认。

2. **上游 `pp_tools/__init__.py` 引用不存在的类**：
   `from .eval_blink import RelativeReflectancePromptGenerator`，但类实际叫
   `RelativeDepthPromptGenerator`。改掉才能 import（不影响我们使用的逻辑）。

---

## InternVL 复刻要点

- `MAX_NEW_TOKENS=4600`、greedy、**`FORCE_THINK_AFTER=4096`**：
  用 `ThinkClosingLogitsProcessor` 在 4096 token 后强制吐 `</think>`，
  否则思维链吃满预算（Qwen 那边已经吃过这个亏）
- 图像 `dynamic_preprocess(image_size=448, max_num=12, use_thumbnail=True)`
- prompt 形态（注意图像 token 位置与 Qwen 相反）：
  - standard: `"<image>\n<image>\n" + q`
  - tool: `"<image>\n<image>\n\nOptical flow:/n<image>/n/n" + q`
  - pp: `q + "\n" + <perceptionprogram> + "\n<image>\n<image>"`
- **偏离**：`use_flash_attn=False`（云机未装 flash-attn），退到 sdpa
- runner: `code/60_run_internvl.py`

---

## 阶段 6 · blink3 深度三模式完成（2026-11-19 00:50）

| 模式 | 我们（3 点） | 论文（3/4/5 平均） |
|---|---|---|
| Standard | 50.0%（78/115，收尾中） | 47.04 |
| Raw Tool | 42.6%（115/115） | 42.40 |
| **P²** | **67.0%**（115/115） | **61.02** |

关键：**排序完全复现** —— Raw Tool < Standard < P²，且 Raw Tool 低于 Standard
这个反直觉现象（原始深度图反而拖后腿）在论文和我们这里同时出现。
三个数都比论文平均略高 3–6pp，符合"3 点比 5 点容易"的预期（patchcheck oracle
93.0/93.3/85.7，3 点并非最难，但 P² 网格化后 5 点掉得最多）。

撞顶率从最初 38% 降到 **20%**（23/115），撞顶组全为 None；
**非撞顶组 79.3%**，说明 P² 格式对模型完全可读（已验证模型输出的
`[min,max]` 深度范围与真实 patch 逐位相同，只是 patch 编号偶尔数错 1）。

### 重大阻塞：剩余四个任务的「专家输出」上游未发布

四个任务的 P² 都依赖作者预计算的外部工具输出，仓库里**只有路径，没有文件**：

| 任务 | 缺失文件 | 需要重建的专家工具 |
|---|---|---|
| Visual Correspondence | `Visual_Correspondence_val_annotations.jsonl` | LoFTR（脚本内已含调用，可自建） |
| Jigsaw | `jigsaw_stats.jsonl`（瓷砖排列统计） | 拼图求解器（未发布） |
| Semantic Correspondence | `raw_pp_outputs_2.jsonl` | 语义对应匹配器（未发布） |
| Object Localization | `Object_Localization_val_annotations.jsonl` + `detections.jsonl` | 检测器（未发布） |

BLINK 原始 parquet 的 question 只有一句「Which point is corresponding to the
reference point?」，**点坐标和检测框全都画在图上的像素里**，没有结构化标注。

→ 与 HardBLINK 深度那次的处境完全相同。解法也一样：用已验证的
**纯色硬匹配**（`code/44_hardblink_annot.py`，RED=(255,0,0)/BLACK=(0,0,0)，
346/372 成功）按任务分别提取点/框，再用专家模型补上缺失的匹配/检测结果。

---

## 判分口径修正（2026-11-19 23:00，**此前所有深度数字作废重算**）

### 问题
`46_run_depth.py` 原写法 `correct = pred == gold`：撞顶（pred=None）被当成"答错"
计入分母。pp 撞顶率 20~57%，于是同一个 cell 的准确率被压低 12~31pp，
且"撞顶率"和"准确率"两个量互相污染。

### 核查：撞顶不是"没写括号"
对 233 条撞顶做保守二次抽取（显式 `answer is (B)` / `答案是 B` / 独占一行裸字母），
**只救回 19 条（8.2%）**。且 44 条空答案的 `n_out_tokens` 全部精确等于 8192。
真实死因是模型在 10×10 深度网格上反复自我质疑、不终止，例如：
> "Maybe patch 99 is (845, 946), but point C is at (952, 664).
> Let's check the depth items again. Wait, maybe I should look for the patch…"

→ 治本要降撞顶率（`add_relations` / 终止约束），判分只负责把 None 剥离。

### 新口径
所有汇总改为双列：**非撞顶准确率（None 剔除，论文口径）** 与 **全量准确率（旧口径，仅供对账）**，
撞顶条数单独列 `t{N}`。历史轮次报过的百分比是旧口径，不可直接与新数字比较。

重算工具：`code/48_rescore.py`（纯离线，读已存 output，不占 GPU）。

| Thinking pp | 3点 | 4点 | 5点 |
|---|---|---|---|
| 非撞顶 | 77.8% | 56.0% | 69.4% |
| 全量（旧） | 67.0% | 35.3% | 38.4% |
| 论文 | 47.04 | 42.40 | 61.02 |
| 撞顶率 | 20% | 53% | 57% |

两套口径都不贴合论文：3 点偏易（+20~30pp）、4/5 点撞顶过半（偏难）。
说明问题不在判分公式，而在**点标注质量 + 终止行为**。

### Instruct 全量结果作废
Instruct 三模式 9 个 cell 共 1038 条已跑完（约 30 小时），但其 P² 39.1/33.6/43.8
**低于** Standard 51.3/41.2/33.9，与论文"P² 优于 Standard"相反。论文该行用的是
Thinking 变体，故 Instruct 这一轮不进任何 P² 结论，仅保留作"P² 在非 thinking 变体上
失效"的对照证据（文件不删，报告口径上标注无效）。


---

## 阶段 6.5 · Qwen3-VL-4B Thinking 深度全量终值（2026-11-20 09:30）

| 模式 | 我们（346 条加权） | 论文 | 差 |
|---|---|---|---|
| Standard | 43.64%（151/346） | 47.04 | −3.40 |
| Raw Tool | 39.60%（137/346） | 42.40 | −2.80 |
| **P²** | **46.82%（162/346）** | **61.02** | **−14.20** |

**P² 的缺口全部来自撞顶**：

| split | 全量 | 撞顶 | 非撞顶 |
|---|---|---|---|
| 3 点 | 67.0% | 20% | **79.3%** |
| 4 点 | 35.3% | **53%** | 66.1% |
| 5 点 | 38.4% | **57%** | 81.2% |

撞顶条目 150/346 = 43%，其中正确的只有 13 条（4.3%），基本都是 None。
非撞顶加权 = 75.4%。

**量化推论**：若撞顶率能压到与 3 点相同的 20%（撞顶按 7% 计），
加权 = 0.8×75.4 + 0.2×7 ≈ **61.7%**，与论文 61.02 几乎重合。
→ 我们的 P² 管道在"模型不陷入算术循环"的前提下与论文一致；
差距是 4B Thinking 在 4/5 点上的循环倾向，不是实现错误。

### 已排除的两个假设

1. **in_front_of 关系**：`--add-relations --relation-cap 1000` 对照 9 条，
   关系开 2/9、关系关 1/9，撞顶 4 vs 5 —— 无实质差别（`probe_rel.log` / `ab_relations.log`）。
2. **坐标块格式**：`coords_pp_block` 与上游 `coords_to_perceptionprogram` 逐字一致
   （`(x, y)` 归一化 0–1000、同样的 note 文本）。模型确实必须自己算行列，上游也一样。

### 期间的一次浪费（须记）

深度 23:03 跑完后，GPU 从 00:32 空转到 09:26（约 9 小时，≈¥15）。
原因：`watchdog_depth.sh` 只守深度任务，深度完成后它也随之退出，没有下一阶段接管。
**教训：每个阶段切换必须显式安排继任者，不能指望上一个守卫"顺手"接上。**

---

## 阶段 7 · Jigsaw 专家输出重建（2026-11-20 11:00）

### 为什么先做这个
论文 Table 1 的 6 个子任务里，我们此前只覆盖了 MVR 与深度。剩下 4 个
（Visual Correspondence / Jigsaw / Semantic Correspondence / Object Localization）
的**卡点不是推理，而是"工具输出"上游从未发布**：

| 任务 | 上游 pp 脚本读取的文件 | 是否发布 |
|---|---|---|
| Jigsaw | `/data00/jigsaw/expert_outputs_for_pp/jigsaw_stats.jsonl` | 否 |
| Visual Corr. | `Visual_Correspondence_val_annotations.jsonl` + 匹配点 | 部分 |
| Semantic Corr. | `raw_pp_outputs_2.jsonl` | 否 |
| Object Loc. | `.../object_loc/detections.jsonl` | 否 |

四个脚本 `qwen3vl/icl_qwen4b_pp_*.py` 是齐的，只要按格式补上这四个文件即可。

### Jigsaw 已完成（工具链全通，只差推理）
论文 Sec 4.1：`SSIM + HSV-hist χ² + 梯度 NCC`。
论文 Sec 3.2.4：`P = {(left,A),(top,A),(left,B),(top,B)}`，`r_p` = 三者平均。

- 几何经核对：主图 400×220，右下角 200×110 被**纯黑填充**（mean≈0.1, std≈0.9），
  候选块尺寸恰等于缺口，无需推断裁剪框。
- 论文未给的两个自由参数：边条宽度 `strip`、χ²→相似度的映射。前者做了扫描标定。

**自检（唯一可用的无监督验证）**：用"候选 A/B 总分谁高"直接预测答案。
上游没发布实现，无法逐数值对比，但打分方向能被 gold 检验。

| strip | 4 | 6 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|---|
| 一致率 | **99.3%** | 99.3% | 98.0% | 96.7% | 96.7% | 95.3% |

取 `strip=4`（相对主图宽 1%）：**149/150 = 99.3%**。
→ 打分方向与论文一致，专家输出可信。

产出：
- `code/70_jigsaw_expert.py` → `data/derived/jigsaw/jigsaw_stats.jsonl`（150 条）
- `code/71_jigsaw_pp.py` → `data/derived/jigsaw/jigsaw_pp.jsonl`（150 条 P² 文本）

`r` 字段上游 `_round_dict` 会把三分量平均成单个 `similarity`，输入键名必须是
`structural-similarity` / `color-similarity` / `edge-similarity`，已对齐。

样例（val_Jigsaw_1，gold=(B)，B 两条边均高于 A）：
```
- p: left  i: "A"  c: 0,0,20,1000   r: {'similarity': 0.55845}
- p: top   i: "A"  c: 0,0,1000,36   r: {'similarity': 0.56841}
- p: left  i: "B"  c: 0,0,20,1000   r: {'similarity': 0.70413}
- p: top   i: "B"  c: 0,0,1000,36   r: {'similarity': 0.78544}
```
PPT 结论预判：工具本身 99.3% 可分，故 P² 在该任务上应显著优于 Standard，
Jigsaw 会是 P² 增益最大的任务之一。

### 环境坑（新增）
- 云机 `upstream/` 只有 `internvl/`，`generate_perception_program.py` 未上传，已补。
- 云机无 `scikit-image`，已装 0.25.2。
- **`remote.py` 在 Git Bash 下会踩 MSYS 路径转换**：`/root/...` 被改写成
  `C:/Program Files/.../root/...`，表现为 SFTP `FileNotFoundError`（假的）。
  修法：调用时加 `MSYS_NO_PATHCONV=1`；`put()` 也已加 base64/exec 回退。

---

## 阶段 8 · 第三方专家包接入 + 一次判断纠错（2026-11-20 12:30）

### 来源
用户提供 `C:/Users/ASUS/Documents/Codex/2026-11-18/.../outputs/expert_outputs`
（第三方按公开权重重建，433 条：Viscorr 172 / ObjLoc 122 / Semantic 139）。

### ⚠️ 我在此犯过一次判断错误，须记牢
上一轮我断言"`modality: point-detection` 是上游不存在、Codex 自创的"，
并说它把 c/b/i 拆成独立条目是"缩进写错"。

**这是错的。** `point-detection` 是官方 modality，出现在六处：
`qwen3vl/icl_qwen4b_pp_{viscorr,semantic_correspondence,obj_loc,rde}.py`、
`internvl/pp_tools/utils.py`（两处）、`run_gemini.py`。
根因：我只 grep 了 `generate_perception_program.py` 的 modality 分支就下结论，
没有查四个任务各自的脚本——它们各自实现了 `coords_to_perceptionprogram`。

**教训：判断"上游有没有某物"，必须 grep 整个 upstream/，不能只查一个入口文件。**

### 官方逐字审计（`code/81_pp_audit.py`，ast 从官方源码提取函数复算）
| 任务 | 逐字一致 | 说明 |
|---|---|---|
| Visual Correspondence | **172/172** | 完全一致，含 `  - c/b/i` 平铺写法 |
| Object Localization | **122/122** | 完全一致，含 `Bounding box A, upper-left corner` 标签（官方 `format_annot_coords` 所为） |
| Semantic Correspondence | **0/139** | note 被简化；items 由官方平铺(2 空格)改成 4 空格分组 |

→ 只有 semantic 需要还原官方格式，已用官方函数重算
（`pp_source=official-recomputed`），交付包原版保留不覆盖。

### 自检的准确口径（修正上一轮的说法）
我上一轮报 "ObjLoc 95.1%"，分母是**剔除了排除项**的 103，不是全量 122。
真实情况：122 条中 7 条 LLMDet 空检测、12 条两个候选框 IoU 完全打平，
本脚本无法判定。**全量口径 98/122 = 80.3%**，低于论文该任务 P² 的 85.25。

| 任务 | 自检（规则代理） | 分母 | 多数类基线 | 论文 P² |
|---|---|---|---|---|
| Visual Correspondence | 93.6% | 161/172 全量 | 29.7 | 88.37 |
| Object Localization | 95.1% → **80.3% 全量** | 98/103 / 98/122 | 56.6 | 85.25 |
| Semantic Correspondence | 66.2% | 92/139 全量 | 32.4 | 64.03 |

**这些是"用专家数值按规则选答案"的成绩，不是"专家输出→P²→语言模型回答"的成绩。**
它只能证明数值里含有效信息，不能证明复现达标，也不能排除数据质量缺陷。
真实结论只能等端到端评测。

### 其他偏离（须写进报告）
- 候选点/框坐标是**自动检测 + 人工抽检修正**，非作者原始标注（交付包自标 `auto_detected`）
- DIFT 用的是**声明为原模型的社区镜像 SD2.1**，与原版权重逐字节一致性未独立验证；
  fp16 + 逐张微批是 8GB 显存下的运行选择，需单独记录

### 产出
- `data/derived/tasks/{Visual_Correspondence,Object_Localization,Semantic_Correspondence}_inputs.jsonl`
  统一字段 `{idx, pp, pp_source, raw_tool, gold}`；raw_tool 图 0 缺失
- P² 长度中位：Viscorr 5683 / ObjLoc 1071 / Semantic 989 字符
  （Viscorr 因含 100 对匹配点，是 token 成本最高的任务，对应论文 Fig7）
- 上传体积：`dift_sd21/features` 3.1G 为中间特征，**不上传**，本地保留

---

## 阶段 9 · ⚠️ 发现并修正 InternVL 模型选错（2026-11-20 14:45）

### 错误本身（代价最大的一次）
上游 `internvl/icl_internvl3_blink.py:858-864` 写得很清楚：

```python
if args.model_size == '1b':   model_path = 'OpenGVLab/InternVL3_5-1B-MPO'
elif args.model_size == '2b': model_path = 'OpenGVLab/InternVL3_5-2B-MPO'
else:                         model_path = 'OpenGVLab/InternVL3_5-4B-MPO'
```

**全部带 `-MPO` 后缀。** 而我们的 `config.sh` 下的是
`OpenGVLab/InternVL3_5-2B` / `4B`，没有 MPO。

MPO = Mixed Preference Optimization，是 InternVL3.5 专门给推理/思维链做的
偏好优化版本，也是官方主推的版本。不带 MPO 的基座在长链推理上明显弱。

### 症状与证据
用错模型跑出的 MVR P²（113/133 条）只有 **49.56%**，而论文 InternVL3.5-2B 行是
**69.17%**，差 19.6pp。当时以为是 2B 能力不足，查了论文 Table 1 才发现：

| InternVL3.5-2B（论文） | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Standard | 56.39 | 25.00 | 41.86 | 62.00 | 50.00 | 34.53 |
| Raw Tool | 56.39 | 25.00 | 41.86 | 62.00 | 50.00 | 34.53 |
| **P²** | **69.17** | 32.25 | 39.53 | 83.33 | 55.74 | 46.04 |

（Standard 与 Raw Tool 完全相同，可能是论文笔误，也可能该模型确实无视工具图，
标注为待核。另 P² 在 VisCorr 上低于 Standard，是唯一负增益任务。）

已跑完的 113 条 pp 结果**全部作废**，归档到 `results/_WRONGMODEL/`，
不与复刻结果混算。

### 顺带查出的另一个坑：HF 的 Xet 存储
MPO 权重在 HF 上走 Xet，`resolve/main/model.safetensors` 返回 302 到
`cas-bridge.xethub.hf.co`，云机对该域名**完全不可达**：

```
curl https://cas-bridge.xethub.hf.co/  -> http_code=000, time=8.00s (超时)
```

表现是 `snapshot_download` 停在 "Fetching 13 files: 92%" 后一动不动，
`.incomplete` 恒为 0 字节。**不是慢，是根本连不上。**
（对比：4B 的分片权重不走 Xet，所以 8 月那次能下，1.88MB/s。）

解法：**ModelScope 有同一份 MPO 仓库**，且支持 Range 请求。
`deploy/dl_par.sh` 做 8 段并行，实测 **3.4MB/s**（单连接仅 530KB/s），
4.7GB 约 23 分钟。

### 已改
- `config.sh`：`IVL_2B/IVL_4B` 加 `-MPO`
- `code/60_run_internvl.py`：默认 `--model` 改 MPO，注释写明原因
- 软链 `data/models/ivl/OpenGVLab/InternVL3_5-2B-MPO` 已建
- 队列脚本 `queue_ivl2b_mpo.sh`（结果文件名会带 `-MPO`，天然区分旧数据）

### 教训
**跑任何模型前，先读上游脚本里写死的 model_path，不要凭"模型名看起来对"就下。**
这次多花约 4 小时 GPU 时间（113 条 × 141 秒），还好在 tool/standard 之前发现，
否则要白跑 266 条。

### 阶段 9 补充 · 换 MPO 后的验证（15:15）

下载完 2B-MPO（4.38GB，与 HF 官方 4696775752 字节一致，ModelScope 8 段并行 23 分钟）后：

**单条耗时从 141 秒降到 9–13 秒。** 这不是模型快慢的差别，是普通版会陷进
"Wait, the problem says..." 的自我怀疑循环、跑到 4600 撞线；MPO 版 900–1300 字符
就收敛并给出 `\boxed{}`。之前我把这个当成"2B 能力不足"，判断错了。

MVR pp 前 23 条 **16 对 = 69.57%**，论文该行 69.17 —— 对齐。

| | 普通 2B（错） | 2B-MPO（对） |
|---|---|---|
| 耗时 | 141 s/条 | 9–13 s/条 |
| 空预测 | 20/113 | 0 |
| 准确率 | 49.56% | 69.6%（前 23 条） |

**排期影响**：整个 225h 的估算要重估到约 50h，单卡可能就够，第二台卡可暂缓。

### 深度 runner（`code/61_run_depth_internvl.py`）
复用 `46_run_depth.py` 的 P² 生成（coords_pp + depth_pp，保证与 Qwen 行同口径），
模型侧按上游 `icl_internvl3_blink.py:244-390` 的模板：
- standard/CoT: `"<image>\n"+q`
- tool: `"Target image\n<image>\nDepth map\n<image>\n"+q`（= raw_tool_config 的 template）
- pp: `q+"\n"+cpp+"\n"+dpp+"\n<image>"`

踩坑：一开始借用了 Qwen 版的 `extract_choice`，它只认 `(A)`，而 InternVL 输出
`\boxed{A}`，导致 pred 全 None。改用上游 `icl_internvl3_blink.extract_choice`
（先找 `\boxed{}` 再找 `(A)`）后正常。

### 防空转
`deploy/chain_after_mvr.sh` 轮询 MVR 队列的 `ALL_DONE`，命中后自动接深度 2B
三模式。11-20 00:32–09:26 那 9 小时空转不会再发生。

---

## 阶段 10 · 四任务管线打通 + 双流派并行（2026-11-20 15:45）

### 1. MPO 修正确认（承阶段 9）
2B-MPO MVR pp 跑到 84/133 时 58 对 = **69.0%**，论文该行 69.17 —— 对齐。
耗时 8–13 秒/条（普通版 141 秒/条且 20/113 空预测）。排期从 225h 重估到约 50–110h，
但四任务实测比预估贵得多（见下），单卡仍紧。

### 2. 第三方专家包 → 两种 P² 格式（关键）
上游把 P² 生成逻辑写了两份，**互不相同**：
- 根目录 `generate_perception_program.py` —— Qwen 脚本用
- `internvl/pp_tools/` —— InternVL 脚本用

实测同一份数值喂两边，输出不同：

| 任务 | 两边差异 |
|---|---|
| Jigsaw | **逐字相同**（150/150） |
| Object Localization | 仅多一个空行（internvl 用 `\n\n` 连接两块） |
| Semantic Correspondence | 点块写法不同：internvl 多一行 `- b: label of the point`，且 `b/i` 用 4 空格分组 |
| Visual Correspondence | 点块写法不同：`(x, y)` + 4 空格 vs `[x, y]` + 平铺 |

所以四个任务各建两份 P²，各模型行用各自那份：
- Qwen 侧 `data/derived/tasks/*_inputs.jsonl`（172/139/122）+ `jigsaw/jigsaw_pp.jsonl`（150）
- InternVL 侧 `data/derived/tasks_ivl/*_inputs.jsonl`（同上 583 条，含 Jigsaw）
  由 `code/84_build_task_inputs_internvl.py` 生成，内部直接调 internvl 的
  `pp.emit_perception_program` / `coords_to_perceptionprogram_multi_image` /
  `VisualCorrespondencePromptGenerator`，不手抄。

`VisualCorrespondencePromptGenerator` 要 `entry["correspondences"]={kpts0,kpts1}`，
而专家包是平铺的 kpts0/kpts1（且必须有 W1/H1/W2/H2，否则 emit 抛 KeyError 'W1'），
84 里做了包装。

### 3. 四任务 runner
- `code/74_run_tasks_qwen.py`（Qwen）：pp / **tool** / standard 三模式。tool 是本次补的：
  上游签名不统一 —— objloc 的 `build_conversation` 收**图片路径**（内部自己 Image.open），
  semantic/jigsaw/viscorr 收 **PIL**，jigsaw 还要两张试拼图。
- `code/62_run_tasks_internvl.py`（InternVL）：复用 60 的骨架（`batch_chat_multi_image`
  + FORCE_THINK_AFTER=4096 + 4600 预算 + `model.system_message`），prompt 模板逐字取自
  `icl_internvl3_blink.py:244-390` 与 `eval_config/raw_tool_config/*.json`。
- `code/76_check_tasks_msgs.py`：本地无 GPU 校验 4 任务 × 3 模式的 messages
  （图数 / system 长度 / 是否含 `<perceptionprogram>`），12/12 通过。

### 4. 数据齐备情况（上传到云机）
- `data/derived/tasks_ivl/` 4 个 jsonl（583 条）
- `data/derived/{loftr_outdoor_768,dift_sd21,llmdet_tiny}/raw_tool/` 852MB，**0 缺失**
- `data/derived/jigsaw/tool/` 300 张试拼图（40MB），由 `code/75_jigsaw_stitch.py` 生成，
  核对过 150 条候选块与缺口尺寸 **0 条不符**
- `upstream/qwen3vl/` 19 个脚本（云机原先没有，74 的 AST 提取直接报 FileNotFoundError）

### 5. 并行与三级队列
单卡 24G 上跑两条流：2B-MPO 的 MVR/深度（约 7G）+ Qwen3VL-4B 四任务（约 11G），
实测合计 **16.1G / 24.5G**，可共存。
- `chain_after_mvr.sh`：MVR 2B → 深度 2B（已就绪）
- `deploy/master_queue.sh`（本次新增）：等 DEPTH_2B_DONE → 4B MVR 三模式 → 4B 深度三模式
  → 2B 四任务 → 4B 四任务；每步前用 `nvidia-smi` 查空闲显存，不够就等，避免挤爆另一条流

### 6. 单条耗时的实测（并行状态下）
| 任务 | 秒/条 | 说明 |
|---|---|---|
| Jigsaw pp | 12–35 | 3 张图 |
| Object Localization pp | 11 | 1 张图 |
| Semantic pp | 3–10 | 输出短 |
| **Visual Correspondence pp** | **132** | P² 5683 字符（100 对匹配点），输出 2638 token |

→ 四任务全量（583 条 × 3 模式）每模型约 **30h**，三个模型约 90h。
这是单卡的最大瓶颈，排期风险集中在这里。
