# 单卡完整复刻路线（2026-11-20 定版）

> 用户要求：完完整整复刻论文 Table 1/2/3/4 + Fig 4–7，**不开第二张卡**。
> 本文按这个前提重排全部剩余工作，并记录本轮修正的三处「偏离上游」。

## 一、本轮修正（都指向同一件事：把偏离改回去）

| # | 问题 | 上游真实行为 | 我们原来的做法 | 处理 |
|---|---|---|---|---|
| 1 | InternVL 深度 P² 的 relations | `pp_tools/eval_blink.py:236` 传 `add_relations=True`，但 `relation_cap` 默认 **0**，生成器第一轮就 `break`，relations 块**恒为空** | `61_run_depth_internvl.py` 默认 `relation_cap=1000`，会写出 180 条 `in_front_of`，prompt 变长 | 默认改 0；已跑过的 3 条 2B 深度 pp 作废重跑 |
| 2 | InternVL 批大小 | `icl_internvl3_blink.py:26` `BATCH_SIZE = 8` | 三个 InternVL runner 都是 batch=1 | 试了 batch 8，**3090 上更差**：慢 2.3 倍（32.7s/条 vs 14.0s/条），且 8 条里 3 条预测翻转、准确率更低（padding 副作用）。**回退 batch=1**，参数保留 |
| 3 | Qwen 深度 pp 的 relations 说明 | `icl_qwen4b_pp_rde.py:214-217` 传 `add_relations=False, relation_cap=0` | `46_run_depth.py` 文件头注释写成「论文口径 add_relations=True/relation_cap=1000」，与实际代码不符（实际默认 False，行为是对的） | 只改注释，代码不动 |

第 2 条要特别记住：**「更接近上游」不等于「更接近论文数字」**。上游在 A100 上用 batch 8，我们搬到 3090 上，padding 导致的数值差异直接把准确率打下去。以可复现的 batch=1 为准，并在报告里注明这一项与上游实现的差异。

## 二、已验证的对齐项（不用再查）

- 深度场同源：`*_depth.npy` 与官方 `*_depth.png` 逐像素 corr=1.000，MAE≈0.001（8bit 量化），argmax patch 完全一致 → pp 与 tool 用的是同一份深度
- 深度 prompt 逐字对齐：`prompts_depth.json` 与上游 AST 抽出的 `system_`/`icl_{3,4,5}p_example` 仅差首尾空行与统一缩进（strip 造成），文本内容一致
- Qwen 深度 P² 输入长度：5086 token（文本 4447 + 图像 639），输出预算 8192

## 三、Qwen3-VL-4B 深度 P² 的 14pp 缺口（尚未解决）

| 模式 | 3点 | 4点 | 5点 | 均值 | 论文 |
|---|---|---|---|---|---|
| standard | 48.7 | 42.0 | 40.2 | 43.6 | 47.04 |
| tool | 42.6 | 36.1 | 40.2 | 39.6 | 42.40 |
| **pp** | **67.0** | **35.3** | **38.4** | **46.8** | **61.02** |

standard / tool 只差 3pp（正常噪声），**只有 pp 差 14pp**，且 pp 撞顶 150/346（43%）。
抽查撞顶样例：模型已经在正文里推出「point B is the closest」，但 8192 token 用尽，**来不及写出 `(B)`**，而 `extract_choice` 只认括号字母 → 判空 → 判错。
另做了一次零成本统计：撞顶条目末段最后提到的候选字母命中 gold 仅 31%/34%（接近 5 选 1 随机），所以**多数撞顶条目确实没走完推理**，不是「只差写括号」。
→ 待验证方案：`--redo-from` 挑撞顶条目、budget 抬到 12288 重跑少量样本（`46_run_depth.py` 已加该参数），先看能否收尾，再决定是否投入 150 条的全量补跑（约 21h）。

## 四、剩余工作量（按实测中位耗时，单卡两流并行）

| 模型 | 任务 | 剩余条数 | 实测 | 小时 |
|---|---|---|---|---|
| InternVL3.5-2B-MPO | MVR tool+standard | 206 | 25s | 1.4 |
| | 深度 pp/tool/standard | 1038 | 40/5/25s | 6.7 |
| | 四任务 ×3 | 1749 | 12s | 5.8 |
| InternVL3.5-4B-MPO | MVR ×3 | 399 | 30s | 3.3 |
| | 深度 ×3 | 1038 | 80/10/50s | 13.5 |
| | 四任务 ×3 | 1749 | 20s | 9.7 |
| Qwen3-VL-4B-Thinking | 四任务 ×3 | 1449 | 18s | 7.2 |
| **合计** | | **7626** | | **≈48h** |
| （可选） | 深度 pp 撞顶补跑 | 150 | 500s | +21h |

从 11-20 18:00 起，48h → 11-22 18:00；含 21h 补跑 → 11-23 15:00。
留出返工余量按 1.3 倍算 → **11-24 前后跑完主表**，11-25 前还能挤出 Fig 6/7 与 Table 3。

## 五、缺口清单（离「完整」还差什么）

1. **GPT-5 Mini / Gemini 2.5 Pro 两行完全没开始** —— 需要 API key（OpenAI + Google）。
   共 1317 条 × 2 模型，不占 GPU，key 到位后可与 GPU 任务并行跑。
2. **Fig 5（Kendall τ）** —— 需要人工/模型对 P² 与人类判断做排序标注，尚未启动。
3. **Fig 6（对应重建 + Naive/Oracle）** —— 需要跑 LoFTR 对应与重建指标。
4. **Fig 7（token 成本）** —— 纯统计，可从现有 results 直接出，零成本。
5. **Table 3（plug-and-play）** —— 论文把 P² 插到其他 backbone 上，需要确认具体设置。

## 六、队列结构（当前）

```
queue_ivl2b_mpo.sh  2B: MVR pp(133✓)→tool→standard → 写 ALL_DONE
   └ chain_after_mvr.sh  检测 ALL_DONE → 2B 深度 pp/tool/standard → 写 DEPTH_2B_DONE
        └ master_queue.sh 检测 DEPTH_2B_DONE → 4B MVR×3 → 4B 深度×3 → 2B 四任务×3 → 4B 四任务×3
74_run_tasks_qwen.py  与上面并行，跑 Qwen 四任务 pp/tool/standard（Jigsaw pp 150✓）
```

所有 runner 都带 `--resume`，中断可续。
