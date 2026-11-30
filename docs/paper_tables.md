# 原论文主表（arXiv 2604.12896v1, CVPR 2026）

> 本文件只放**论文原始数字**，作为复现对照基准。任何我方结果写入 `docs/results_*.md`，
> 不得混入本文件。
>
> 抓取来源：arXiv HTML v1（`https://arxiv.org/html/2604.12896v1`）Table 1 / Table 2。
> 注意 HTML 把 `2B`/`4B` 渲染成 `22B`/`44B`（上标重复 bug），正文与摘要均为 2B / 4B。

## Table 1 · BLINK 六任务准确率（%）

列顺序：MVR（Multi-view Reasoning）/ Depth（HardBLINK 3·4·5 点平均）
/ VisCorr / Jigsaw / ObjLoc / Semantic

### GPT-5 Mini（zero-shot）

| 设置 | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Standard | 41.35 | 52.42 | 76.74 | 76.00 | 58.20 | 53.24 |
| Raw Tool | 45.11 | 65.05 | 75.58 | 66.00 | 59.02 | 53.24 |
| **P²** | **86.47** | **81.45** | **94.19** | **91.33** | **93.44** | **64.03** |

### Gemini 2.5 Pro（zero-shot）

| 设置 | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Standard | 48.12 | 57.79 | 91.86 | 78.00 | 70.49 | 64.03 |
| Raw Tool | 33.83 | 61.83 | 91.86 | 88.00 | 57.38 | 66.19 |
| **P²** | **63.91** | **77.68** | **96.51** | **96.67** | **77.05** | **74.10** |

### Qwen3VL-4B（one-shot）

| 设置 | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Instruct | 39.84 | 41.66 | 80.23 | 79.33 | 54.10 | 59.71 |
| Standard（thinking） | 45.90 | 47.04 | 86.62 | 64.67 | 54.92 | 61.87 |
| Raw Tool | 67.66 | 42.40 | 76.16 | 60.66 | 45.90 | 62.58 |
| **P²** | **93.98** | **61.02** | **88.37** | **86.67** | **85.25** | **64.03** |

### InternVL3.5-2B（one-shot）

| 设置 | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Standard | 49.62 | 29.57 | 34.88 | 61.33 | 47.54 | 33.81 |
| Raw Tool | 56.39 | 25.00 | 41.86 | 62.00 | 50.00 | 34.53 |
| **P²** | **69.17** | **32.25** | **39.53** | **83.33** | **55.74** | **46.04** |

### InternVL3.5-4B（one-shot）

| 设置 | MVR | Depth | VisCorr | Jigsaw | ObjLoc | Semantic |
|---|---|---|---|---|---|---|
| Standard | 45.86 | 40.59 | 65.69 | 80.00 | 56.56 | 45.32 |
| Raw Tool | 75.18 | 37.90 | 64.53 | 66.67 | 54.92 | 44.60 |
| **P²** | **94.73** | **69.89** | **86.04** | **90.67** | **90.16** | **62.59** |

## 三类值得注意的论文内部反常（复现时用来判断管道是否对齐）

1. **Qwen 的 Raw Tool 在 MVR 上是 +21.8pp（45.90→67.66），在深度上是 −4.6pp（47.04→42.40）**
   —— 同一工具（光流 vs 深度图）方向相反。我们已经复现出深度的反向。
2. **InternVL3.5-2B 的 Standard 与 Raw Tool 在 VisCorr 之后四列完全相同**
   （MVR/Depth 也仅差 6.8/4.6）：疑似论文笔误，或该模型对工具图完全不敏感。标注待核。
3. **InternVL3.5-2B 的 P² 在 VisCorr 上低于 Standard（39.53 < 41.86）**，全表唯一的 P² 负增益。

## Table 2 · 附加对比（仅三列：VisCorr / Jigsaw / Semantic）

| 方法 | VisCorr | Jigsaw | Semantic |
|---|---|---|---|
| GPT-4 Turbo | 48.80 | 64.70 | 30.90 |
| Visual Sketchpad (GPT-4 Turbo) | 52.30 | 68.50 | 42.40 |
| LLaVA-13B | 29.10 | 58.00 | 32.40 |
| MMFactory (LLaVA-13B) | 34.30 | 64.00 | 34.50 |
| Mirage (Qwen2.5VL-7B ※) | N/A | 88.00 | N/A |
| Mirage (Qwen2.5VL-3B ※) | N/A | 85.00 | N/A |
| Zhang et al. (Qwen2.5VL-7B ※) | 69.77 | 74.67 | N/A |
| ViGoRL | N/A | 56.00 | N/A |

※ HTML 原文写作 `77B` / `33B`，按同一上标 bug 推为 7B / 3B，未独立核实。
本复现不复现 Table 2 的第三方方法，仅作参照。
