# Fig.7（token 成本）复刻：现状与待办

> 2026-11-23。目标：同一任务下，比较 **P² 的 token 成本** vs **Visual Sketchpad 多轮画图** 的成本。
> 结论先行：**P² 一侧已经算完，VS 一侧代码全部就绪，只差一个能跑的模型端点。**

## 一、为什么必须真跑 VS

论文 Fig.7 的另一条柱是 Visual Sketchpad（VS）——一个「想一步 → 写代码画图 → 看回图 → 再想」的
多轮 agent。它每轮都把**全部历史**（含此前所有图像）重发一次，token 呈平方级增长。
这也解释了 P² 论文里那句反直觉的话：P² 的**单轮** prompt 比 Standard **更贵**（多了一整段程序），
但它省掉了 VS 的多轮重发，总量反而低。

所以不能拿 Standard 冒充 VS —— 那会把结论做反（我们实测：单轮 P² 3822 vs Standard 392，
P² 贵 10 倍）。必须把 agent 真跑起来数轨迹。

## 二、P² 一侧：已完成（离线精确计数，零 API 成本）

用 `code/133_fig7_p2_tokens.py`，消息构造**直接复用**当初真发给闭源模型的那份
（`code/95_run_frontier.py::build_messages`），文本用 tiktoken o200k、图像用 OpenAI tile 公式。

| 任务 | 模式 | 每样本 token（中位） | 文本 | 图像 |
|---|---|---|---|---|
| depth (346) | **P²** | **3822** | 3567 | 255 |
| depth | Standard | 392 | 137 | 255 |
| depth | Raw Tool | 708 | 198 | 510 |

## 三、VS 一侧：代码已就绪，管线已跑通

复刻用的是论文点名的**官方代码库** `Yushi-Hu/VisualSketchpad`（已克隆到 `upstream/`）。
在这个 Windows 环境上它有三处硬障碍，都已绕开：

| 障碍 | 官方做法 | 我们的处理 |
|---|---|---|
| 三个视觉专家是 gradio 服务，SOM 要 Semantic-SAM+detectron2、GD 要编译 CUDA op | 起服务 | `agent/p2_local_experts.py`：进程内直调，只替换**传输层**。深度用本地 Depth-Anything-V2-Small + Inferno 色图（官方是 V1 ViT-L，只影响深度细节，不影响 token） |
| autogen 0.2.26 的 `LocalJupyterServer` 在 Windows 直接 raise（kernel_gateway #398） | kernel gateway | `agent/p2_local_executor.py`：进程内 exec，产出同样的 `<img src=...>` 观测，autogen 的 `gpt4v_formatter` 照常转图 |
| `tempfile.NamedTemporaryFile(delete=True)` 在 Windows 上句柄不关，PIL 写不进去 | POSIX 可用 | `tools.py` 顶部替换成「先关句柄、退出时删」的同构类，三个工具函数一行没改 |

**冒烟测试已通过**（用 `code/132_fake_llm.py` 假端点，不花钱）：
2 条样本跑完全程，轨迹落盘、深度图回传、token 计数正常。

## 四、计数口径与交叉验证

`code/131_vs_run.py` 里按「第 k 轮 prompt = 前 k-1 轮全部消息」逐轮累加，等价于真实计费量。
拿官方仓库自带的那份真实轨迹（`outputs/blink_spatial/val_Spatial_Relation_1`）验证：

| | 官方 usage_summary | 我们重算 |
|---|---|---|
| completion tokens | 166 | **166** ✅ |
| prompt tokens | 12305 | 11198（-9%） |

输出侧完全对齐，输入侧系统性低 9%——差在 OpenAI 每消息的固定开销与它内部的图像计价细则。
因为 Fig.7 两侧用**同一个计数器**，这个偏移基本对消；报告里会注明。

## 五、待办：只差一个能调通的模型端点

```bash
cd G:/P2_Repro
export P2_LOCAL_EXPERTS=1
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://<中转站>/v1
export P2_VS_MODEL=gpt-5-mini          # 论文用的是 GPT-5 Mini
./vs_env/Scripts/python.exe code/131_vs_run.py --task blink_depth --limit 20
```

需要注意：
1. **必须支持图像输入**（`image_url`）。不需要 function calling——VS 走的是「代码块 + 执行」的
   ReAct，不是 tool-calling，这点已从 `parse.py` / `output.json` 确认。
2. 中转站 11-21 的记录里有 `Insufficient user quota, remaining quota: ¥-0.002738`，
   跑之前请确认额度已恢复。
3. 规模：124 条深度样本，每条约 2–4 轮到上限 10 轮，预计 **30–60 分钟**。

## 六、目前能下的判断

即使按最保守的 2 轮（我们冒烟测得 ~10.4k token / 样本），VS 仍是 P² 的 **2.7 倍**；
真实多轮只会更高。**方向与论文一致**，只差把数补齐。
