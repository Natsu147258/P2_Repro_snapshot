"""Fig.7 复刻：平均每样本 token 成本。

论文 Fig.7 对比两条线：Visual Sketchpad（LLM=GPT-5 Mini）vs GPT-5 Mini + P²，
跨六子任务，结论是 P² 显著更省 token。

我们复刻时遇到两个硬缺口，本脚本把两者都量化出来，而不是含糊过去：

  缺口一（无法补）：Visual Sketchpad 那条线我们没跑。VS 是官方 agent 流水线
    （多轮工具调用 + 每轮重发图像），没有它的调用日志就算不出它的 token。

  缺口二（计量污染）：中转站 `api.qiuqiutoken.net` 返回的 usage 有两套口径交替出现。
    同一任务、同一种输入（standard 模式只有 1~2 张图 + 短 system），
    prompt_tokens 在 ~340 与 ~4700 之间跳变，且时间上交错（不是某时刻切换）。
    因此**绝对 token 数不可信**，只能取其下界做参考。

能给的可信口径是开源模型逐条记录的 n_out_tokens（本地 tokenizer 计数，不经过中转）。
P² 的机制在输出侧最明显：把"逐像素推理"换成"读网格"，输出长度被压到个位数 token。

用法：
    python code/120_fig7_tokens.py
输出：
    docs/fig7_tokens.md
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
FRONTIER = ROOT / "results" / "frontier"
RESULTS = ROOT / "results"

NAME = {
    "mvr": "Multi-view Reasoning",
    "depth": "Relative Depth",
    "viscorr": "Visual Correspondence",
    "jigsaw": "Jigsaw",
    "objloc": "Object Localization",
    "semantic": "Semantic Correspondence",
}
ORDER = ["mvr", "depth", "viscorr", "jigsaw", "objloc", "semantic"]

TASK_GLOB = {
    "mvr": "Multi_View_Reasoning",
    "viscorr": "Visual_Correspondence",
    "jigsaw": "Jigsaw",
    "objloc": "Object_Localization",
    "semantic": "Semantic_Correspondence",
}


def load(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- frontier 侧
def frontier_rows() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for p in sorted((FRONTIER / "openai_gpt-6.2-sol").glob("*.jsonl")):
        if any(x in p.name for x in ("errors", "aborted", "badprompt")):
            continue
        rows = load(p)
        if rows:
            out[(rows[0]["task"], rows[0]["mode"])] = rows
    return out


def usage_diag(rows: list[dict]) -> dict:
    """检测 usage 是否为双峰（两套计量口径交替）。"""
    pt = sorted(r.get("prompt_tokens") or 0 for r in rows)
    lo = pt[0] if pt else 0
    # 找最大跳变点作为切分
    best_gap, cut = 0, None
    for a, b in zip(pt, pt[1:]):
        if b - a > best_gap and b - a > 500:
            best_gap, cut = b - a, a
    if cut is None:
        return {"bimodal": False, "lo": lo, "hi": pt[-1], "clean": len(pt), "dirty": 0}
    clean = sum(1 for x in pt if x <= cut)
    return {"bimodal": True, "lo": lo, "hi": pt[-1], "clean": clean, "dirty": len(pt) - clean,
            "clean_mean": st.mean([x for x in pt if x <= cut])}


def render_frontier(rows: dict) -> str:
    L = ["# Fig.7 · 平均每样本 token（复刻状态）", "",
         "## 一、结论先说", "",
         "| 项 | 状态 |", "|---|---|",
         "| P² 侧 token（GPT-5 Mini 通道） | **不可用**，中转 usage 双口径交替 |",
         "| Visual Sketchpad 侧 token | **未跑**，缺 VS 流水线调用日志 |",
         "| 论文 Fig.7 的两条柱 | **两条都缺**，本图无法复刻 |",
         "| 可替代证据 | 开源模型逐条 `n_out_tokens`（可信），见第三节 |", ""]
    L += ["## 二、为什么中转的 token 不能用", "",
          "同一任务、同一种输入结构，`prompt_tokens` 出现两簇取值，且时间上交错（非某时刻切换）：", "",
          "| 任务 | 模式 | n | 低簇 | 高簇 | 干净条目 | 污染条目 |", "|---|---|---|---|---|---|---|"]
    for t in ORDER:
        for mode in ("standard", "pp", "tool"):
            rs = rows.get((t, mode))
            if not rs:
                continue
            d = usage_diag(rs)
            if not d["bimodal"]:
                L.append("| %s | %s | %d | %d | — | %d | 0 |" % (NAME[t], mode, len(rs), d["lo"], d["clean"]))
            else:
                L.append("| %s | %s | %d | %d | %d | %d | **%d** |" % (
                    NAME[t], mode, len(rs), d["lo"], d["hi"], d["clean"], d["dirty"]))
    L += ["",
          "拿 Relative Depth standard 举例：输入是 1 张 448px 图 + 一句 system + 一道四选一，",
          "真实 prompt 应在 300 token 上下；同批里有 4669 的条目，差值 4376 既不是图像也不是文本，",
          "只能是渠道把 reasoning/缓存计进了 prompt。**取低簇当下界**也只能得到量级，不能出图。", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- 开源侧
def local_out_tokens() -> dict[tuple[str, str], list[int]]:
    """返回 {(task, mode): [n_out_tokens...]}，三模型合并。"""
    agg: dict[tuple[str, str], list[int]] = {}
    for p in RESULTS.glob("*.jsonl"):
        nm = p.name
        if "__" in nm or "aborted" in nm or "badprompt" in nm:
            continue
        if nm.startswith("depth_"):
            task = "depth"
        else:
            task = next((v for k, v in TASK_GLOB.items() if k in nm), None)
        if task is None:
            continue
        mode = "pp" if nm.endswith("_pp.jsonl") else (
            "tool" if nm.endswith("_tool.jsonl") else (
                "standard" if nm.endswith("_standard.jsonl") else None))
        if mode is None:
            continue
        try:
            rows = load(p)
        except Exception:
            continue
        vals = [r.get("n_out_tokens") for r in rows if r.get("n_out_tokens") is not None]
        if vals:
            agg.setdefault((task, mode), []).extend(vals)
    return agg


def render_local(agg: dict) -> str:
    L = ["## 三、开源侧也没有完整 token 记录", "",
         "本地 runner 只有 `46_run_depth.py` 写了 `n_out_tokens`，",
         "其余四任务的 runner（`72_run_jigsaw.py` / `74_run_tasks_qwen.py` / InternVL 任务脚本）",
         "当时只记 `sec`，没记 token。所以连「用开源模型侧证」这条路也只剩深度一格：", ""]
    if not agg:
        L.append("（无数据）")
        return "\n".join(L)
    L += ["| 任务 | 模式 | n | 输出中位 | 输出均值 |", "|---|---|---|---|---|"]
    for t in ORDER:
        for mode in ("standard", "tool", "pp"):
            v = agg.get((t, mode))
            if not v:
                continue
            L.append("| %s | %s | %d | %.0f | %.0f |" % (NAME[t], mode, len(v), st.median(v), st.mean(v)))
    s, p = agg.get(("depth", "standard")), agg.get(("depth", "pp"))
    if s and p:
        L += ["", "深度这一格反而说明一件容易被误读的事：**单轮对比下 P² 比 Standard 更贵**"
              "（输出 %.0f → %.0f token，因为要逐格抄网格；输入还多了整段程序文本）。" % (
                  st.median(s), st.median(p)),
              "",
              "论文 Fig.7 里 P² 之所以『省』，省的是 Visual Sketchpad 的**多轮重发**"
              "（每轮把图像和历史再传一遍），不是省单轮。",
              "这是结构性的：我们没有 VS 的调用日志，就无法把这条对比补出来，"
              "**任何用 standard 冒充 VS 的做法都会把结论做成相反的**。"]
    return "\n".join(L)


def main() -> None:
    fr = frontier_rows()
    md = render_frontier(fr) + "\n\n" + render_local(local_out_tokens())
    md += ("\n\n---\n\n*生成：`code/120_fig7_tokens.py`；"
           "数据：`results/frontier/openai_gpt-6.2-sol/` + `results/*.jsonl`*\n")
    out = ROOT / "docs" / "fig7_tokens.md"
    out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
