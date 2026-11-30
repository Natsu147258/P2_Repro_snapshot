"""Fig.7 汇总：把 P² 侧（离线计数）与 VS 侧（真跑轨迹）合成一张图 + 一份表。

输出
----
    results/figs/fig7_tokens.png
    docs/fig7_result.md
"""
from __future__ import annotations

import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
VS_JSONL = ROOT / "results" / "fig7_vs" / "tokens_blink_depth.jsonl"
P2_JSON = ROOT / "results" / "fig7_vs" / "tokens_p2_depth_val_hardblink3.json"
FIG = ROOT / "results" / "figs"
DOC = ROOT / "docs" / "fig7_result.md"


def main() -> int:
    vs = [json.loads(l) for l in VS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    vs = [r for r in vs if r.get("ok")]
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))

    vs_tot = [r["total"] for r in vs]
    vs_med, vs_mean = st.median(vs_tot), st.mean(vs_tot)
    turns = [r["n_turns"] for r in vs]
    acc = 100.0 * sum(1 for r in vs if r.get("correct")) / len(vs)

    rows = [
        ("Standard（单轮，不看 P²）", p2["standard"]["median"], "#9aa5b1"),
        ("Raw Tool（单轮，给原图+工具图）", p2["tool"]["median"], "#6b7a8f"),
        ("P²（单轮，读程序）", p2["pp"]["median"], "#2f6feb"),
        ("Visual Sketchpad（多轮画图）", int(vs_med), "#d9480f"),
    ]

    # ------------------------------------------------ 图
    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [r[2] for r in rows]
    bars = ax.bar(range(len(rows)), vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(["Standard", "Raw Tool", "P²", "Visual\nSketchpad"], fontsize=10)
    ax.set_ylabel("每样本 token（中位）", fontsize=10)
    ax.set_title("Fig.7 复刻：同一任务下的 token 成本（BLINK Relative Depth）", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    ratio = vs_med / p2["pp"]["median"]
    ax.annotate(f"VS = P² 的 {ratio:.1f} 倍", xy=(3, vs_med), xytext=(1.75, vs_med * 0.92),
                fontsize=10, color="#d9480f",
                arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.2))
    fig.tight_layout()
    out_png = FIG / "fig7_tokens.png"
    fig.savefig(out_png)
    plt.close(fig)

    # ------------------------------------------------ 表
    L = ["# Fig.7 复刻结果：token 成本", "",
         f"> 任务：BLINK Relative Depth（3 点）。VS 侧真跑 **{len(vs)}** 条样本，"
         f"模型 `gpt-5.6-luna`（中转站最便宜的档，**替代**论文的 GPT-5 Mini）。",
         f"> 两侧用同一个计数器（tiktoken o200k + OpenAI 图像 tile 公式）。", "",
         "| 设置 | 每样本 token（中位） | 倍数（相对 P²） |", "|---|---|---|"]
    for name, v, _ in rows:
        L.append("| %s | %s | %.2f× |" % (name, f"{v:,}", v / p2["pp"]["median"]))
    L += ["", "## VS 侧的行为特征", "",
          f"- 轮数分布：{ {k: turns.count(k) for k in sorted(set(turns))} }（上限 MAX_REPLY=10）",
          f"- 均值 {vs_mean:,.0f}，区间 {min(vs_tot):,} – {max(vs_tot):,}",
          f"- 准确率 **{acc:.1f}%**（{sum(1 for r in vs if r.get('correct'))}/{len(vs)}）", "",
          "## 说明", "",
          "1. P² 与 Standard / Raw Tool 都是**单轮**，VS 是**多轮**——每轮把全部历史"
          "（含此前所有图像）重发一次，所以 token 随轮数近似平方增长。这正是 Fig.7 的机制。",
          "2. 这解释了论文里那个反直觉现象：P² 单轮比 Standard 贵 "
          f"({p2['pp']['median']:,} vs {p2['standard']['median']:,})，"
          "但因为避免了多轮重发，总量反而低于 VS。",
          "3. 深度任务是唯一能完整复刻的一格：SOM / GroundingDINO 需要编译 CUDA op，"
          "Windows 装不动，所以其余五个任务的 VS 侧未跑。",
          "4. **模型是替代品**：中转站没有 `gpt-5-mini`，用最便宜的 `gpt-5.6-luna`。"
          "轮数会随模型能力变化——能力越差越容易多轮试错、token 更高，"
          "所以这里的 2.76× 应理解为「同一量级」，不是逐位对齐论文。",
          "5. 每样本 token 的对账：中转自报的 usage 与本地重算差得多（自报均值 13.9k vs "
          "重算 9.4k），因为中转的 `prompt_tokens` 存在双口径污染，Fig.7 一律采用本地重算值。",
          "",
          f"![fig7]({out_png.as_posix()})"]
    DOC.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:20]))
    print("\n->", out_png)
    print("->", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
