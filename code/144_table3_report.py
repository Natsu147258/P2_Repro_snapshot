# -*- coding: utf-8 -*-
"""Fig.7（修正版）与 Table 3（HardBLINK-3 列）汇总。

背景
----
原 Fig.7 的 VS 侧跑的是官方 blink_depth（**2 点题**，仅 A/B 两选项），与 P² 侧 115 条
**HardBLINK-3（3 点题）** 不是同一个任务，2 点题瞎猜有 50%，VS 的轮数与 token 被低估。
本脚本读修正后的同任务数据：

    results/fig7_vs_h3/tokens_blink_hard3.jsonl      VS baseline（3 点题，115 条）
    results/fig7_vs_h3p2/tokens_blink_hard3_p2.jsonl VS + P²（同 115 条，depth 工具返回 P²）

P² 侧的 token 仍取离线精确计数 `results/fig7_vs/tokens_p2_depth_val_hardblink3.json`
（与模型无关，115 条，同批同任务）。

输出
----
    docs/table3_result.md
    results/figs/fig7_tokens_v2.png
    results/figs/table3_hard3.png
"""
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
VS_BASE = ROOT / "results" / "fig7_vs_h3" / "tokens_blink_hard3.jsonl"
VS_P2 = ROOT / "results" / "fig7_vs_h3p2" / "tokens_blink_hard3_p2.jsonl"
P2_OFF = ROOT / "results" / "fig7_vs" / "tokens_p2_depth_val_hardblink3.json"
FIG = ROOT / "results" / "figs"
DOC = ROOT / "docs" / "table3_result.md"

PAPER_T3 = {"VS": 71.77, "VS+P2": 81.45}          # 论文 Table 3 的 HardBLINK 3 列


def load(p):
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("ok"):
            out.append(r)
    return out


def summarize(rows, name):
    if not rows:
        return None
    tot = [r["total"] for r in rows]
    return {
        "name": name,
        "n": len(rows),
        "acc": 100.0 * sum(1 for r in rows if r.get("correct")) / len(rows),
        "tok_med": st.median(tot),
        "tok_mean": st.mean(tot),
        "turns": st.median([r["n_turns"] for r in rows]),
        "txt_med": st.median([r["prompt_text"] for r in rows]),
        "img_med": st.median([r["prompt_image"] for r in rows]),
        "out_med": st.median([r["completion"] for r in rows]),
    }


def main():
    base = load(VS_BASE)
    p2vs = load(VS_P2)
    off = json.loads(P2_OFF.read_text(encoding="utf-8"))

    S = [summarize(base, "VS baseline"), summarize(p2vs, "VS + P²")]
    S = [s for s in S if s]
    if not S:
        print("没有数据")
        return 1

    p2_med = off["pp"]["median"]
    std_med, tool_med = off["standard"]["median"], off["tool"]["median"]

    L = ["# Fig.7（修正版）与 Table 3 · HardBLINK-3", "",
         "> VS 侧与 P² 侧现在跑的是**同一批 115 条 HardBLINK-3（3 点比较）**，"
         "修正了原版"
         "\"VS 2 点题 vs P² 3 点题\" 的口径缺陷。",
         "> 模型：`gpt-5.6-luna`（中转站别名，实际路由 `gpt-6.1-terra`），"
         "替代论文的 GPT-5 Mini。", ""]

    # ---------------- Fig.7
    L += ["## 一、Fig.7 · token 成本（同任务口径）", "",
          "| 设置 | n | 每样本 token（中位） | 文本 | 图像 | 输出 | 轮数中位 | 准确率 |",
          "|---|---|---|---|---|---|---|---|"]
    L.append("| Standard（离线计数） | %d | %d | %d | %d | — | 1 | — |"
             % (off["standard"]["n"], std_med, off["standard"]["median_text"],
                off["standard"]["median_image"]))
    L.append("| Raw Tool（离线计数） | %d | %d | %d | %d | — | 1 | — |"
             % (off["tool"]["n"], tool_med, off["tool"]["median_text"],
                off["tool"]["median_image"]))
    L.append("| **P²（离线计数）** | %d | **%d** | %d | %d | — | 1 | — |"
             % (off["pp"]["n"], p2_med, off["pp"]["median_text"],
                off["pp"]["median_image"]))
    for s in S:
        L.append("| **%s** | %d | **%d** | %d | %d | %d | %.0f | %.1f%% |"
                 % (s["name"], s["n"], s["tok_med"], s["txt_med"], s["img_med"],
                    s["out_med"], s["turns"], s["acc"]))
    L.append("")
    vs = next((s for s in S if "baseline" in s["name"]), None)
    p2v = next((s for s in S if "P²" in s["name"]), None)
    if vs:
        L.append("VS baseline / P² = **%.2f×**（%d / %d token）"
                 % (vs["tok_med"] / p2_med, vs["tok_med"], p2_med))
    if p2v:
        L.append("")
        L.append("VS+P² / P² = **%.2f×**（%d / %d token）—— 把 P² 插进 VS 后，"
                 "P² 文本每轮都被重发，反而比单轮 P² 更贵。"
                 % (p2v["tok_med"] / p2_med, p2v["tok_med"], p2_med))
    L.append("")

    # ---------------- Table 3
    L += ["## 二、Table 3 · Plug-and-Play（HardBLINK 3 列）", "",
          "| Methods | HardBLINK 3（论文） | HardBLINK 3（我们） | 准确率（我们） | n |",
          "|---|---|---|---|---|"]
    if vs:
        L.append("| ❄️ VS | %.2f | — | %.2f%% | %d |"
                 % (PAPER_T3["VS"], vs["acc"], vs["n"]))
    if p2v:
        L.append("| ❄️ VS + P² | %.2f | — | %.2f%% | %d |"
                 % (PAPER_T3["VS+P2"], p2v["acc"], p2v["n"]))
    if vs and p2v:
        L += ["", "论文增益：**+%.2fpp**（%.2f → %.2f）。我们：**%+.2fpp**（%.2f → %.2f）。"
              % (PAPER_T3["VS+P2"] - PAPER_T3["VS"], PAPER_T3["VS"], PAPER_T3["VS+P2"],
                 p2v["acc"] - vs["acc"], vs["acc"], p2v["acc"])]
    L += ["", "> HardBLINK 4/5 与 Object Localization 三列未跑："
          "ObjLoc 依赖 GroundingDINO（需编译 CUDA op，本机装不动）；"
          "4/5 点与 3 点同构，本轮时间只够做 3 点这一列。", ""]

    DOC.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

    # ---------------- 图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    FIG.mkdir(parents=True, exist_ok=True)
    rows = [("Standard", std_med, "#9aa5b1"), ("Raw Tool", tool_med, "#6b7a8f"),
            ("P²", p2_med, "#2f6feb")]
    # 注意：VS+P² 的 token（约 44k）刻意不进 Fig.7 这张图。
    # 那不是 Fig.7 的对比（论文 Fig.7 是 P² vs VS 原生），而是 Table 3 的插拔实验；
    # 放进来会把柱子拉到 44k，让 Fig.7 的主结论（2.9×）看不清。
    if vs:
        rows.append(("VS", vs["tok_med"], "#d9480f"))

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    bars = ax.bar(range(len(rows)), vals, color=cols, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{int(v):,}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("每样本 token（中位）", fontsize=10)
    ax.set_title("Fig.7 修正版：同一批 HardBLINK-3（3 点）下的 token 成本", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    if vs:
        ax.annotate(f"VS = P² 的 {vs['tok_med'] / p2_med:.1f} 倍",
                    xy=(len(rows) - 1, vs["tok_med"]),
                    xytext=(0.9, vs["tok_med"] * 0.88), fontsize=10, color="#d9480f",
                    arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.2))
    fig.tight_layout()
    fig.savefig(FIG / "fig7_tokens_v2.png")
    plt.close(fig)

    # Table 3 柱状图
    if vs and p2v:
        fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=160)
        x = [0, 1]
        paper = [PAPER_T3["VS"], PAPER_T3["VS+P2"]]
        ours = [vs["acc"], p2v["acc"]]
        w = 0.34
        b1 = ax.bar([i - w / 2 for i in x], paper, w, label="论文", color="#9aa5b1")
        b2 = ax.bar([i + w / 2 for i in x], ours, w, label="我们", color="#2f6feb")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                        f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["VS", "VS + P²"], fontsize=10)
        ax.set_ylabel("HardBLINK-3 准确率 (%)", fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_title("Table 3 复刻（HardBLINK 3 列）", fontsize=11)
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(FIG / "table3_hard3.png")
        plt.close(fig)
    print("\nsaved figs: fig7_tokens_v2.png" + (", table3_hard3.png" if vs and p2v else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
