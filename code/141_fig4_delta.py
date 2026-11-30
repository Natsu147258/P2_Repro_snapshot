# -*- coding: utf-8 -*-
"""Fig.4 替代版：P² 相对同模型 Standard 的逐任务增益（Δ, pp）

论文 Fig.4 的零点是「该任务先前 SOTA」，需要跑 Table 2 的第三方方法（Thyme / LATTE /
LLaVA-13B / Mirage 等）才能复现，我们不跑。这里把零点换成**同模型的 Standard 设置**，
保留 Fig.4 的核心信息（P² 到底把哪些任务抬起来了、哪些没抬起来），并在图上明确标注口径差异。

只有 InternVL3.5-2B 有完整六任务的 Standard/P² 配对（Qwen 只有 MVR+Depth，4B 的 Standard
按范围③主动留空），所以主图画 2B 六任务，Qwen 两任务作补充。

输出：results/figs/fig4_delta.png
"""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ls", ROOT / "code" / "140_local_summary.py")
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)

ORDER = ("mvr", "depth", "VisCorr", "Jigsaw", "ObjLoc", "Semantic")
LABEL = {"mvr": "MVR", "depth": "Depth", "VisCorr": "VisCorr",
         "Jigsaw": "Jigsaw", "ObjLoc": "ObjLoc", "Semantic": "Semantic"}


def pairs(model):
    std, pp = ls.task_acc(model, "standard"), ls.task_acc(model, "pp")
    return [(k, std[k], pp[k]) for k in ORDER if k in std and k in pp]


def main():
    main_pairs = pairs("InternVL3_5-2B-MPO")
    qwen_pairs = pairs("Qwen3-VL-4B-Thinking")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=160,
                             gridspec_kw={"width_ratios": [3, 1.15]})

    # ---- 左：分组柱 Standard vs P²
    ax = axes[0]
    xs = range(len(main_pairs))
    std_v = [p[1] for p in main_pairs]
    pp_v = [p[2] for p in main_pairs]
    w = 0.38
    b1 = ax.bar([x - w / 2 for x in xs], std_v, w, label="Standard", color="#9aa5b1")
    b2 = ax.bar([x + w / 2 for x in xs], pp_v, w, label="P²", color="#2f6feb")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                    f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABEL[p[0]] for p in main_pairs], fontsize=9.5)
    ax.set_ylabel("准确率 (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title("InternVL3.5-2B：Standard vs P²（逐任务）", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)

    # ---- 右：Δ 柱（模仿论文 Fig.4 的形态）
    ax = axes[1]
    comb = [("2B·" + LABEL[p[0]], p[2] - p[1]) for p in main_pairs]
    comb += [("Qwen·" + LABEL[p[0]], p[2] - p[1]) for p in qwen_pairs]
    comb.sort(key=lambda t: t[1])
    labels = [c[0] for c in comb]
    deltas = [c[1] for c in comb]
    colors = ["#d9480f" if d < 0 else "#2f6feb" for d in deltas]
    ypos = range(len(comb))
    ax.barh(list(ypos), deltas, color=colors, height=0.62)
    for y, d in zip(ypos, deltas):
        ax.text(d + (1.2 if d >= 0 else -1.2), y, f"{d:+.1f}",
                va="center", ha="left" if d >= 0 else "right", fontsize=8.5,
                fontweight="bold")
    ax.axvline(0, color="#444", lw=1)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(-8, 52)
    ax.set_xlabel("Δ 准确率 (pp)", fontsize=10)
    ax.set_title("P² − Standard", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)

    fig.suptitle("Fig.4 替代版：P² 的逐任务增益（零点 = 同模型 Standard，非论文的 prior SOTA）",
                 fontsize=11.5, y=1.005)
    fig.tight_layout()
    out = ROOT / "results" / "figs" / "fig4_delta.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    print("saved:", out)
    print("\n| 模型 | 任务 | Standard | P² | Δ |")
    print("|---|---|---|---|---|")
    for m, ps in (("InternVL3_5-2B-MPO", main_pairs), ("Qwen3-VL-4B-Thinking", qwen_pairs)):
        for k, s, p in ps:
            print("| %s | %s | %.2f | %.2f | %+.2f |" % (m, LABEL[k], s, p, p - s))


if __name__ == "__main__":
    main()
