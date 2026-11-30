# -*- coding: utf-8 -*-
"""Table 3 全量对照图：VS 基线与 VS+P²，在 HardBLINK 3/4/5 点上的论文 vs 复现。

为什么这张图能把问题说清楚
--------------------------
左栏（VS 基线）论文与复现分离成两条线：论文随点数从 71.77 掉到 56.45，我们稳在 90 上下。
右栏（VS+P²）两条线几乎重合：81.45 / 83.06 / 79.84 vs 86.96 / 83.19 / 79.45。

也就是说，**P² 那一侧我们复现得很好，差的全在基线侧**。增益（= 右 − 左）因此天然不同。

数据来源
--------
    results/fig7_vs_h3, fig7_vs_h3p2     3 点（115 条）
    results/table3_h4,  table3_h4p2      4 点（119 条）
    results/table3_h5,  table3_h5p2      5 点（112 条）

用法
----
    ./venv/Scripts/python.exe code/150_table3_plot.py
输出
----
    results/figs/table3_full.png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figs"

PAPER = {3: (71.77, 81.45), 4: (62.90, 83.06), 5: (56.45, 79.84)}
FILES = {
    (3, 0): RES / "fig7_vs_h3" / "tokens_blink_hard3.jsonl",
    (3, 1): RES / "fig7_vs_h3p2" / "tokens_blink_hard3_p2.jsonl",
    (4, 0): RES / "table3_h4" / "tokens_blink_hard4.jsonl",
    (4, 1): RES / "table3_h4p2" / "tokens_blink_hard4_p2.jsonl",
    (5, 0): RES / "table3_h5" / "tokens_blink_hard5.jsonl",
    (5, 1): RES / "table3_h5p2" / "tokens_blink_hard5_p2.jsonl",
}


def acc(path):
    if not path.exists():
        return None, 0
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    good = [r for r in rows if r.get("ok")]
    if not good:
        return None, 0
    return 100.0 * sum(1 for r in good if r["correct"]) / len(good), len(good)


def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    pts = [3, 4, 5]
    ours = {(k, s): acc(FILES[(k, s)]) for k in pts for s in (0, 1)}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    titles = ["VS 基线（读彩色深度图）", "VS + P²（depth 工具返回 P² 文本）"]
    idx = [0, 1]

    for ax, title, s in zip(axes, titles, idx):
        paper = [PAPER[k][s] for k in pts]
        rep = [ours[(k, s)][0] for k in pts]
        ax.plot(pts, paper, "o-", color="#378ADD", lw=2, ms=7, label="论文")
        xs = [k for k in pts if ours[(k, s)][0] is not None]
        ys = [ours[(k, s)][0] for k in pts if ours[(k, s)][0] is not None]
        ax.plot(xs, ys, "s--", color="#D85A30", lw=2, ms=7, label="本复现")

        for x, y in zip(pts, paper):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, -16), ha="center", fontsize=9, color="#378ADD")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=9, color="#D85A30")

        for k in pts:
            p, o = PAPER[k][s], ours[(k, s)][0]
            if o is not None:
                n = ours[(k, s)][1]
                ax.annotate(f"Δ{o - p:+.1f}", (k, (p + o) / 2), textcoords="offset points",
                            xytext=(28, 0), ha="left", fontsize=8.5, color="#666")

        ax.set_title(title, fontsize=12)
        ax.set_xticks(pts)
        ax.set_xticklabels([f"HardBLINK {k} 点" for k in pts])
        ax.set_xlim(2.72, 5.62)
        ax.set_ylim(48, 100)
        ax.grid(alpha=0.25, ls="--", lw=0.7)
        ax.legend(fontsize=10, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("准确率 %")
    fig.suptitle("Table 3：P² 侧两侧吻合，VS 侧基线相差 18–35pp", fontsize=13)
    fig.tight_layout()
    out = FIG / "table3_full.png"
    fig.savefig(out, dpi=170)
    print("saved:", out)
    for k in pts:
        a, b = ours[(k, 0)], ours[(k, 1)]
        print(f"  {k} 点: VS {a[0]:.2f}% (n={a[1]})  VS+P2 {b[0]:.2f}% (n={b[1]})"
              if a[0] is not None and b[0] is not None else f"  {k} 点: 数据不全")


if __name__ == "__main__":
    main()
