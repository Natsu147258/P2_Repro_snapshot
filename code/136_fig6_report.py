"""Fig.6：对应重建的误差 vs 位移，以及 Naive / 重建 / Oracle 三条线。

论文 Fig.6 想说明：模型补写的目标点坐标，误差随两图间位移增大而上升；
Euclidean 基线（Naive，直接假设目标点不动）在高位移处彻底失效；Oracle 是真值上限。

读 results/fig6/recon_<model>.jsonl（每个点一条记录，含 disp / err / naive_err）。
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "fig6"
FIG = ROOT / "results" / "figs"
DOC = ROOT / "docs" / "fig6_result.md"
BIN = 2.5          # 位移分箱宽度（对角线 %）


def main() -> int:
    rows = []
    for p in sorted(glob.glob(str(SRC / "recon_*.jsonl"))):
        if ".bak" in p:
            continue
        for line in open(p, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        print("没有 Fig.6 结果")
        return 1

    pts = []
    for r in rows:
        for x in r["per"]:
            if x.get("err") is not None:
                pts.append(x)

    acc_rec = st.mean([r["acc_recon"] for r in rows])
    acc_nai = st.mean([r["acc_naive"] for r in rows])

    # 分箱
    bins = {}
    for x in pts:
        k = int(x["disp"] // BIN)
        bins.setdefault(k, []).append(x)
    bx = sorted(bins)
    rec_med = [st.median([x["err"] for x in bins[k]]) for k in bx]
    nai_med = [st.median([x["naive_err"] for x in bins[k]]) for k in bx]
    centers = [(k + 0.5) * BIN for k in bx]

    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=160,
                                 gridspec_kw={"width_ratios": [1.55, 1]})

    a1.scatter([x["disp"] for x in pts], [x["err"] for x in pts],
               s=9, color="#2f6feb", alpha=0.45, label="重建 P²", edgecolors="none")
    a1.scatter([x["disp"] for x in pts], [x["naive_err"] for x in pts],
               s=9, color="#9aa5b1", alpha=0.35, label="Naive（目标点不动）", edgecolors="none")
    a1.plot(centers, rec_med, "-o", color="#2f6feb", lw=1.8, ms=4, label="重建（分箱中位）")
    a1.plot(centers, nai_med, "-s", color="#6b7a8f", lw=1.5, ms=4, label="Naive（分箱中位）")
    a1.set_xlabel("两图间位移（占对角线 %）", fontsize=10)
    a1.set_ylabel("目标点重建误差（占对角线 %）", fontsize=10)
    a1.set_title("Fig.6 左：误差 vs 位移", fontsize=11)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    a1.spines[["top", "right"]].set_visible(False)
    a1.grid(alpha=0.25, ls=":")
    a1.set_axisbelow(True)

    bars = [("重建 P²", acc_rec, "#2f6feb"),
            ("Naive", acc_nai, "#9aa5b1"),
            ("Oracle", 100.0, "#d9480f")]
    b = a2.bar([i for i in range(len(bars))], [x[1] for x in bars],
               color=[x[2] for x in bars], width=0.55)
    for bb, (_, v, _) in zip(b, bars):
        a2.text(bb.get_x() + bb.get_width() / 2, v + 1.5, "%.1f%%" % v,
                ha="center", fontsize=9, fontweight="bold")
    a2.set_xticks(range(len(bars)))
    a2.set_xticklabels([x[0] for x in bars], fontsize=9)
    a2.set_ylim(0, 112)
    a2.set_ylabel("命中率（误差 ≤ 2% 对角线）", fontsize=10)
    a2.set_title("Fig.6 右：三条基线", fontsize=11)
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(axis="y", alpha=0.25, ls=":")
    a2.set_axisbelow(True)

    fig.tight_layout()
    png = FIG / "fig6_recon.png"
    fig.savefig(png)
    plt.close(fig)

    L = ["# Fig.6 复刻：对应关系的重建", "",
         "> 论文：让模型补写 P² 里被涂掉的 100 条关键点匹配的目标坐标 `r`，"
         "误差随两图位移增大而上升；Euclidean 基线（Naive）在高位移处失效。", "",
         "| 设置 | 命中率（误差 ≤ 2% 对角线） |", "|---|---|",
         "| **重建 P²** | **%.1f%%** |" % acc_rec,
         "| Naive（假设目标点不动） | %.1f%% |" % acc_nai,
         "| Oracle（直接用工具真值） | 100.0% |",
         "",
         "样本：%d 个图像对，%d 个匹配点；误差中位 %.1f%%。" % (
             len(rows), len(pts),
             st.median([x["err"] for x in pts])),
         "",
         "![fig6](%s)" % png.as_posix()]
    DOC.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("\n->", png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
