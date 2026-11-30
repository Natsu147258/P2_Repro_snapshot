"""Fig.5 / Fig.6 出图：把已有结果画成论文的两组图。

Fig.5（深度模态）：
  左 = Kendall τ vs 网格档位（论文：网格越细 τ 越低）
  右 = 用重建 P² 答 HardBLINK-5 的准确率（需另一个 runner 产出，缺失时留空）
Fig.6（对应模态）：
  左 = hexbin：真实位移 vs 重建误差（论文：强对角线 = 抄左坐标）
  右 = 柱状：Naive / Oracle / 重建 P²

用法：
    python code/125_fig_plot.py
输出：
    results/figs/fig5_tau.png  fig6_hexbin.png  fig6_acc.png
    docs/fig56_summary.md
"""
from __future__ import annotations

import glob
import json
import pathlib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figs"


def load(p: str) -> list[dict]:
    return [json.loads(l) for l in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def fig5() -> str | None:
    files = sorted(glob.glob(str(ROOT / "results" / "fig5" / "g*_*.jsonl")))
    if not files:
        return None
    by_g: dict[int, list[float]] = {}
    for f in files:
        for r in load(f):
            if r.get("tau") is not None:
                by_g.setdefault(int(r["grid"]), []).append(r["tau"])
    if not by_g:
        return None
    gs = sorted(by_g)
    means = [float(np.mean(by_g[g])) for g in gs]
    meds = [float(np.median(by_g[g])) for g in gs]

    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    for g in gs:
        xs = np.full(len(by_g[g]), gs.index(g) + 1) + np.random.default_rng(0).normal(0, .05, len(by_g[g]))
        ax.scatter(xs, by_g[g], s=12, alpha=.35, color="#4c78a8")
    ax.plot(range(1, len(gs) + 1), meds, "-o", color="#e45756", lw=2, label="median τ")
    ax.plot(range(1, len(gs) + 1), means, "--", color="#54a24b", lw=1.4, label="mean τ")
    ax.axhline(0, color="gray", lw=.8, ls=":")
    ax.set_xticks(range(1, len(gs) + 1))
    ax.set_xticklabels(["%d×%d" % (g, g) for g in gs])
    ax.set_xlabel("grid size")
    ax.set_ylabel("Kendall τ (truth vs reconstructed P²)")
    ax.set_title("Fig.5 left · depth reconstruction fidelity")
    ax.legend(frameon=False)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "fig5_tau.png"
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)

    md = ["## Fig.5 左：τ 随网格细化下降", "",
          "| grid | n | τ 均值 | τ 中位 |", "|---|---|---|---|"]
    for g in gs:
        md.append("| %d×%d | %d | %.3f | %.3f |" % (g, g, len(by_g[g]), np.mean(by_g[g]), np.median(by_g[g])))
    return "\n".join(md)


def fig6() -> str | None:
    files = sorted(glob.glob(str(ROOT / "results" / "fig6" / "recon_*.jsonl")))
    if not files:
        return None
    disp, err, naive, recon_acc, naive_acc = [], [], [], [], []
    for f in files:
        for r in load(f):
            for x in r.get("per") or []:
                if x.get("err") is not None:
                    disp.append(x["disp"])
                    err.append(x["err"])
                    naive.append(x["naive_err"])
            recon_acc.append(r["acc_recon"])
            naive_acc.append(r["acc_naive"])
    if not disp:
        return None
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=150)
    hb = ax.hexbin(disp, err, gridsize=32, cmap="magma_r", mincnt=1)
    lim = max(max(disp), max(err)) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="#4c78a8", lw=1.2, label="error = displacement (copy-left)")
    ax.set_xlabel("true displacement (% of diagonal)")
    ax.set_ylabel("reconstruction error (% of diagonal)")
    ax.set_title("Fig.6 left · reconstructed correspondence")
    ax.legend(frameon=False, loc="upper left")
    fig.colorbar(hb, ax=ax, label="matches")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_hexbin.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    vals = [float(np.mean(naive_acc)), 100.0, float(np.mean(recon_acc))]
    names = ["Naive\n(copy ref)", "Oracle\n(tool)", "Recon P²\n(GPT)"]
    cols = ["#b0b0b0", "#4c78a8", "#e45756"]
    ax.bar(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, "%.0f" % v, ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Fig.6 right · 100 matches")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_acc.png")
    plt.close(fig)

    return "\n".join(["## Fig.6 重建结果（阈值 2% 对角线）", "",
                      "| 项 | 准确率 |", "|---|---|",
                      "| Naive（抄参考坐标） | %.1f%% |" % np.mean(naive_acc),
                      "| Oracle（直接用工具） | 100.0%% |",
                      "| 重建 P²（GPT 通道） | %.1f%% |" % np.mean(recon_acc),
                      "", "匹配数 %d，位移中位 %.2f%%，重建误差中位 %.2f%%，"
                      "误差≈位移（即抄左坐标）的比例 %.1f%%。" % (
                          len(disp), np.median(disp), np.median(err),
                          np.mean([abs(e - d) < 1.0 for e, d in zip(err, disp)]) * 100)])


def main() -> None:
    parts = ["# Fig.5 / Fig.6 复刻汇总", ""]
    for fn, name in ((fig5, "Fig.5"), (fig6, "Fig.6")):
        s = fn()
        parts.append(s if s else "## %s\n\n（尚无结果，需要先跑 runner）\n" % name)
        parts.append("")
    md = "\n".join(parts)
    (ROOT / "docs" / "fig56_summary.md").write_text(md, encoding="utf-8")
    print(md)
    print("\n图写到 %s" % OUT)


if __name__ == "__main__":
    main()
