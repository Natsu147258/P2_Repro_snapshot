"""Fig.5 左图：Kendall τ 随网格细化如何变化（支持多实验分支对照）。

读 results/fig5/g{g}_{model}_{tag}.jsonl（要求新格式带 `ranges`，可离线换口径复算）。

  python code/135_fig5_report.py                       # 自动发现所有 tag，逐组出图
  python code/135_fig5_report.py --tags icl5n45,icl0n45 # 只出这两组，并画对照图

统计上除了均值/中位，还做两件事：
  1. 每档均值配 bootstrap 95% CI —— n=45 时才能看出相邻档是否真的不同
  2. 对同一 qid 的 5 档 τ 做 Friedman 检验 + Spearman(τ, grid) —— 配对检验，
     比"比均值"敏感得多，是判断"是否单调下降"的正确工具
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "fig5"
FIG = ROOT / "results" / "figs"
DOC = ROOT / "docs" / "fig5_result.md"

PAT = re.compile(r"g(\d+)_(.+?)_([A-Za-z0-9_.]+)\.jsonl$")


def load_tag(tag: str) -> dict[int, list[dict]]:
    """返回 {grid: [row...]}，只收带 ranges 的新格式。"""
    out: dict[int, list[dict]] = {}
    for p in sorted(glob.glob(str(SRC / f"g*_{tag}.jsonl"))):
        m = PAT.search(p.replace("\\", "/"))
        if not m or m.group(3) != tag:
            continue
        g = int(m.group(1))
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r.get("tau") is not None]
        if rows:
            out.setdefault(g, []).extend(rows)
    return out


def discover_tags() -> list[str]:
    tags = set()
    for p in glob.glob(str(SRC / "g*.jsonl")):
        m = PAT.search(p.replace("\\", "/"))
        if m:
            tags.add(m.group(3))
    # n7 是旧格式（无 ranges），单独处理，不参与新口径统计
    return sorted(tags)


def tau_with_ranges(row: dict, truth: list[float], key: str) -> float | None:
    """用行内保存的 ranges 换一种还原口径重算 τ。"""
    from scipy.stats import kendalltau
    xs, ys = [], []
    for p, a, b in row.get("ranges") or []:
        i = int(p) - 1
        if i >= len(truth) or np.isnan(truth[i]):
            continue
        v = (a + b) / 2 if key == "mid" else (a if key == "low" else b)
        xs.append(v)
        ys.append(truth[i])
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return float(kendalltau(xs, ys).statistic)


def boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, dtype=float)
    if len(a) < 3:
        return (float("nan"), float("nan"))
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_tests(data: dict[int, list[dict]]) -> dict:
    """对同一 qid 跨 5 档做配对检验。"""
    from scipy.stats import friedmanchisquare, spearmanr
    grids = sorted(data)
    by_qid: dict[int, dict[int, float]] = {}
    for g in grids:
        for r in data[g]:
            by_qid.setdefault(r["qid"], {})[g] = r["tau"]
    # 只保留 5 档齐全的 qid，保证配对完整
    full = {q: v for q, v in by_qid.items() if len(v) == len(grids)}
    res = {"n_paired": len(full), "grids": grids}
    if len(full) < 5:
        return res
    mat = np.array([[full[q][g] for g in grids] for q in full])
    try:
        stat, p = friedmanchisquare(*[mat[:, i] for i in range(len(grids))])
        res["friedman"] = (float(stat), float(p))
    except Exception as e:
        res["friedman"] = (float("nan"), float("nan"))
        res["friedman_err"] = repr(e)
    # 每档配对均值 → 与 grid 的 Spearman（负相关即"越细越低"）
    colmean = mat.mean(axis=0)
    rho, prho = spearmanr(grids, colmean)
    res["spearman_colmean"] = (float(rho), float(prho))
    # 逐样本：每个 qid 自己的 τ 与 grid 的 Spearman，再取均值
    per = [spearmanr(grids, mat[i, :]).statistic for i in range(mat.shape[0])]
    per = [x for x in per if not np.isnan(x)]
    res["per_sample_rho_mean"] = float(np.mean(per)) if per else float("nan")
    res["per_sample_rho_neg_frac"] = float(np.mean([x < 0 for x in per])) if per else float("nan")
    # 3×3 vs 16×16 的配对差（Wilcoxon）
    try:
        from scipy.stats import wilcoxon
        w, pw = wilcoxon(mat[:, 0], mat[:, -1])
        res["wilcoxon_3_vs_last"] = (float(w), float(pw), float(mat[:, 0].mean() - mat[:, -1].mean()))
    except Exception as e:
        res["wilcoxon_3_vs_last"] = (float("nan"), float("nan"), float("nan"))
    return res


def plot_group(data: dict[int, list[dict]], out_png: pathlib.Path, title: str) -> None:
    """左：分布（箱线 + 抖动散点）；右：均值±CI 与崩坏率。

    论文 Fig.5 左图画的是 "distribution of per-sample Kendall τ"，不是均值线。
    "information gets quickly corrupted" 体现在**下尾变厚**（越来越多单样本崩掉），
    而均值会被仍然完好的样本撑住，所以只看均值会误判成"没有趋势"。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    grids = sorted(data)
    means = [float(np.mean([r["tau"] for r in data[g]])) for g in grids]
    cis = [boot_ci([r["tau"] for r in data[g]]) for g in grids]
    bad5 = [100 * float(np.mean([r["tau"] < 0.5 for r in data[g]])) for g in grids]
    bad3 = [100 * float(np.mean([r["tau"] < 0.3 for r in data[g]])) for g in grids]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=160)

    # --- 左：分布 ---
    rng = np.random.default_rng(1)
    for g in grids:
        ys = [r["tau"] for r in data[g]]
        ax.scatter(g + rng.uniform(-0.20, 0.20, len(ys)), ys, s=13,
                   color="#9aa5b1", alpha=0.5, linewidths=0, zorder=2)
    bp = ax.boxplot([[r["tau"] for r in data[g]] for g in grids], positions=grids,
                    widths=0.52, patch_artist=True, showfliers=False, zorder=3)
    for b in bp["boxes"]:
        b.set(facecolor="#dbe7fb", edgecolor="#2f6feb", linewidth=1.1, alpha=0.9)
    for k in ("medians",):
        for ln in bp[k]:
            ln.set(color="#d9480f", linewidth=1.7)
    for k in ("whiskers", "caps"):
        for ln in bp[k]:
            ln.set(color="#2f6feb", linewidth=1.0)
    ax.axhline(0, color="#cccccc", lw=0.8, ls=":")
    ax.set_xticks(grids)
    ax.set_xticklabels(["%d×%d" % (g, g) for g in grids])
    ax.set_xlabel("网格粒度", fontsize=10)
    ax.set_ylabel("Kendall τ（重建 vs 真值）", fontsize=10)
    ax.set_title("分布：下尾随网格变细而变厚", fontsize=10.5)
    ax.set_ylim(-0.4, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, ls=":")
    ax.set_axisbelow(True)

    # --- 右：均值与崩坏率 ---
    lo = [m - c[0] for m, c in zip(means, cis)]
    hi = [c[1] - m for m, c in zip(means, cis)]
    ax2.errorbar(grids, means, yerr=[lo, hi], fmt="-o", color="#2f6feb", lw=1.8, ms=6,
                 capsize=4, elinewidth=1.1, label="τ 均值 ± 95% CI")
    ax2.set_ylim(-0.1, 1.02)
    ax2.set_ylabel("Kendall τ 均值", color="#2f6feb", fontsize=10)
    ax2.tick_params(axis="y", labelcolor="#2f6feb")
    ax2.axhline(0, color="#cccccc", lw=0.8, ls=":")
    ax3 = ax2.twinx()
    ax3.plot(grids, bad5, "--s", color="#d9480f", lw=1.6, ms=5.5, label="τ<0.5 的样本占比")
    ax3.plot(grids, bad3, ":^", color="#c92a2a", lw=1.4, ms=5, label="τ<0.3 的样本占比")
    ax3.set_ylabel("崩坏样本占比 (%)", color="#d9480f", fontsize=10)
    ax3.tick_params(axis="y", labelcolor="#d9480f")
    ax3.set_ylim(0, 100)
    ax2.set_xticks(grids)
    ax2.set_xticklabels(["%d×%d" % (g, g) for g in grids])
    ax2.set_xlabel("网格粒度", fontsize=10)
    ax2.set_title("均值被撑住，崩坏率在涨", fontsize=10.5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="lower left")
    for a in (ax2, ax3):
        a.spines[["top"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.18, ls=":")

    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def plot_compare(groups: dict[str, dict[int, list[dict]]], out_png: pathlib.Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = ["#2f6feb", "#d9480f", "#2b8a3e", "#7048e8"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=160)
    for i, (tag, data) in enumerate(groups.items()):
        grids = sorted(data)
        means = [float(np.mean([r["tau"] for r in data[g]])) for g in grids]
        cis = [boot_ci([r["tau"] for r in data[g]]) for g in grids]
        lo = [m - c[0] for m, c in zip(means, cis)]
        hi = [c[1] - m for m, c in zip(means, cis)]
        c = colors[i % len(colors)]
        ax.errorbar(grids, means, yerr=[lo, hi], fmt="-o", color=c, lw=1.8, ms=6,
                    capsize=4, elinewidth=1.1, label="%s (n=%d)" % (
                        tag, min(len(v) for v in data.values())))
    ax.set_xticks(sorted({g for d in groups.values() for g in d}))
    ax.set_xticklabels(["%d×%d" % (g, g) for g in sorted({g for d in groups.values() for g in d})])
    ax.set_xlabel("网格粒度", fontsize=10)
    ax.set_ylabel("Kendall τ", fontsize=10)
    ax.set_title("Fig.5：ICL 数量对重建质量的影响", fontsize=11)
    ax.axhline(0, color="#cccccc", lw=0.8, ls=":")
    ax.set_ylim(-0.4, 1.0)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="", help="逗号分隔；默认自动发现")
    ap.add_argument("--no-doc", action="store_true")
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    tags = [t for t in (args.tags.split(",") if args.tags else discover_tags()) if t and t != "n7"]
    if not tags:
        print("没有找到新格式结果（需带 ranges 字段）")
        return 1

    groups = {}
    for tag in tags:
        d = load_tag(tag)
        if d:
            groups[tag] = d
            print("[%s] grids=%s n=%s" % (tag, sorted(d), {g: len(v) for g, v in sorted(d.items())}))

    L = ["# Fig.5 左图复刻：Kendall τ vs 网格粒度", "",
         "> 论文结论：**网格越细，τ 越低**（3×3 尚可，细网格上迅速崩坏）。",
         "> 论文用的是 GPT-5 Mini；本实验用中转站的 `gpt-5.6-luna`（替代模型）。", ""]

    for tag, data in groups.items():
        grids = sorted(data)
        png = FIG / f"fig5_tau_{tag}.png"
        plot_group(data, png, "Fig.5 左图复刻：%s" % tag)
        L += ["## 组别 `%s`" % tag, "",
              "| 网格 | n | τ 均值 | 95% CI | τ 中位 | p10 | p25 | τ<0.5 | τ<0.3 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for g in grids:
            ys = [r["tau"] for r in data[g]]
            ci = boot_ci(ys)
            p10, p25 = np.percentile(ys, [10, 25])
            L.append("| %d×%d | %d | %.3f | [%.3f, %.3f] | %.3f | %.3f | %.3f | %.0f%% | %.0f%% |" % (
                g, g, len(ys), float(np.mean(ys)), ci[0], ci[1], float(np.median(ys)),
                float(p10), float(p25),
                100 * float(np.mean([y < 0.5 for y in ys])),
                100 * float(np.mean([y < 0.3 for y in ys]))))
        pt = paired_tests(data)
        L += ["", "**配对检验**（只取五档齐全的 qid，n=%d）：" % pt.get("n_paired", 0), ""]
        if len(grids) < 2:
            L.append("- 当前只有一档网格，配对检验待其余档位跑完后再出。")
        else:
            if "friedman" in pt and not np.isnan(pt["friedman"][0]):
                L.append("- Friedman 检验（五档 τ 是否同分布）：χ²=%.2f, p=%.4g → %s" % (
                    pt["friedman"][0], pt["friedman"][1],
                    "各档存在显著差异" if pt["friedman"][1] < 0.05 else "**各档无显著差异**"))
            if "spearman_colmean" in pt and not np.isnan(pt["spearman_colmean"][0]):
                rho, prho = pt["spearman_colmean"]
                L.append("- 各档均值 vs 网格：Spearman ρ=%.3f (p=%.4g) → %s" % (
                    rho, prho, "**随网格细化显著下降**" if (rho < 0 and prho < 0.05)
                    else ("随网格细化下降但不显著" if rho < 0 else "没有下降趋势")))
            if "per_sample_rho_mean" in pt and not np.isnan(pt["per_sample_rho_mean"]):
                L.append("- 逐样本 τ~grid 的 Spearman 均值 %.3f，其中 %.0f%% 的样本为负相关" % (
                    pt["per_sample_rho_mean"], 100 * pt["per_sample_rho_neg_frac"]))
            if "wilcoxon_3_vs_last" in pt and not np.isnan(pt["wilcoxon_3_vs_last"][0]):
                w, pw, diff = pt["wilcoxon_3_vs_last"]
                L.append("- 3×3 vs %d×%d 配对 Wilcoxon：p=%.4g，均值差 %+.3f" % (
                    grids[-1], grids[-1], pw, diff))
        L += ["", "![tau](%s)" % png.as_posix(), ""]

    if len(groups) >= 2:
        cmp_png = FIG / "fig5_tau_compare.png"
        plot_compare(groups, cmp_png)
        L += ["## 组间对照", "", "![cmp](%s)" % cmp_png.as_posix(), ""]

    if not args.no_doc:
        DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n-> %s" % DOC)
    print("\n".join(L[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
