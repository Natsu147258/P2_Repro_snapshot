"""Fig.5 右图：HardBLINK-5 准确率 vs 网格粒度（真 P² vs GPT 重建 P²）。

论文原文：
  "The reconstructed P2 fails to be useful: GPT-based performance remains roughly
   flat around 50% across all grid sizes, whereas P2 accuracy improves with finer
   grids, creating a large gap at 16x16."
"""
from __future__ import annotations

import glob
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "fig5"
FIG = ROOT / "results" / "figs"
DOC = ROOT / "docs" / "fig5_right.md"

PAT = re.compile(r"right_(recon|truth)_g(\d+)_(.+)\.jsonl$")


def load() -> dict[str, dict[int, dict]]:
    out: dict[str, dict[int, dict]] = {"truth": {}, "recon": {}}
    for p in sorted(glob.glob(str(SRC / "right_*.jsonl"))):
        m = PAT.search(p.replace("\\", "/"))
        if not m:
            continue
        src, g = m.group(1), int(m.group(2))
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        # 同一 (src,g) 若有多份，后跑的覆盖（通常只有一份）
        out[src][g] = rows
    return out


def stats(rows: list[dict]) -> dict:
    judged = [r for r in rows if r.get("correct") is not None]
    n = len(judged)
    ok = sum(1 for r in judged if r["correct"])
    # Wilson 95% 区间
    if n:
        z = 1.96
        p = ok / n
        den = 1 + z * z / n
        cen = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return {"n": n, "acc": 100 * p, "lo": 100 * (cen - half), "hi": 100 * (cen + half),
                "n_all": len(rows)}
    return {"n": 0, "acc": float("nan"), "lo": float("nan"), "hi": float("nan"),
            "n_all": len(rows)}


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    data = load()
    if not any(data.values()):
        print("没有 right_*.jsonl 结果")
        return 1

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    style = {"truth": ("#2b8a3e", "o", "真 P²"),
             "recon": ("#d9480f", "s", "GPT 重建 P²")}
    fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=160)
    L = ["# Fig.5 右图复刻：重建 P² 的实际可用性（HardBLINK-5）", "",
         "> 论文结论：重建 P² 的准确率**平在 50% 附近**，真 P² 随网格细化上升，16×16 处差距最大。", ""]

    for src in ("truth", "recon"):
        if not data[src]:
            continue
        colors, marker, label = style[src]
        grids = sorted(data[src])
        accs, los, his = [], [], []
        for g in grids:
            s = stats(data[src][g])
            accs.append(s["acc"])
            los.append(s["acc"] - s["lo"])
            his.append(s["hi"] - s["acc"])
        ax.errorbar(grids, accs, yerr=[los, his], fmt="-%s" % marker, color=colors,
                    lw=1.9, ms=7, capsize=4, label=label)
        L += ["## %s" % label, "", "| 网格 | n（有判定） | 准确率 | 95% CI |", "|---|---|---|---|"]
        for g, a in zip(grids, accs):
            s = stats(data[src][g])
            L.append("| %d×%d | %d | %.1f%% | [%.1f, %.1f] |" % (
                g, g, s["n"], s["acc"], s["lo"], s["hi"]))
        L.append("")

    if data["truth"] and data["recon"]:
        gt = sorted(set(data["truth"]) & set(data["recon"]))
        if gt:
            L += ["## 同一网格上的差距", "", "| 网格 | 真 P² | 重建 P² | 差 |", "|---|---|---|---|"]
            for g in gt:
                a = stats(data["truth"][g])["acc"]
                b = stats(data["recon"][g])["acc"]
                L.append("| %d×%d | %.1f%% | %.1f%% | %+.1f |" % (g, g, a, b, b - a))
            L.append("")

    ax.set_xticks(sorted({g for v in data.values() for g in v}))
    ax.set_xticklabels(["%d×%d" % (g, g) for g in sorted({g for v in data.values() for g in v})])
    ax.set_xlabel("网格粒度", fontsize=10)
    ax.set_ylabel("HardBLINK-5 准确率 (%)", fontsize=10)
    ax.set_title("Fig.5 右图复刻：重建 P² 能不能真的用", fontsize=11)
    ax.axhline(20, color="#adb5bd", lw=1.0, ls="--", alpha=0.8, label="随机猜测 (5 选 1)")
    ax.axhline(50, color="#f08c00", lw=1.1, ls=":", alpha=0.9, label="论文所述重建线 ~50%")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.set_axisbelow(True)
    fig.tight_layout()
    png = FIG / "fig5_right_acc.png"
    fig.savefig(png)
    plt.close(fig)

    L += ["![right](%s)" % png.as_posix(), ""]
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\n->", png, "\n->", DOC)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
