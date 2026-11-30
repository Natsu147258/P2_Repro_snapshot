"""模型能力 × 设置 的二维对照：验证「增益 = P² 上限 − VS 基线」。

为什么要做这个实验
------------------
Table 3 的第一轮复现（2026-11-23）得出 VS 89.57 / VS+P² 86.96，增益 −2.61，
与论文的 +9.68 方向相反。归因是「基线已越过 P² 的信息上限（82.3）」，但当时
只有间接证据（达成率表、上限实测）。

2026-11-24 在中转站发现 `gpt-5.6-sol` 的读图能力显著弱于 `gpt-6.1-terra`
（3 点题基线 64% vs 90%）。用弱模型把基线压到论文量级（71.77 附近），就能
直接检验归因：若增益随基线下移而增大，则论文的 +9.68 可复现。

用法
----
    MSYS_NO_PATHCONV=1 ./venv/Scripts/python.exe code/151_model_gap.py
"""
from __future__ import annotations

import json
import pathlib
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figs"

# 论文 Table 3 的 HardBLINK 3/4/5 三列
PAPER_VS = {3: 71.77, 4: 62.90, 5: 56.45}
PAPER_P2 = {3: 81.45, 4: 83.06, 5: 79.84}
# 实测的两种表示的信息上限（code/147_p2_ceiling.py）
CEIL_PIXEL = {3: 92.2, 4: 96.6, 5: 94.6}
CEIL_P2 = {3: 82.3, 4: 81.9, 5: 71.6}

BATCHES = {
    ("terra", "VS"):     "fig7_vs_h3/tokens_blink_hard3.jsonl",
    ("terra", "VS+P²"):  "fig7_vs_h3p2/tokens_blink_hard3_p2.jsonl",
    ("sol", "VS"):       "table3_sol_h3/tokens_blink_hard3.jsonl",
    ("sol", "VS+P²"):    "table3_sol_h3p2/tokens_blink_hard3_p2.jsonl",
}


def setup_font():
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def load(rel: str):
    p = RES / rel
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    good = [r for r in rows if r.get("ok")]
    if not good:
        return None
    return {
        "n": len(good),
        "acc": 100 * sum(1 for r in good if r.get("correct")) / len(good),
        "tok": st.median([r["total"] for r in good]),
        "turns": st.median([r["n_turns"] for r in good]),
        "rows": good,
    }


def mcnemar(r1, r2):
    """配对样本的 exact 检验（两人同一批题）。"""
    d1 = {r["sample"]: r["correct"] for r in r1}
    d2 = {r["sample"]: r["correct"] for r in r2}
    ks = sorted(set(d1) & set(d2))
    b = sum(1 for k in ks if d1[k] and not d2[k])
    c = sum(1 for k in ks if not d1[k] and d2[k])
    n = b + c
    if n == 0:
        return b, c, 1.0
    from math import comb
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b, c, p


def main():
    setup_font()
    got = {}
    for key, rel in BATCHES.items():
        r = load(rel)
        got[key] = r
        tag = "%s / %s" % key
        if r is None:
            print("%-14s 无数据" % tag)
        else:
            print("%-14s n=%3d  acc=%6.2f%%  token中位=%6d  轮数中位=%.1f"
                  % (tag, r["n"], r["acc"], r["tok"], r["turns"]))

    print("\n=== 增益对照 ===")
    print("%-18s %8s %8s %8s" % ("", "VS", "VS+P²", "增益"))
    ours = {}
    for m in ("terra", "sol"):
        a, b = got.get((m, "VS")), got.get((m, "VS+P²"))
        if not (a and b):
            continue
        print("%-18s %8.2f %8.2f %+8.2f" % (m, a["acc"], b["acc"], b["acc"] - a["acc"]))
        ours[m] = (a["acc"], b["acc"])
        bb, cc, pv = mcnemar(a["rows"], b["rows"])
        print("    配对 n=%d  都对/VS独对/P²独对/都错 -> %d 条 VS独对, %d 条 P²独对, McNemar p=%.3f"
              % (len(set(r["sample"] for r in a["rows"]) & set(r["sample"] for r in b["rows"])), bb, cc, pv))
    print("%-18s %8.2f %8.2f %+8.2f" % ("论文", PAPER_VS[3], PAPER_P2[3], PAPER_P2[3] - PAPER_VS[3]))

    # ---------------- 图：基线 vs 增益 ----------------
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    px = [PAPER_VS[k] for k in (3, 4, 5)]
    py = [PAPER_P2[k] - PAPER_VS[k] for k in (3, 4, 5)]
    ax.plot(px, py, "o--", color="#d9480f", ms=9, lw=1.6, label="论文（HardBLINK 3/4/5）")
    for k in (3, 4, 5):
        ax.annotate("%d 点" % k, (PAPER_VS[k], PAPER_P2[k] - PAPER_VS[k]),
                    textcoords="offset points", xytext=(6, 8), fontsize=9, color="#d9480f")

    colors = {"terra": "#2f6feb", "sol": "#2b8a3e"}
    for m, (v, p2v) in ours.items():
        ax.scatter([v], [p2v - v], s=110, color=colors[m], zorder=5,
                   label="我们 · %s" % m)
        ax.annotate("%s\n(%+.1fpp)" % (m, p2v - v), (v, p2v - v),
                    textcoords="offset points", xytext=(8, -14), fontsize=9, color=colors[m])

    ax.axhline(0, color="#adb5bd", lw=1, ls=":")
    ax.set_xlabel("VS 基线准确率（%）")
    ax.set_ylabel("插入 P² 的增益（pp）")
    ax.set_title("增益随基线下降而上升：P² 端贴着自己的信息上限")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIG / "model_gap.png"
    fig.savefig(out, dpi=170)
    print("\n图 →", out)


if __name__ == "__main__":
    main()
