"""159: 路线 1 pilot 双栏图 —— 准确率（带 95% CI）+ 输入 token 成本。"""
from __future__ import annotations

import json
import pathlib
import random
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "docs" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--split", type=int, default=3)
ARGS = _ap.parse_args()
MODEL = "InternVL3_5-2B-MPO"
SPLIT = ARGS.split


def load(tag: str) -> dict[int, dict]:
    p = RES / f"depth_{MODEL}_{SPLIT}p_pp{tag}.jsonl"
    return {json.loads(l)["qid"]: json.loads(l)
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


F, S, A = load(""), load("_r1subset"), load("_r1adaptive")
common = sorted(set(F) & set(S) & set(A))
groups = [("full\n100 格全量", F, "#B04A4A"),
          ("subset\n只留候选格", S, "#2E7D5B"),
          ("adaptive\n+按需补读数", A, "#3C6E9E")]


def acc(d, qs):
    return [d[q].get("correct") is True for q in qs]


def boot_ci(pa, pb, iters=8000, seed=7):
    rng = random.Random(seed)
    n = len(pa)
    out = []
    for _ in range(iters):
        sa = sb = 0
        for _ in range(n):
            i = rng.randrange(n)
            sa += pa[i]
            sb += pb[i]
        out.append(100 * (sb - sa) / n)
    out.sort()
    return out[int(0.025 * iters)], out[int(0.975 * iters)]


def tokens() -> dict[str, float]:
    src = ROOT / "docs" / f"route1_cost_{SPLIT}p.md"
    if not src.exists():
        src = ROOT / "docs" / "route1_mechanism.md"
    txt = src.read_text(encoding="utf-8")
    vals = {}
    for g in ("full", "subset", "adaptive"):
        for line in txt.splitlines():
            if line.startswith(f"| {g} |"):
                vals[g] = float(line.split("|")[2].strip())
                break
    return vals


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
base = acc(F, common)
xs = range(len(groups))
accs, los, his = [], [], []
for _, d, _c in groups:
    a = acc(d, common)
    accs.append(100 * sum(a) / len(a))
    if d is F:
        los.append(0.0); his.append(0.0)
    else:
        lo, hi = boot_ci(base, a)
        los.append(lo); his.append(hi)
bars = ax.bar(xs, accs, color=[c for _, _, c in groups], width=0.58, alpha=0.9)
for x, (a, lo, hi) in enumerate(zip(accs, los, his)):
    ax.text(x, a + 1.5, f"{a:.1f}%", ha="center", fontsize=11, fontweight="bold")
    if x:
        # 画 Δ 的 95% CI（相对 full 的百分点差），标注在柱子上方
        ax.annotate("", xy=(x, a), xytext=(x, accs[0]),
                    arrowprops=dict(arrowstyle="<->", color="#666666", lw=1.1))
        ax.text(x + 0.30, (a + accs[0]) / 2,
                f"Δ{accs[x]-accs[0]:+.1f}pp\n95% CI [{lo:+.1f}, {hi:+.1f}]",
                fontsize=8.2, color="#444444", va="center")
ax.set_xticks(list(xs))
ax.set_xticklabels([g[0] for g in groups], fontsize=9.5)
ax.set_ylabel("3 点深度题准确率 (%)")
ax.set_ylim(0, 85)
ax.set_title(f"准确率（n={len(common)} 配对）", fontsize=11)
ax.grid(axis="y", alpha=0.25)

ax2 = axes[1]
tk = tokens()
tvals = [tk.get(g, 0) for g in ("full", "subset", "adaptive")]
ax2.bar(list(xs), tvals, color=[c for _, _, c in groups], width=0.58, alpha=0.9)
for x, v in enumerate(tvals):
    ax2.text(x, v + 90, f"{v:.0f}", ha="center", fontsize=10.5, fontweight="bold")
    if x:
        ax2.text(x, v + 380, f"{v/tvals[0]:.2f}×", ha="center", fontsize=9,
                 color="#444444")
ax2.set_xticks(list(xs))
ax2.set_xticklabels([g[0] for g in groups], fontsize=9.5)
ax2.set_ylabel("单轮输入 token（中位）")
ax2.set_ylim(0, 5200)
ax2.set_title("输入成本：100 格文本是 token 大户", fontsize=11)
ax2.grid(axis="y", alpha=0.25)

fig.suptitle(f"路线 1 pilot（{SPLIT} 点，InternVL3.5-2B）：把 P² 从 100 格裁到候选格",
             fontsize=12, y=1.0)
fig.tight_layout()
out = FIG / f"route1_pilot_{SPLIT}p.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("[saved]", out)
