"""比较两种 τ 口径，并给出「中点口径自身的上限」分析。

口径 A（现行）：把每格区间折成中点 (min+max)/2，与真值格均值算 Kendall τ。
  问题：真值区间 → 均值、预测区间 → 中点，两者不是同一个统计量；
  完美复述真值区间时 τ 也只有 0.78~0.91（且随网格变细上升），
  自带一个与论文相反的正斜率。

口径 B（区间偏序）：直接比较两个 P² 的区间。
  对每一对格子 (i,j)：若真值区间可分（不相交）而预测区间也可分且同向 → concordant；
  同向相反 → discordant；预测区间重叠 → tied。τ_b = (C-D)/(C+D+T)。
  完美复述 → τ_b = 1.0（前提是真值区间彼此可分），没有口径偏置。
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np


def interval_tau(pred: dict[int, tuple[float, float]],
                 truth: list[tuple[float, float]]) -> float | None:
    ps = sorted(pred)
    C = D = T = 0
    for a in range(len(ps)):
        for b in range(a + 1, len(ps)):
            i, j = ps[a] - 1, ps[b] - 1
            if i >= len(truth) or j >= len(truth):
                continue
            ti, tj = truth[i], truth[j]
            if ti[1] < tj[0]:
                tdir = -1
            elif tj[1] < ti[0]:
                tdir = 1
            else:
                continue  # 真值本身重叠 → 无从判定，跳过
            pi, pj = pred[ps[a]], pred[ps[b]]
            if pi[1] < pj[0]:
                mdir = -1
            elif pj[1] < pi[0]:
                mdir = 1
            else:
                T += 1     # 预测重叠 → tied（这正是"信息腐坏"的表现）
                continue
            if tdir == mdir:
                C += 1
            else:
                D += 1
    if C + D + T == 0:
        return None
    return (C - D) / (C + D + T)


def mid_tau(ranges: dict[int, tuple[float, float]], truth_mean: list[float]) -> float | None:
    from scipy.stats import kendalltau
    xs, ys = [], []
    for p, (a, b) in sorted(ranges.items()):
        t = truth_mean[p - 1]
        if np.isnan(t):
            continue
        xs.append((a + b) / 2)
        ys.append(t)
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return float(kendalltau(xs, ys).statistic)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="icl5n45")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ROOT = pathlib.Path(__file__).resolve().parents[1]
    FIG5 = ROOT / "data" / "derived" / "fig5"
    SRC = ROOT / "results" / "fig5"

    print("%-5s %-5s %-9s %-9s %-9s %-9s %-9s" % (
        "grid", "n", "τ_mid", "τ_interval", "整图可分率", "预测重叠率", "达成率"))
    rows_all = {}
    for g in (3, 5, 8, 12, 16):
        p = SRC / f"g{g}_gpt-5.6-luna_{args.tag}.jsonl"
        if not p.exists():
            continue
        items = {json.loads(l)["qid"]: json.loads(l)
                 for l in (FIG5 / f"g{g}" / "items.jsonl").read_text(encoding="utf-8").splitlines()
                 if l.strip()}
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("tau") is not None and r.get("ranges")]
        if args.limit:
            rows = rows[:args.limit]
        mids, itaus, seps, overls = [], [], [], []
        for r in rows:
            rec = items.get(r["qid"])
            if not rec:
                continue
            pred = {int(a): (float(b), float(c)) for a, b, c in r["ranges"]}
            truth_r = [(it["r"][0], it["r"][1]) for it in rec["truth_items"]]
            it = interval_tau(pred, truth_r)
            if it is not None:
                itaus.append(it)
            md = mid_tau(pred, rec["truth_mean"])
            if md is not None:
                mids.append(md)
            # 真值区间可分率：真值里能判出先后关系的对子占比
            n = len(truth_r)
            sep = tot = 0
            for a in range(n):
                for b in range(a + 1, n):
                    tot += 1
                    ti, tj = truth_r[a], truth_r[b]
                    if ti[1] < tj[0] or tj[1] < ti[0]:
                        sep += 1
            seps.append(sep / tot if tot else np.nan)
            # 预测重叠率：预测区间彼此重叠的对子占比
            ps = sorted(pred)
            ov = to = 0
            for a in range(len(ps)):
                for b in range(a + 1, len(ps)):
                    to += 1
                    pi, pj = pred[ps[a]], pred[ps[b]]
                    if not (pi[1] < pj[0] or pj[1] < pi[0]):
                        ov += 1
            overls.append(ov / to if to else np.nan)
        rows_all[g] = {"mid": mids, "itv": itaus}
        print("%-5d %-5d %-9.3f %-9.3f %-9.3f %-9.3f %-9s" % (
            g, len(rows), np.mean(mids) if mids else np.nan,
            np.mean(itaus) if itaus else np.nan,
            np.mean(seps) if seps else np.nan,
            np.mean(overls) if overls else np.nan, "-"))

    print("\n=== 中点口径的上限（完美模型）===")
    print("%-5s %-10s" % ("grid", "τ_mid 上限"))
    for g in rows_all:
        items_path = FIG5 / f"g{g}" / "items.jsonl"
        recs = [json.loads(l) for l in items_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ups = []
        for rec in recs[:45]:
            tr = {i + 1: (it["r"][0], it["r"][1]) for i, it in enumerate(rec["truth_items"])}
            t = mid_tau(tr, rec["truth_mean"])
            if t is not None:
                ups.append(t)
        print("%-5d %-10.3f  (n=%d)" % (g, np.mean(ups), len(ups)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
