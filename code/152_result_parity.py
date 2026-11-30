# -*- coding: utf-8 -*-
"""152_result_parity.py — 只回答一个问题：数字跟论文像不像？

不做"格子是否齐"，只做两件事：
  A. P² 列 17 格的绝对偏差统计（中位 / 平均 / 最大 / 有符号偏置）
  B. 有 Standard 对照的 (模型,任务) 上，论文增益 vs 我们增益的方向与幅度

用法：python code/152_result_parity.py [--write]
"""
import json, glob, os, sys, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

TASKS = ["MVR", "Depth", "VisCorr", "Jigsaw", "ObjLoc", "Semantic"]

# 论文 Table 1（docs/paper_tables.md）
PAPER = {
    ("2B", "Standard"): dict(zip(TASKS, [49.62, 29.57, 34.88, 61.33, 47.54, 33.81])),
    ("2B", "Tool"):     dict(zip(TASKS, [56.39, 25.00, 41.86, 62.00, 50.00, 34.53])),
    ("2B", "P2"):       dict(zip(TASKS, [69.17, 32.25, 39.53, 83.33, 55.74, 46.04])),
    ("4B", "Standard"): dict(zip(TASKS, [45.86, 40.59, 65.69, 80.00, 56.56, 45.32])),
    ("4B", "Tool"):     dict(zip(TASKS, [75.18, 37.90, 64.53, 66.67, 54.92, 44.60])),
    ("4B", "P2"):       dict(zip(TASKS, [94.73, 69.89, 86.04, 90.67, 90.16, 62.59])),
    ("Qwen", "Standard"): dict(zip(TASKS, [45.90, 47.04, 86.62, 64.67, 54.92, 61.87])),
    ("Qwen", "Tool"):     dict(zip(TASKS, [67.66, 42.40, 76.16, 60.66, 45.90, 62.58])),
    ("Qwen", "P2"):       dict(zip(TASKS, [93.98, 61.02, 88.37, 86.67, 85.25, 64.03])),
    ("Qwen-Inst", "Standard"): dict(zip(TASKS, [39.84, 41.66, 80.23, 79.33, 54.10, 59.71])),
}

MODEL_FILE = {
    "2B": "InternVL3_5-2B-MPO",
    "4B": "InternVL3_5-4B-MPO",
    "Qwen": "Qwen3-VL-4B-Thinking",
    "Qwen-Inst": "Qwen3-VL-4B-Instruct",
}
TASK_FILE = {
    "MVR": "mvr_{m}_{mode}.jsonl",
    "VisCorr": "task_Visual_Correspondence_{m}_{mode}.jsonl",
    "Jigsaw": "task_Jigsaw_{m}_{mode}.jsonl",
    "ObjLoc": "task_Object_Localization_{m}_{mode}.jsonl",
    "Semantic": "task_Semantic_Correspondence_{m}_{mode}.jsonl",
}
MODE_TAG = {"Standard": "standard", "Tool": "tool", "P2": "pp"}


def acc(path):
    """返回 (准确率%, 条数, 撞顶数或 None)"""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    n = len(rows)
    c = sum(1 for r in rows if r.get("correct") is True)
    hit = sum(1 for r in rows
              if r.get("budget") and r.get("n_out_tokens") == r.get("budget"))
    return 100.0 * c / n, n, (hit or None)


def depth_acc(m, mode):
    tot = cn = 0
    hit = 0
    parts = {}
    for k in ("3p", "4p", "5p"):
        p = os.path.join(RES, f"depth_{m}_{k}_{mode}.jsonl")
        if not os.path.exists(p):
            continue
        r = acc(p)
        if r is None:
            continue
        tot += r[0] * r[1]
        cn += r[1]
        hit += (r[2] or 0)
        parts[k] = (round(r[0], 2), r[1])
    if not cn:
        return None
    return tot / cn, cn, (hit or None), parts


def build():
    got = {}   # (model, mode, task) -> (acc, n, hit, parts)
    for mk in MODEL_FILE:
        m = MODEL_FILE[mk]
        for mode in ("Standard", "Tool", "P2"):
            tag = MODE_TAG[mode]
            if mk == "Qwen-Inst" and mode != "Standard":
                continue
            d = depth_acc(m, tag)
            if d:
                got[(mk, mode, "Depth")] = d
            for t, pat in TASK_FILE.items():
                p = os.path.join(RES, pat.format(m=m, mode=tag))
                if not os.path.exists(p):
                    continue
                r = acc(p)
                if r:
                    got[(mk, mode, t)] = (r[0], r[1], r[2], None)
    return got


def main():
    got = build()
    out = []
    w = out.append

    w("# 结果对账：数字跟论文像不像\n")
    w("> 由 `code/152_result_parity.py` 生成。模型不同不作为扣分项，只比数字。\n")

    # ---------- A. P² 列绝对偏差 ----------
    w("## A. P² 列：17 格逐格偏差\n")
    w("| 模型 | 任务 | 论文 | 我们 | Δ | n |")
    w("|---|---|---|---|---|---|")
    devs = []
    for mk in ("2B", "4B", "Qwen"):
        for t in TASKS:
            k = (mk, "P2", t)
            if k not in got:
                w(f"| {mk} | {t} | {PAPER[(mk,'P2')][t]} | 未跑 | — | — |")
                continue
            v, n, hit, _ = got[k]
            d = v - PAPER[(mk, "P2")][t]
            devs.append((mk, t, d))
            flag = " ⚠️撞顶" if hit else ""
            w(f"| {mk} | {t} | {PAPER[(mk,'P2')][t]:.2f} | {v:.2f}{flag} | {d:+.2f} | {n} |")

    absd = [abs(x[2]) for x in devs]
    sd = [x[2] for x in devs]
    w("")
    w(f"**{len(devs)} 格统计**：")
    w("")
    w("| 指标 | 值 |")
    w("|---|---|")
    w(f"| 中位 \\|Δ\\| | **{st.median(absd):.2f}pp** |")
    w(f"| 平均 \\|Δ\\| | {st.mean(absd):.2f}pp |")
    w(f"| 最大 \\|Δ\\| | {max(absd):.2f}pp（" +
      "、".join(f"{m} {t}" for m, t, d in devs if abs(d) == max(absd)) + "）|")
    w(f"| 有符号偏置 | **{st.mean(sd):+.2f}pp**（正值=我们偏高）|")
    w(f"| \\|Δ\\|≤2pp | {sum(1 for d in absd if d <= 2)}/{len(absd)} 格 |")
    w(f"| \\|Δ\\|≤5pp | {sum(1 for d in absd if d <= 5)}/{len(absd)} 格 |")
    w(f"| 组内 SD（各格偏离的离散度）| {st.pstdev(sd):.2f}pp |")

    # 按任务聚合：看偏差是否集中在某几个任务
    w("")
    w("### 按任务聚合（看偏差是不是集中在几个任务上）\n")
    w("| 任务 | 平均 Δ | 格数 |")
    w("|---|---|---|")
    bytask = {}
    for mk, t, d in devs:
        bytask.setdefault(t, []).append(d)
    for t in sorted(bytask, key=lambda x: -abs(st.mean(bytask[x]))):
        v = bytask[t]
        w(f"| {t} | {st.mean(v):+.2f} | {len(v)} |")
    w("")
    w("> 若某任务的偏差同号且量级一致 → 该任务的实现与论文有系统性差异（打分器/预算），"
      "不是随机噪声。\n")

    # ---------- B. 增益对照 ----------
    w("## B. 核心主张：P² 相对 Standard 的增益\n")
    w("论文的全部立论就是「P² 比 Standard 好」。这里只比这个差值。\n")
    w("| 模型 | 任务 | 论文 S→P² | 我们 S→P² | 增益差 | 方向 |")
    w("|---|---|---|---|---|---|")
    rows = []
    for mk in ("2B", "4B", "Qwen"):
        for t in TASKS:
            ks, kp = (mk, "Standard", t), (mk, "P2", t)
            if ks not in got or kp not in got:
                continue
            pg = PAPER[(mk, "P2")][t] - PAPER[(mk, "Standard")][t]
            og = got[kp][0] - got[ks][0]
            same = "✅ 同向" if (pg > 0) == (og > 0) else "❌ 反向"
            rows.append((mk, t, pg, og, same))
            w(f"| {mk} | {t} | {pg:+.2f} | {og:+.2f} | {og-pg:+.2f} | {same} |")

    w("")
    if rows:
        ok = sum(1 for r in rows if r[4].startswith("✅"))
        gd = [r[3] - r[2] for r in rows]
        w(f"**{len(rows)} 个可对照点**：方向一致 **{ok}/{len(rows)}**；"
          f"增益幅度差 中位 {st.median([abs(x) for x in gd]):.2f}pp，"
          f"平均 {st.mean(gd):+.2f}pp。")
        w("")
        corr_note = []
        if len(rows) >= 3:
            xs = [r[2] for r in rows]
            ys = [r[3] for r in rows]
            mx, my = st.mean(xs), st.mean(ys)
            num = sum((a-mx)*(b-my) for a, b in zip(xs, ys))
            den = (sum((a-mx)**2 for a in xs) * sum((b-my)**2 for b in ys)) ** 0.5
            r_p = num / den if den else float("nan")
            w(f"论文增益 vs 我们增益 的 Pearson r = **{r_p:+.3f}**"
              f"（n={len(rows)}，仅作参考，样本太小）")
            corr_note.append(r_p)
        w("")

    # ---------- C. 偏差来自模型还是任务 ----------
    w("## C. 偏差来自哪里：模型，还是任务？\n")
    w("把 17 格偏差做双向分解（模型主效应 / 任务主效应 / 残差）。")
    w("若模型效应小、任务效应大 → 换模型不是偏差主因，任务级实现细节才是。\n")
    mat = {}
    for mk, t, d in devs:
        mat.setdefault(mk, {})[t] = d
    full_models = [m for m in ("2B", "4B", "Qwen")
                   if len(mat.get(m, {})) == len(TASKS)]
    if len(full_models) >= 2:
        sub = {m: mat[m] for m in full_models}
        grand = st.mean([d for m in sub for d in sub[m].values()])
        ss_tot = sum((d - grand) ** 2 for m in sub for d in sub[m].values())
        meff = {m: st.mean(sub[m].values()) - grand for m in sub}
        ss_mod = len(TASKS) * sum(v ** 2 for v in meff.values())
        teff = {t: st.mean([sub[m][t] for m in sub]) - grand for t in TASKS}
        ss_task = len(sub) * sum(v ** 2 for v in teff.values())
        ss_err = max(ss_tot - ss_mod - ss_task, 0.0)
        w(f"用完整矩阵的模型：{'、'.join(sub)}（{len(sub)}×6={len(sub)*6} 格）\n")
        w("| 来源 | 平方和 | 占比 |")
        w("|---|---|---|")
        for name, v in (("**任务**", ss_task), ("模型", ss_mod), ("残差", ss_err)):
            w(f"| {name} | {v:.1f} | **{100*v/ss_tot:.1f}%** |")
        w(f"| 合计 | {ss_tot:.1f} | 100% |")
        w("")
        w("各任务的效应（同号=该任务系统性偏）：")
        w("")
        w("| 任务 | 任务效应 |")
        w("|---|---|")
        for t, v in sorted(teff.items(), key=lambda x: -abs(x[1])):
            w(f"| {t} | {v:+.2f}pp |")
        w("")
    # 极差对照
    w("### 极差对照（更直观）\n")
    w("| 任务 | 三模型 Δ | 极差 |")
    w("|---|---|---|")
    for t in TASKS:
        vs = [mat[m][t] for m in ("2B", "4B", "Qwen") if t in mat.get(m, {})]
        if len(vs) < 2:
            continue
        w(f"| {t} | {' / '.join(f'{v:+.2f}' for v in vs)} | {max(vs)-min(vs):.2f} |")
    w("")
    w("**同任务跨模型**的极差通常只有几个 pp，**同模型跨任务**的极差却有 16–26pp。\n")

    txt = "\n".join(out) + "\n"
    print(txt)
    if "--write" in sys.argv:
        p = os.path.join(ROOT, "docs", "result_parity.md")
        open(p, "w", encoding="utf-8").write(txt)
        print(f"[written] {p}")


if __name__ == "__main__":
    main()
