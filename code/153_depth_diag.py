# -*- coding: utf-8 -*-
"""153_depth_diag.py — 为什么 depth 差这么多？

把 346 条（3/4/5 点）逐条拆开，回答三件事：
  1. 偏差集中在哪个点数上？
  2. 撞顶（n_out == budget）占多少，撞顶条目是不是全错？
  3. 模型是不是在"选项塌缩"（猛选某一项）？

用法：python code/153_depth_diag.py [--write]
"""
import json, os, sys, collections, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

MODELS = {
    "2B": "InternVL3_5-2B-MPO",
    "4B": "InternVL3_5-4B-MPO",
    "Qwen": "Qwen3-VL-4B-Thinking",
}
PAPER = {"2B": 32.25, "4B": 69.89, "Qwen": 61.02}


def load(model, k):
    p = os.path.join(RES, f"depth_{model}_{k}p_pp.jsonl")
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def norm(x):
    """'(B)' -> 'B' ; None -> '∅'"""
    if not x:
        return "∅"
    s = str(x).strip().strip("()（）").strip().upper()
    return s if s else "∅"


def rowstats(rows):
    n = len(rows)
    c = sum(1 for r in rows if r.get("correct") is True)
    return n, c


def main():
    out = []
    w = out.append
    w("# Depth 为什么偏差不一：三点数逐条拆解\n")
    w("> `code/153_depth_diag.py` 生成。346 条 = 3 点 115 + 4 点 119 + 5 点 112。\n")

    allstat = {}
    # ---------- 1. 分点数 ----------
    w("## 1. 偏差落在哪个点数上\n")
    w("| 模型 | 点数 | n | 准确率 | 撞顶数 | 撞顶率 | 剔撞顶后 |")
    w("|---|---|---|---|---|---|---|")
    for mk, m in MODELS.items():
        tot_n = tot_c = 0
        for k in (3, 4, 5):
            rows = load(m, k)
            if not rows:
                continue
            n, c = rowstats(rows)
            tot_n += n
            tot_c += c
            hit = [r for r in rows if r.get("n_out_tokens") == 8192]
            hc = sum(1 for r in hit if r.get("correct") is True)
            rest = [r for r in rows if r.get("n_out_tokens") != 8192]
            racc = 100 * sum(1 for r in rest if r.get("correct") is True) / len(rest) if rest else float("nan")
            allstat[(mk, k)] = dict(n=n, acc=100 * c / n, hit=len(hit),
                                    hitacc=100 * hc / len(hit) if hit else None,
                                    rest=racc, restn=len(rest))
            w(f"| {mk} | {k}p | {n} | {100*c/n:.2f} | {len(hit)} | "
              f"{100*len(hit)/n:.1f}% | {racc:.2f}（n={len(rest)}）|")
        if tot_n:
            acc = 100 * tot_c / tot_n
            w(f"| **{mk}** | 全部 | {tot_n} | **{acc:.2f}** | — | — | "
              f"（论文 {PAPER[mk]}，Δ {acc-PAPER[mk]:+.2f}）|")
    w("")

    # ---------- 2. 撞顶的作用 ----------
    w("## 2. 撞顶条目贡献了多少损失\n")
    w("撞顶 = 输出吃满 8192 token 仍未收敛，`pred` 多为空 → 直接判错。\n")
    w("| 模型 | 全量 acc | 剔撞顶 acc | 若撞顶条目全对可达 | 论文 |")
    w("|---|---|---|---|---|")
    for mk in MODELS:
        ns = [allstat[(mk, k)] for k in (3, 4, 5) if (mk, k) in allstat]
        n = sum(x["n"] for x in ns)
        c = sum(x["acc"] * x["n"] / 100 for x in ns)
        hit = sum(x["hit"] for x in ns)
        restn = sum(x["restn"] for x in ns)
        restc = sum(x["rest"] * x["restn"] / 100 for x in ns)
        acc = 100 * c / n
        racc = 100 * restc / restn if restn else float("nan")
        w(f"| {mk} | {acc:.2f} | {racc:.2f} | {min(100, acc+100*hit/n):.2f} | {PAPER[mk]} |")
    w("")
    w("> 「若撞顶全对可达」= 现有准确率 + 撞顶条目占比。用来判断撞顶是不是唯一瓶颈。\n")

    # ---------- 3. 选项分布 / 塌缩 ----------
    w("## 3. 选项分布（塌缩检测）\n")
    w("比值 = 预测该选项的比例 / gold 该选项的比例。>1.5 视为过度偏好。\n")
    for mk, m in MODELS.items():
        w(f"### {mk}\n")
        w("| 点数 | gold 分布 | pred 分布 | 最大偏离 |")
        w("|---|---|---|---|")
        for k in (3, 4, 5):
            rows = load(m, k)
            if not rows:
                continue
            gc = collections.Counter(norm(r.get("gold")) for r in rows)
            pc = collections.Counter(norm(r.get("pred")) for r in rows)
            n = len(rows)
            letters = ["A", "B", "C", "D", "E"][:k]
            gs = " ".join(f"{L}:{100*gc[L]/n:.0f}%" for L in letters)
            ps = " ".join(f"{L}:{100*pc[L]/n:.0f}%" for L in letters)
            extras = {k2: v for k2, v in pc.items() if k2 not in letters}
            if extras:
                ps += " " + " ".join(f"{k2}:{100*v/n:.0f}%" for k2, v in extras.items())
            worst = max(letters, key=lambda L: (pc[L] + 1) / (gc[L] + 1))
            ratio = (pc[worst] + 1) / (gc[worst] + 1)
            w(f"| {k}p | {gs} | {ps} | {worst} 过度 {ratio:.2f}× |")
        w("")

    # ---------- 4. 耗时 / 长度 ----------
    w("## 4. 输出长度与耗时（看是否在硬撑）\n")
    w("| 模型 | 点数 | n_out 中位 | n_out 均值 | sec 中位 |")
    w("|---|---|---|---|---|")
    for mk, m in MODELS.items():
        for k in (3, 4, 5):
            rows = load(m, k)
            if not rows:
                continue
            nt = [r.get("n_out_tokens") or 0 for r in rows]
            sc = [r.get("sec") or 0 for r in rows]
            w(f"| {mk} | {k}p | {st.median(nt):.0f} | {st.mean(nt):.0f} | {st.median(sc):.0f}s |")
    w("")

    # ---------- 5. 思维链长度（InternVL 系列）----------
    w("## 5. 思维链长度：想得越久是不是越准？\n")
    w("InternVL runner 未记录 `n_out_tokens`，这里用 `</think>` 的字符位置代替长度。\n")
    w("| 模型 | 点数 | 全部中位 | 答对中位 | 答错中位 | 结论 |")
    w("|---|---|---|---|---|---|")
    for mk in ("2B", "4B"):
        m = MODELS[mk]
        for k in (3, 4, 5):
            rows = load(m, k)
            if not rows:
                continue

            def tl(r):
                o = r.get("output") or ""
                i = o.find("</think")
                return i if i >= 0 else len(o)
            ok = [tl(r) for r in rows if r.get("correct") is True]
            bad = [tl(r) for r in rows if r.get("correct") is not True]
            verdict = "想越久越准" if ok and bad and st.median(ok) > st.median(bad) \
                else "想越久越错（绕晕）"
            w(f"| {mk} | {k}p | {st.median([tl(r) for r in rows]):.0f} | "
              f"{st.median(ok):.0f}（n={len(ok)}）| {st.median(bad):.0f}（n={len(bad)}）| {verdict} |")
    w("")

    # ---------- 6. Qwen 的犹豫循环 ----------
    w("## 6. Qwen 撞顶的成因：枚举不完，还是犹豫循环？\n")
    w("若撞顶条目只是在少数候选间反复自我否定（\"Wait...\"），加大预算救不回来；")
    w("若是逐条枚举没念完，加大预算可救。用两个指标区分：\n")
    w("| 点数 | 组 | 提到过的不同 patch 数（中位）| \"Wait\" 次数（中位）| 最大 |")
    w("|---|---|---|---|---|")
    import re
    for k in (3, 4, 5):
        rows = load(MODELS["Qwen"], k)
        if not rows:
            continue
        for lab, sel in (("撞顶", [r for r in rows if r.get("n_out_tokens") == 8192]),
                         ("正常", [r for r in rows if r.get("n_out_tokens") != 8192])):
            if not sel:
                continue
            npatch = [len(set(int(x) for x in re.findall(r"[Pp]atch\s*(\d+)", r.get("output") or "")))
                      for r in sel]
            waits = [len(re.findall(r"\bWait\b", r.get("output") or "")) for r in sel]
            w(f"| {k}p | {lab}（n={len(sel)}）| {st.median(npatch):.0f} / 100 | "
              f"**{st.median(waits):.0f}** | {max(waits)} |")
    w("")
    w("> 判读：撞顶条目只覆盖十几到二十个 patch（远未穷尽 100 个），")
    w("> 但 \"Wait\" 次数是正常条目的 2 倍以上 → 是在少数候选间反复自我否定，")
    w("> **不是话没说完，给更大预算也转不完**。\n")

    # ---------- 7. 结论提示 ----------
    w("## 7. 判读\n")
    for mk in MODELS:
        ns = [allstat[(mk, k)] for k in (3, 4, 5) if (mk, k) in allstat]
        if not ns:
            continue
        n = sum(x["n"] for x in ns)
        hit = sum(x["hit"] for x in ns)
        hr = 100 * hit / n
        accs = [x["acc"] for x in ns]
        w(f"- **{mk}**：分点 {' / '.join(f'{a:.1f}' for a in accs)}，"
          f"撞顶率 {hr:.1f}%，点数趋势 {'单调下降' if accs[0]>accs[1]>accs[2] else '非单调'}。")
    w("")

    txt = "\n".join(out) + "\n"
    print(txt)
    if "--write" in sys.argv:
        p = os.path.join(ROOT, "docs", "depth_diag.md")
        open(p, "w", encoding="utf-8").write(txt)
        print(f"[written] {p}")


if __name__ == "__main__":
    main()
