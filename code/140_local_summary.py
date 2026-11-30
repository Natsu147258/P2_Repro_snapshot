# -*- coding: utf-8 -*-
"""P² 复刻 · 本地汇总（读 G:/P2_Repro/results，不连远端）

用途有二：
  1) 复核 Table 1（pp）三模型 17 格，与 docs/table1_status.md 对账
  2) 给 Fig.4 替代版提供 Standard / Raw Tool 的配对准确率

判分口径与远端 110_table1.py 完全一致：
  - 深度行 = 3/4/5 三个分点准确率的算术平均（不是混算）
  - 撞顶条目用 n_out_tokens >= budget-8 判定，budget 优先读条目自带字段
  - 文件名含 "__" 的隔离文件（__badprompt / __aborted / __noRel / __rel）一律不参与
"""
import glob
import json
import os
import sys

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

PAPER = {
    "InternVL3_5-2B-MPO": {"mvr": 69.17, "depth": 32.25, "VisCorr": 39.53,
                           "Jigsaw": 83.33, "ObjLoc": 55.74, "Semantic": 46.04},
    "InternVL3_5-4B-MPO": {"mvr": 94.73, "depth": 69.89, "VisCorr": 86.04,
                           "Jigsaw": 90.67, "ObjLoc": 90.16, "Semantic": 62.59},
    "Qwen3-VL-4B-Thinking": {"mvr": 93.98, "depth": 61.02, "VisCorr": 88.37,
                             "Jigsaw": 86.67, "ObjLoc": 85.25, "Semantic": 64.03},
}
NEED = {"mvr": 133, "d3": 115, "d4": 119, "d5": 112, "Jigsaw": 150,
        "ObjLoc": 122, "Semantic": 139, "VisCorr": 172}
ALIAS = {"Object_Localization": "ObjLoc", "Semantic_Correspondence": "Semantic",
         "Visual_Correspondence": "VisCorr", "Jigsaw": "Jigsaw"}
ORDER = ("mvr", "depth", "VisCorr", "Jigsaw", "ObjLoc", "Semantic")
DEFAULT_BUDGET = {"InternVL3_5-2B-MPO": 4600, "InternVL3_5-4B-MPO": 4600,
                  "Qwen3-VL-4B-Thinking": 8192,
                  "Qwen3-VL-4B-Instruct": 8192, "qiuqiu-luna": 8192}


def load(p):
    rows = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def is_trunc(r, model):
    t = r.get("n_out_tokens") or 0
    b = r.get("budget") or DEFAULT_BUDGET.get(model, 8192)
    return t >= b - 8


def acc(rows, model, drop_trunc=False):
    if drop_trunc:
        rows = [r for r in rows if not is_trunc(r, model)]
    if not rows:
        return None
    return 100.0 * sum(1 for r in rows if r.get("correct")) / len(rows)


def collect(model, mode):
    """mode: 'pp' | 'standard' | 'tool'
    返回 (cells, parts)。cells 是逐任务行，parts 是深度 3/4/5 分点。"""
    cells, parts = {}, {"3": [], "4": [], "5": []}
    for p in glob.glob(os.path.join(W, "*%s*%s.jsonl" % (model, mode))):
        b = os.path.basename(p)
        if "__" in b:
            continue
        if mode == "pp" and not b.endswith("_pp.jsonl"):
            continue
        rows = load(p)
        if not rows:
            continue
        if b.startswith("mvr_"):
            cells["mvr"] = rows
        elif b.startswith("depth_"):
            parts[b.split("_")[-2][0]].extend(rows)
        else:
            for full, short in ALIAS.items():
                if b.startswith("task_%s_" % full):
                    cells[short] = rows
    return cells, parts


def task_acc(model, mode):
    """返回 {任务: 准确率}，深度已折成三分点平均。缺的格不出现。"""
    cells, parts = collect(model, mode)
    out = {}
    dp = {k: acc(v, model) for k, v in parts.items() if v}
    if dp:
        out["depth"] = sum(dp.values()) / len(dp)
    for k, rows in cells.items():
        a = acc(rows, model)
        if a is not None:
            out[k] = a
    return out


def main():
    print("# P² 复刻 · 本地汇总\n")
    print("数据目录：`%s`\n" % W)

    print("## 一、Table 1（P² 模式）\n")
    for model, paper in PAPER.items():
        cells, parts = collect(model, "pp")
        dp = {k: acc(v, model) for k, v in parts.items() if v}
        dn = {k: len(v) for k, v in parts.items() if v}
        print("### %s\n" % model)
        print("| 任务 | 论文 | 我们 | Δ | 条数 | 撞顶 | 剔撞顶 |")
        print("|---|---|---|---|---|---|---|")
        for k in ORDER:
            if k == "depth":
                if not dp:
                    print("| depth | %.2f | 未跑 | - | - | - | - |" % paper[k])
                    continue
                a = sum(dp.values()) / len(dp)
                clean = [acc(v, model, True) for v in parts.values() if v]
                ac = sum(clean) / len(clean) if clean else None
                n = sum(dn.values())
                nt = "/".join("%d" % dn[x] for x in ("3", "4", "5") if x in dn)
                tr = sum(sum(1 for r in parts[x] if is_trunc(r, model)) for x in parts)
                need = sum(NEED["d%s" % x] for x in ("3", "4", "5") if x in dn)
                part = " (部分)" if n < need else ""
                print("| depth | %.2f | %.2f | %+.2f | %d%s | %d | %s |"
                      % (paper[k], a, a - paper[k], n, part, tr,
                         "-" if ac is None else "%.2f" % ac))
                print("| └ 分点 | - | %s | - | %s | - | - |"
                      % (" / ".join("%.2f" % dp[x] for x in ("3", "4", "5") if x in dp), nt))
                continue
            rows = cells.get(k)
            if not rows:
                print("| %s | %.2f | 未跑 | - | - | - | - |" % (k, paper[k]))
                continue
            a, ac = acc(rows, model), acc(rows, model, True)
            tr = sum(1 for r in rows if is_trunc(r, model))
            part = " (部分)" if len(rows) < NEED[k] else ""
            print("| %s | %.2f | %.2f | %+.2f | %d%s | %d | %s |"
                  % (k, paper[k], a, a - paper[k], len(rows), part, tr,
                     "-" if ac is None else "%.2f" % ac))
        print()

    print("## 二、Fig.4 替代版数据（P² − 同模型 Standard，单位 pp）\n")
    print("| 模型 | 任务 | Standard | P² | Δ |")
    print("|---|---|---|---|---|")
    for model in PAPER:
        std = task_acc(model, "standard")
        pp = task_acc(model, "pp")
        for k in ORDER:
            if k in std and k in pp:
                print("| %s | %s | %.2f | %.2f | %+.2f |"
                      % (model, k, std[k], pp[k], pp[k] - std[k]))
        print()

    print("## 三、Raw Tool 模式（有则列）\n")
    print("| 模型 | 任务 | Standard | Raw Tool | P² |")
    print("|---|---|---|---|---|")
    for model in PAPER:
        std = task_acc(model, "standard")
        tl = task_acc(model, "tool")
        pp = task_acc(model, "pp")
        for k in ORDER:
            if k in tl:
                s = "%.2f" % std[k] if k in std else "-"
                p = "%.2f" % pp[k] if k in pp else "-"
                print("| %s | %s | %s | %.2f | %s |" % (model, k, s, tl[k], p))
        print()


if __name__ == "__main__":
    main()
