# -*- coding: utf-8 -*-
"""P² 复刻 · Table 1 现状表（在远端跑：python 110_table1.py）

三个口径并列，避免自欺：
  1) 全量     —— 所有已完成条目
  2) 剔撞顶   —— 去掉 n_out_tokens 撞到该条 budget 的条目（它们通常是退化重复，
                 会把「自己配置错了」伪装成「论文复现不了」）
  3) 条数     —— 不足应有条数的标 (部分)

深度行按论文口径 = 3/4/5 三个分点各自准确率的算术平均，不是全体条目混算。
撞顶阈值读每条自己的 budget 字段（Qwen VisCorr 给到 32768），老记录无该字段时退回 8192/4600。
"""
import glob
import json
import os

W = "/root/autodl-tmp/p2/results"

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
                  "Qwen3-VL-4B-Thinking": 8192}


def load(p):
    rows = []
    for ln in open(p, encoding="utf-8"):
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
    b = r.get("budget") or DEFAULT_BUDGET[model]
    return t >= b - 8


def acc(rows, model, drop_trunc=False):
    if drop_trunc:
        rows = [r for r in rows if not is_trunc(r, model)]
    if not rows:
        return None
    return 100.0 * sum(1 for r in rows if r.get("correct")) / len(rows)


def collect(model):
    cells, parts = {}, {"3": [], "4": [], "5": []}
    # 注意：depth 文件叫 depth_{model}_3p_pp.jsonl，中间多一段 "3p"，
    # 用 "*_{model}_pp.jsonl" 是匹配不到的（踩过一次，整行 depth 显示"未跑"）。
    seen = set()
    for p in glob.glob(W + "/*%s*pp.jsonl" % model):
        if p in seen:
            continue
        seen.add(p)
        b = os.path.basename(p)
        if "__" in b:            # __badprompt / __dup 之类的隔离文件不参与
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


def main():
    print("# P² 复刻 · Table 1 现状\n")
    for model, paper in PAPER.items():
        cells, parts = collect(model)
        # 深度：论文 = 三个分点准确率的平均
        dp = {k: acc(v, model) for k, v in parts.items() if v}
        dp_clean = {k: acc(v, model, True) for k, v in parts.items() if v}
        dn = {k: len(v) for k, v in parts.items() if v}
        print("## %s\n" % model)
        print("| 任务 | 论文 | 我们 | Δ | 条数 | 撞顶 | 剔撞顶 |")
        print("|---|---|---|---|---|---|---|")
        for k in ORDER:
            if k == "depth":
                if not dp:
                    print("| depth | %.2f | 未跑 | - | - | - | - |" % paper[k])
                    continue
                a = sum(dp.values()) / len(dp)
                ac = sum(dp_clean.values()) / len(dp_clean) if dp_clean else None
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


if __name__ == "__main__":
    main()
