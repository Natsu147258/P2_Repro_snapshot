# -*- coding: utf-8 -*-
"""汇总 Table 3 在 HardBLINK 3/4/5 三列上的复现结果（含配对检验与上限对照）。

为什么要单独一个脚本
--------------------
3 点这一列的结果散在 `results/fig7_vs_h3`（VS）与 `results/fig7_vs_h3p2`（VS+P²），
4/5 点在 `results/table3_h4*` / `table3_h5*`；判分口径相同但目录不同。本脚本一次读全，
输出可直接贴进 REPORT.md 的表，并把"上限"（来自 code/147_p2_ceiling.py）并排放，
用来检验 REPORT.md §8.6 的预测：**基线跌破 82 则增益转正**。

判分口径
--------
读 tokens jsonl 的 `correct` 字段（由 131_vs_run.py 用修好的 extract_choice 生成）；
若某文件早于判分修复，用 --rescore 走 145_rescore_vs.py 的解析器重算。

用法
----
    ./venv/Scripts/python.exe code/149_table3_full.py
    ./venv/Scripts/python.exe code/149_table3_full.py --markdown   # 只出 md 表
"""
from __future__ import annotations

import argparse
import json
import pathlib
from math import comb

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# 论文 Table 3
PAPER = {
    "VS": {3: 71.77, 4: 62.90, 5: 56.45},
    "VS + P²": {3: 81.45, 4: 83.06, 5: 79.84},
}

# (点数, 设置) -> tokens jsonl
FILES = {
    (3, "VS"): RES / "fig7_vs_h3" / "tokens_blink_hard3.jsonl",
    (3, "VS + P²"): RES / "fig7_vs_h3p2" / "tokens_blink_hard3_p2.jsonl",
    (4, "VS"): RES / "table3_h4" / "tokens_blink_hard4.jsonl",
    (4, "VS + P²"): RES / "table3_h4p2" / "tokens_blink_hard4_p2.jsonl",
    (5, "VS"): RES / "table3_h5" / "tokens_blink_hard5.jsonl",
    (5, "VS + P²"): RES / "table3_h5p2" / "tokens_blink_hard5_p2.jsonl",
}

# 由 code/147_p2_ceiling.py 实测（中点规则 / 像素级采样）
CEILING = {
    3: {"p2_mid": 82.3, "pixel": 92.2, "strict": 23.9},
    4: {"p2_mid": 81.9, "pixel": 96.6, "strict": 21.6},
    5: {"p2_mid": 71.6, "pixel": 94.6, "strict": 13.8},
}


def load(path: pathlib.Path) -> dict[int, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("ok"):
                out[int(r["sample"].split("_")[-1])] = r
    return out


def mcnemar(rows_a: dict, rows_b: dict) -> tuple[int, int, float]:
    """返回 (a 独对, b 独对, exact p)。"""
    ks = sorted(set(rows_a) & set(rows_b))
    b = sum(1 for k in ks if rows_a[k]["correct"] and not rows_b[k]["correct"])
    c = sum(1 for k in ks if not rows_a[k]["correct"] and rows_b[k]["correct"])
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n * 2
    return b, c, min(p, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()

    data = {key: load(p) for key, p in FILES.items()}

    print("## Table 3 复现（HardBLINK 3/4/5）\n")
    print("| 点数 | 设置 | 论文 | 我们 | Δ | n | 轮数中位 | token 中位 | P² 上限 | 像素上限 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in (3, 4, 5):
        for setting in ("VS", "VS + P²"):
            rows = data[(k, setting)]
            if not rows:
                print(f"| {k} | {setting} | {PAPER[setting][k]:.2f} | — | — | 0 | — | — | "
                      f"{CEILING[k]['p2_mid']:.1f} | {CEILING[k]['pixel']:.1f} |")
                continue
            n = len(rows)
            acc = 100.0 * sum(1 for r in rows.values() if r["correct"]) / n
            turns = sorted(r["n_turns"] for r in rows.values())[n // 2]
            toks = sorted(r["total"] for r in rows.values())[n // 2]
            print(f"| {k} | {setting} | {PAPER[setting][k]:.2f} | **{acc:.2f}** | "
                  f"{acc - PAPER[setting][k]:+.2f} | {n} | {turns} | {toks:,} | "
                  f"{CEILING[k]['p2_mid']:.1f} | {CEILING[k]['pixel']:.1f} |")

    print("\n### 增益对照\n")
    print("| 点数 | 论文增益 | 我们增益 | 我们 VS 基线 | 是否跌破 P² 上限 |")
    print("|---|---|---|---|---|")
    for k in (3, 4, 5):
        a, b = data[(k, "VS")], data[(k, "VS + P²")]
        if not a or not b:
            print(f"| {k} | {PAPER['VS + P²'][k] - PAPER['VS'][k]:+.2f} | — | — | — |")
            continue
        acc_a = 100.0 * sum(r["correct"] for r in a.values()) / len(a)
        acc_b = 100.0 * sum(r["correct"] for r in b.values()) / len(b)
        flag = "是" if acc_a < CEILING[k]["p2_mid"] else "否（仍高于上限）"
        print(f"| {k} | {PAPER['VS + P²'][k] - PAPER['VS'][k]:+.2f} | {acc_b - acc_a:+.2f} | "
              f"{acc_a:.2f} | {flag} |")

    print("\n### 逐条配对（McNemar exact）\n")
    print("| 点数 | VS 独对 | P² 独对 | p |")
    print("|---|---|---|---|")
    for k in (3, 4, 5):
        a, b = data[(k, "VS")], data[(k, "VS + P²")]
        if not a or not b:
            print(f"| {k} | — | — | — |")
            continue
        bo, co, p = mcnemar(a, b)
        print(f"| {k} | {bo} | {co} | {p:.3f} |")

    if not args.markdown:
        print("\n### 预测检验（REPORT.md §8.6）\n")
        for k in (4, 5):
            a = data[(k, "VS")]
            if not a:
                print(f"- {k} 点：无数据")
                continue
            acc = 100.0 * sum(r["correct"] for r in a.values()) / len(a)
            verdict = ("基线跌破 P² 上限 → 增益应转正" if acc < CEILING[k]["p2_mid"]
                       else "基线仍高于 P² 上限 → 增益应为负，指向模型代差")
            print(f"- {k} 点：VS 基线 {acc:.2f}% vs P² 上限 {CEILING[k]['p2_mid']:.1f}% → {verdict}")


if __name__ == "__main__":
    main()
