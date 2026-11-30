"""离线重判分：不重跑模型，只从已存 output 重新派生 pred / correct。

背景（为什么需要这个脚本）：
  - 旧口径 `correct = pred == gold`，撞顶/未答（pred=None）被当成"答错"计入分母，
    于是 pp 模式的准确率被系统性压低（撞顶越多压低越多）。
  - 论文口径是"撞顶记 None"——None 既不是对也不是错，必须单独计数、单独报告。
  - 同一次实验里还混过 4096+retry8192 与纯 8192 两种预算（旧 queue_depth.sh），
    所以 n_out_tokens 不能直接横向比较。

本脚本给出三套并列口径，互不污染：
  all      : 分母 = 全部条数，None 记错（旧口径，仅用于和旧报告对账）
  answered : 分母 = 抽出答案的条数，None 剔除（论文"记 None"口径）
  rescued  : 在 answered 基础上，对未答条目做保守二次抽取（只认显式
             "answer is (B)" / "答案是 B" / 独占一行的裸字母），
             并单独统计被救回多少条——救回率本身是"prompt 是否该修"的证据。

用法：
  python code/48_rescore.py --dir results --out results/rescore.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys

CAP = 8192

# 严格口径：上游同款 (X)
STRICT = re.compile(r"(?<!\w)\(\s*([A-Ea-e])\s*\)(?!\w)")
# 保守救援：必须显式声明答案
DECLARED = re.compile(
    r"(?:answer|Answer|ANSWER|答案)\s*(?:is|:|：|=)?\s*[\(\[]?\s*([A-E])\s*[\)\]]?(?![\w(])")
# 独占一行的裸字母（含 (B) 形式）
STANDALONE = re.compile(r"^\s*[\(\[]?\s*([A-E])\s*[\)\]]?\s*[.。]?\s*$")


def strict_pred(out: str) -> str | None:
    m = STRICT.findall(out or "")
    return "(%s)" % m[-1].upper() if m else None


def rescue_pred(out: str) -> str | None:
    """仅在严格口径失败时调用；只在尾部区域找，避免把推理中间的枚举当答案。"""
    if not out:
        return None
    tail = out[-600:]
    m = DECLARED.findall(tail)
    if m:
        return "(%s)" % m[-1].upper()
    lines = [ln for ln in tail.splitlines() if ln.strip()]
    for ln in reversed(lines[-4:]):
        m = STANDALONE.match(ln)
        if m:
            return "(%s)" % m.group(1).upper()
    return None


def parse_name(name: str):
    m = re.match(r"^(depth|mvr)_(.+?)_(\d)p_(pp|tool|standard)\.jsonl$", name)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3)), m.group(4)


def load(path: pathlib.Path) -> list[dict]:
    recs, seen = [], set()
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        k = r.get("qid", r.get("idx"))
        if k in seen:                     # 旧文件重试时整份重写，可能有重复
            continue
        seen.add(k)
        recs.append(r)
    return recs


def score(recs: list[dict]) -> dict:
    n = len(recs)
    ans = ok_all = ok_ans = trunc = 0
    rescued = ok_res = 0
    for r in recs:
        gold = (r.get("gold") or "").strip()
        out = r.get("output") or ""
        p = strict_pred(out)
        if r.get("n_out_tokens", 0) >= CAP:
            trunc += 1
        if p is None:
            q = rescue_pred(out)
            if q is not None:
                rescued += 1
                if q == gold:
                    ok_res += 1
            continue
        ans += 1
        if p == gold:
            ok_all += 1
            ok_ans += 1
    return dict(
        n=n, answered=ans, trunc=trunc, rescued=rescued,
        ok_all=ok_all, ok_ans=ok_ans, ok_res=ok_res + ok_ans,
        acc_all=ok_all / n if n else 0.0,
        acc_ans=ok_ans / ans if ans else 0.0,
        acc_res=(ok_res + ok_ans) / (ans + rescued) if (ans + rescued) else 0.0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="")
    ap.add_argument("--task", default="depth", help="depth / mvr / 留空=全部")
    args = ap.parse_args()

    root = pathlib.Path(args.dir)
    if not root.is_absolute():
        root = pathlib.Path(__file__).resolve().parent.parent / args.dir
    files = sorted(root.glob("*.jsonl"))
    rows, table = [], {}
    for f in files:
        k = parse_name(f.name)
        if not k:
            continue
        task, model, split, mode = k
        if args.task and task != args.task:
            continue
        s = score(load(f))
        if not s["n"]:
            continue
        s.update(task=task, model=model, split=split, mode=mode, file=f.name)
        rows.append(s)
        table.setdefault(model, {}).setdefault(mode, {})[split] = s

    hdr = ("%-26s %-9s %-18s %-18s %-18s" %
           ("model", "mode", "3点", "4点", "5点"))
    print("口径：ans=非撞顶准确率（None 剔除，论文口径）")
    print("      all=全部条数准确率（None 记错，旧口径）")
    print("      res=保守救援后准确率   tr=撞顶条数\n")
    print(hdr)
    print("-" * len(hdr))
    for model in sorted(table):
        for mode in ("pp", "tool", "standard"):
            cells = []
            for sp in (3, 4, 5):
                s = table[model].get(mode, {}).get(sp)
                if not s:
                    cells.append("—")
                else:
                    cells.append("%.1f/%.1f tr%d" % (100 * s["acc_ans"],
                                                     100 * s["acc_all"], s["trunc"]))
            if any(c != "—" for c in cells):
                print("%-26s %-9s %-18s %-18s %-18s" % (model, mode, *cells))
        print()

    if rows:
        tot = len(rows)
        n_all = sum(r["n"] for r in rows)
        print("合计 %d 个 cell / %d 条记录" % (tot, n_all))
        res = sum(r["rescued"] for r in rows)
        if res:
            print("可救援（撞顶但显式给出了答案）：%d 条，占撞顶总数 %d 的 %.1f%%"
                  % (res, sum(r["trunc"] for r in rows),
                     100.0 * res / max(sum(r["trunc"] for r in rows), 1)))

    if args.out:
        p = pathlib.Path(args.out)
        if not p.is_absolute():
            p = root.parent / args.out
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nCSV -> %s" % p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
