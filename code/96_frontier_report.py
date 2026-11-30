"""闭源行（GPT / Gemini 替代实验）结果盘点与清洗。

背景：2026-11-21 中转站余额耗尽（403 Insufficient user quota, remaining ¥-0.0047），
两条流水线在 error 上反复重试并写入 error 记录。这些记录如果留在主文件里，
--resume 会当成"已完成"直接跳过，导致永久缺口。

本脚本做三件事：
1. 把带 error 的记录分离到 <name>.errors.jsonl，主文件只留有效结果；
2. 按任务给出 期望条数 / 有效条数 / 缺口，以及准确率；
3. 输出 Standard vs P² 的对照（这是用户要的"加 P² 前后的变化"）。

用法：
    python code/96_frontier_report.py            # 只报告
    python code/96_frontier_report.py --clean    # 同时清洗（改写主文件）
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
FR = ROOT / "results" / "frontier"

# 本地数据集条数（MVR 133 / VisCorr 172 / Semantic 139 / ObjLoc 122 / Jigsaw 150 / Depth 346）
EXPECT = {
    "mvr": 133,
    "semantic": 139,
    "objloc": 122,
    "viscorr": 172,
    "jigsaw": 150,
    "depth": 346,
}
MODES = ("standard", "pp", "tool")


def load(p: pathlib.Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def split_errors(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    ok = [r for r in rows if not r.get("error")]
    bad = [r for r in rows if r.get("error")]
    return ok, bad


def dedup(rows: list[dict], key: str = "idx") -> list[dict]:
    """同一 idx 若被重跑多次，保留最后一条有效记录。"""
    seen: dict[str, dict] = {}
    for r in rows:
        seen[r.get(key, "")] = r
    return list(seen.values())


def acc(rows: list[dict]) -> str:
    if not rows:
        return "   -  "
    ok = sum(1 for r in rows if r.get("correct"))
    return f"{100 * ok / len(rows):5.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="把 error 记录移到 .errors.jsonl")
    args = ap.parse_args()

    for d in sorted(FR.glob("*")):
        if not d.is_dir():
            continue
        print(f"\n===== {d.name}")
        table: dict[str, dict[str, list[dict]]] = {}
        for p in sorted(d.glob("*.jsonl")):
            if p.name.endswith(".errors.jsonl"):
                continue
            task, _, mode = p.stem.partition("_")
            rows = load(p)
            ok, bad = split_errors(rows)
            ok = dedup(ok)
            if args.clean and bad:
                with (d / f"{p.stem}.errors.jsonl").open("a", encoding="utf-8") as f:
                    for r in bad:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                with p.open("w", encoding="utf-8") as f:
                    for r in ok:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            table.setdefault(task, {})[mode] = ok
            exp = EXPECT.get(task, 0)
            gap = exp - len(ok)
            flag = "" if gap == 0 else f"  ← 缺 {gap}"
            errs = f"  (剔除 error {len(bad)})" if bad else ""
            print(f"  {task:8s} {mode:8s} {len(ok):4d}/{exp:<4d} acc={acc(ok)}{errs}{flag}")

        # Standard vs P² 对照
        for task in table:
            std = table[task].get("standard")
            pp = table[task].get("pp")
            if not std or not pp:
                continue
            n = min(len(std), len(pp))
            by_idx = {r["idx"]: r for r in std}
            pairs = [(by_idx[r["idx"]], r) for r in pp if r["idx"] in by_idx]
            if not pairs:
                continue
            a = 100 * sum(1 for s, _ in pairs if s.get("correct")) / len(pairs)
            b = 100 * sum(1 for _, p in pairs if p.get("correct")) / len(pairs)
            fix = sum(1 for s, p in pairs if not s.get("correct") and p.get("correct"))
            brk = sum(1 for s, p in pairs if s.get("correct") and not p.get("correct"))
            print(f"  ── {task:8s} 配对 {len(pairs):3d} 条："
                  f"Standard {a:5.1f}% → P² {b:5.1f}%  Δ{b - a:+.1f}pp"
                  f"  (修好 {fix} / 弄坏 {brk})")


if __name__ == "__main__":
    main()
