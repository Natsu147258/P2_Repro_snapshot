"""Jigsaw：把专家输出统计转成 P² 文本（复刻论文 Sec. 3.2.4）。

输入  data/derived/jigsaw/jigsaw_stats.jsonl   （由 70_jigsaw_expert.py 产出）
输出  data/derived/jigsaw/jigsaw_pp.jsonl       （每行 {idx, pp, json}）

P² 文本由上游 generate_perception_program.emit_perception_program 原样生成，
不自造格式，保证与论文/上游一致。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream"))
import generate_perception_program as pp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="data/derived/jigsaw/jigsaw_stats.jsonl")
    ap.add_argument("--out", default="data/derived/jigsaw/jigsaw_pp.jsonl")
    ap.add_argument("--show", type=int, default=1, help="打印前 N 条 PP")
    args = ap.parse_args(argv)

    src = ROOT / args.stats
    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            idx = rec.pop("idx")
            text, prog = pp.emit_perception_program("jigsaw", field=rec)
            g.write(json.dumps({"idx": idx, "pp": text, "json": prog},
                               ensure_ascii=False) + "\n")
            n += 1
            if n <= args.show:
                print(f"===== {idx} =====")
                print(text)
                print()
    print(f"[jigsaw-pp] 写出 {n} 条 -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
