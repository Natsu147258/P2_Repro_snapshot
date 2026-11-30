"""从上游 qwen3vl 脚本 AST 抽取「相对深度」任务的 prompt（3/4/5 点各一套 ICL）。

为什么要抽而不是抄：上游 icl_qwen4b_{pp,tool}_rde.py 里内嵌了 3/4/5 点三个
ICL 示例（含具体坐标与深度区间），逐字手抄极易出错；AST 抽取能保证逐字节一致。

产出：data/prompts_depth.json
"""
from __future__ import annotations

import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
UP = ROOT / "upstream" / "qwen3vl"

FILES = {"pp": "icl_qwen4b_pp_rde.py", "tool": "icl_qwen4b_tool_rde.py"}
WANT = ("system_", "icl_3p_example", "icl_4p_example", "icl_5p_example")


def extract(fname: str) -> dict:
    tree = ast.parse((UP / fname).read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in WANT:
                v = node.value
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    out[t.id] = v.value.strip()
    return out


def main() -> int:
    res = {}
    for mode, fname in FILES.items():
        d = extract(fname)
        for k in WANT:
            res[f"{mode}_{k}"] = d.get(k, "")
        print(f"{mode:5s} " + "  ".join(f"{k}={len(d.get(k,''))}" for k in WANT))

    missing = [k for k, v in res.items() if not v]
    if missing:
        print("!! 缺失:", missing)

    dst = ROOT / "data" / "prompts_depth.json"
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
