"""从上游 qwen3vl/ 脚本里 AST 抽取 Qwen 专用的 system / ICL prompt。

为什么单独抽：上游对 Qwen 和 InternVL 用的是两套不同 prompt。
InternVL 那套（SYSTEM_PROMPT_PP）带"不许超过 2000 词 / 必须 \\boxed{}"等强约束；
Qwen 那套是极简版，直接要求 "(A)" 格式。用错会导致 Thinking 变体把 token
全烧在复述 P² 上（实测：逐条抄 100 个 patch，1000+ token 还没给出答案）。

产出：data/prompts_qwen.json
"""
import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
UP = ROOT / "upstream" / "qwen3vl"

TARGETS = {
    "pp_mvr": ("icl_qwen4b_pp_mvr.py", "call_qwen3_4b_with_pp"),
    "tool_mvr": ("icl_qwen4b_tool_mvr.py", "call_qwen3_4b_with_tool"),
}


def extract(fname: str, func: str) -> dict:
    src = (UP / fname).read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == func), None)
    if fn is None:
        raise SystemExit(f"{fname}: 找不到函数 {func}")

    out = {}
    for node in fn.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in ("system", "icl_example"):
                v = node.value
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    out[t.id] = v.value.strip()
    return out


def main() -> int:
    res = {}
    for key, (fname, func) in TARGETS.items():
        d = extract(fname, func)
        res[f"{key}_system"] = d.get("system", "")
        res[f"{key}_icl"] = d.get("icl_example", "")
        print(f"{key:10s} system={len(res[f'{key}_system']):4d} chars  "
              f"icl={len(res[f'{key}_icl']):4d} chars")

    dst = ROOT / "data" / "prompts_qwen.json"
    dst.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
