"""从上游模块里直接抽出 prompt 常量，落成 JSON。

为什么不手抄：P² 的效果对 prompt 措辞极度敏感（上游在 ICL 里用全大写
"DO NOT REVERSE THE LOGIC!!!" 这种强约束），抄错一个词就可能掉十几个点。
这里用 importlib 从原文件加载，保证逐字节一致。

产出：data/prompts.json
"""
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
UP = ROOT / "upstream" / "internvl" / "prompts"

SOURCES = {
    "default/system_prompts.py": [
        "SYSTEM_PROMPT_PP", "SYSTEM_PROMPT_TOOL", "SYSTEM_PROMPT_COT",
    ],
    "multi_view_reasoning/icl_examples.py": [
        "ICL_EXAMPLE_PP", "ICL_EXAMPLE_TOOL",
    ],
}


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(f"_up_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    out = {}
    for rel, names in SOURCES.items():
        mod = load_module(UP / rel)
        for n in names:
            out[n] = getattr(mod, n)
            print(f"{n:20s} {len(out[n]):5d} chars")
    dst = ROOT / "data" / "prompts.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
