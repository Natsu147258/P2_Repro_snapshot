"""把三任务的专家包整理成统一的评测输入（P² 全部按官方脚本复算）。

背景（一条重要的纠错）：
  上一轮我误判 `modality: point-detection` 是"上游不存在、Codex 自创"，
  并声称它的 items 拆分是缩进错误。用 ast 提取官方函数逐字复算后证明：
    * Visual Correspondence 172/172 与官方逐字一致
    * Object Localization   122/122 与官方逐字一致（含 "Bounding box A, upper-left corner"
      这种标签改写 —— 那是官方 format_annot_coords 的行为）
    * Semantic Correspondence 0/139：note 被简化、items 由官方平铺(2 空格)改成 4 空格分组
  因此只有 semantic 需要还原官方格式。

本脚本产出：
  data/derived/tasks/{task}_inputs.jsonl
    {idx, pp, pp_source, raw_tool, gold}
  pp_source = "verbatim"（与官方逐字一致，直接沿用交付包）
            = "official-recomputed"（用官方函数重算）

用法：
  python code/82_build_task_inputs.py --expert-dir ".../expert_outputs"
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream"))
import generate_perception_program as pp  # noqa: E402

QDIR = ROOT / "upstream/qwen3vl"
OUTDIR = ROOT / "data/derived/tasks"


def jl(p: pathlib.Path):
    return [json.loads(x) for x in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
            if x.strip()]


def extract_fn(path: pathlib.Path, name: str):
    src = path.read_text(encoding="utf-8")
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            ns: dict = {}
            exec(ast.get_source_segment(src, n), ns)  # noqa: S102
            return ns[name]
    raise KeyError(name)


def golds(task: str) -> dict[str, str]:
    df = pd.read_parquet(ROOT / f"data/parquet/{task}_val.parquet")
    return {str(r["idx"]): str(r["answer"]).strip().strip("()").upper()
            for _, r in df.iterrows()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-dir", required=True)
    args = ap.parse_args(argv)
    E = pathlib.Path(args.expert_dir)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # ---------------- Visual Correspondence（官方逐字，直接沿用） ----------------
    vc_bundle = jl(E / "loftr_outdoor_768/evaluation_bundle/inputs.jsonl")
    g = golds("Visual_Correspondence")
    rows = []
    miss = 0
    for r in vc_bundle:
        rt = E / "loftr_outdoor_768" / f"raw_tool/{r['idx']}.png"
        if not rt.exists():
            miss += 1
        rows.append({"idx": r["idx"], "pp": r["perception_program"],
                     "pp_source": "verbatim",
                     "raw_tool": f"loftr_outdoor_768/raw_tool/{r['idx']}.png",
                     "gold": g.get(r["idx"])})
    _write("Visual_Correspondence", rows, miss)

    # ---------------- Object Localization（官方逐字，直接沿用） ----------------
    oc_bundle = jl(E / "llmdet_tiny/evaluation_bundle/inputs.jsonl")
    g = golds("Object_Localization")
    rows = []
    miss = 0
    for r in oc_bundle:
        rt = E / "llmdet_tiny" / f"raw_tool/{r['idx']}.png"
        if not rt.exists():
            miss += 1
        rows.append({"idx": r["idx"], "pp": r["perception_program"],
                     "pp_source": "verbatim",
                     "raw_tool": f"llmdet_tiny/raw_tool/{r['idx']}.png",
                     "gold": g.get(r["idx"])})
    _write("Object_Localization", rows, miss)

    # ---------------- Semantic Correspondence（还原官方平铺格式） ----------------
    fn_sc = extract_fn(QDIR / "icl_qwen4b_pp_semantic_correspondence.py",
                       "coords_to_perceptionprogram")
    dift = {r["idx"]: r for r in jl(E / "dift_sd21/raw_pp_outputs_2.jsonl")}
    g = golds("Semantic_Correspondence")
    rows = []
    miss = 0
    for idx, d in dift.items():
        coords_pp = fn_sc({"src_coords": d["src_coords"]})
        sem_pp, _ = pp.emit_perception_program(
            "semantic", field={"scores": d["scores"], "tgt_coords": d["tgt_coords"]})
        rt = E / "dift_sd21" / f"raw_tool/{idx}.png"
        if not rt.exists():
            miss += 1
        rows.append({"idx": idx, "pp": "\n".join([coords_pp, sem_pp]),
                     "pp_source": "official-recomputed",
                     "raw_tool": f"dift_sd21/raw_tool/{idx}.png",
                     "gold": g.get(idx)})
    _write("Semantic_Correspondence", rows, miss)
    return 0


def _write(task: str, rows: list[dict], miss_img: int):
    p = OUTDIR / f"{task}_inputs.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["pp"]) for r in rows]
    golds_n = sum(1 for r in rows if r["gold"])
    src = {r["pp_source"] for r in rows}
    print(f"[{task}] {len(rows)} 条 -> {p.name}")
    print(f"    pp_source={src}  有 gold={golds_n}  缺 raw_tool 图={miss_img}")
    print(f"    pp 长度 中位 {sorted(lens)[len(lens)//2]} / 最大 {max(lens)}")


if __name__ == "__main__":
    sys.exit(main())
