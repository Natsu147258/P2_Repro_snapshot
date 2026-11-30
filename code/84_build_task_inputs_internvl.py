"""四任务 P² · InternVL 侧格式（与 Qwen 侧不同：点块用 `(x, y)` + 4 空格分组）。

为什么需要两份：上游把 P² 生成逻辑写了两份——根目录 `generate_perception_program.py`
（Qwen 脚本用）和 `internvl/pp_tools/`（InternVL 脚本用）。两者 note 的缩进不同，
点块写法也不同（Qwen 用 `  - c: [x, y]` 平铺，InternVL 用 `  - c: (x, y)` 分组）。
各模型行用各自的那份，才是逐字复刻。

输入（第三方专家包 + 我们自建的 jigsaw 统计）
  {E}/loftr_outdoor_768/correspondences_val.jsonl          172 条 LoFTR 匹配
  {E}/annotations/Visual_Correspondence/*.jsonl            多行/idx 的点标注
  {E}/dift_sd21/raw_pp_outputs_2.jsonl                     139 条 DIFT 相似度
  {E}/llmdet_tiny/detections.jsonl + annotations/…         122 条检测 + 候选框角点
  data/derived/jigsaw/jigsaw_stats.jsonl                   150 条 SSIM/HSV/NCC

输出  data/derived/tasks_ivl/{Task}_inputs.jsonl  {idx, pp, pp_source, raw_tool, gold}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream" / "internvl"))

import pandas as pd  # noqa: E402

import pp_tools as pp  # noqa: E402
from pp_tools import (coords_to_perceptionprogram,  # noqa: E402
                      coords_to_perceptionprogram_multi_image)
from pp_tools.eval_blink import VisualCorrespondencePromptGenerator  # noqa: E402

OUTDIR = ROOT / "data" / "derived" / "tasks_ivl"


def jl(path):
    p = pathlib.Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def gold_map(task: str) -> dict:
    df = pd.read_parquet(ROOT / "data" / "parquet" / f"{task}_val.parquet")
    return {str(r["idx"]): str(r["answer"]) for _, r in df.iterrows()}


def build_jigsaw(E: pathlib.Path) -> list[dict]:
    gold = gold_map("Jigsaw")
    out = []
    for rec in jl(ROOT / "data" / "derived" / "jigsaw" / "jigsaw_stats.jsonl"):
        rec = dict(rec)
        idx = rec.pop("idx")
        text, _ = pp.emit_perception_program("jigsaw", field=rec)
        out.append({"idx": idx, "pp": text, "pp_source": "internvl-emit/jigsaw",
                    "raw_tool": None, "gold": gold.get(idx)})
    return out


def build_semantic(E: pathlib.Path) -> list[dict]:
    gold = gold_map("Semantic_Correspondence")
    rows = jl(E / "dift_sd21" / "raw_pp_outputs_2.jsonl")
    out = []
    for r in rows:
        idx = r["idx"]
        src = (r.get("src_coords") or [None, None])[:2]
        coords_pp = ""
        if src[0] is not None:
            coords_pp = coords_to_perceptionprogram_multi_image([{
                "x": src[0], "y": src[1], "label": "REF",
                "image": "Image 1 (Source)"}])
        sem_pp, _ = pp.emit_perception_program(
            "semantic", field={"scores": r["scores"], "tgt_coords": r["tgt_coords"]})
        text = f"{coords_pp}\n{sem_pp}".strip()
        out.append({"idx": idx, "pp": text, "pp_source": "internvl-emit/semantic",
                    "raw_tool": r.get("raw_tool"), "gold": gold.get(idx)})
    return out


def build_objloc(E: pathlib.Path) -> list[dict]:
    gold = gold_map("Object_Localization")
    annots = {a["idx"]: a for a in jl(E / "annotations" / "Object_Localization"
                                      / "Object_Localization_val_annotations.jsonl")}
    dets = {d["idx"]: d for d in jl(E / "llmdet_tiny" / "detections.jsonl")}
    out = []
    for idx in annots:
        combined = ""
        a = annots.get(idx) or {}
        coords = a.get("coords") or []
        formatted = []
        for c in coords:
            label = c["label"]
            if "_" in label:
                bbox_id, position = label.split("_", 1)
                new_label = f"Bounding box {bbox_id}, {position.replace('_', '-')} corner"
            else:
                new_label = label
            formatted.append({"x": int(round(c["x"])), "y": int(round(c["y"])),
                              "label": new_label})
        if formatted:
            combined = coords_to_perceptionprogram(formatted)
        det = (dets.get(idx) or {}).get("detections") or []
        if det:
            det_pp, _ = pp.emit_perception_program("object-detection", field=det)
            combined = f"{combined}\n\n{det_pp}" if combined else det_pp
        out.append({"idx": idx, "pp": combined, "pp_source": "internvl-emit/objloc",
                    "raw_tool": (dets.get(idx) or {}).get("raw_tool"),
                    "gold": gold.get(idx)})
    return out


def build_viscorr(E: pathlib.Path) -> list[dict]:
    gold = gold_map("Visual_Correspondence")
    corr = jl(E / "loftr_outdoor_768" / "correspondences_val.jsonl")
    # eval_blink 要求 entry["correspondences"] = {kpts0, kpts1}
    tmp = pathlib.Path(tempfile.mkdtemp()) / "corr_wrapped.jsonl"
    with tmp.open("w", encoding="utf-8") as f:
        for r in corr:
            f.write(json.dumps({"idx": r["idx"], "correspondences": {
                "kpts0": r["kpts0"], "kpts1": r["kpts1"],
                "W1": r["W1"], "H1": r["H1"],
                "W2": r["W2"], "H2": r["H2"]}}) + "\n")
    gen = VisualCorrespondencePromptGenerator(
        correspondences_path=str(tmp),
        point_annotations_path=str(E / "annotations" / "Visual_Correspondence"
                                   / "Visual_Correspondence_val_annotations.jsonl"),
        task="visual_correspondence")
    raw = {r["idx"]: r for r in corr}
    out = []
    Q = "__Q__"
    for idx in raw:
        try:
            full = gen.generate_prompt(Q, idx)
        except KeyError as e:
            print(f"  跳过 {idx}: {e}")
            continue
        text = full[len(Q):].strip()
        out.append({"idx": idx, "pp": text, "pp_source": "internvl-gen/viscorr",
                    "raw_tool": raw[idx].get("raw_tool"), "gold": gold.get(idx)})
    return out


BUILDERS = {
    "Jigsaw": build_jigsaw,
    "Semantic_Correspondence": build_semantic,
    "Object_Localization": build_objloc,
    "Visual_Correspondence": build_viscorr,
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-dir", required=True)
    ap.add_argument("--tasks", default="all")
    args = ap.parse_args(argv)
    E = pathlib.Path(args.expert_dir)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    tasks = list(BUILDERS) if args.tasks == "all" else args.tasks.split(",")

    for task in tasks:
        rows = BUILDERS[task](E)
        dst = OUTDIR / f"{task}_inputs.jsonl"
        with dst.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lens = sorted(len(r["pp"]) for r in rows)
        full = sum(1 for r in rows if r["pp"])
        print(f"{task:24s} n={len(rows):4d} 有P²={full:4d} "
              f"长度中位={lens[len(lens)//2] if lens else 0} -> {dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
