"""审计第三方专家包的 P² 文本是否与官方脚本逐字一致。

做法：用 ast 从官方 qwen3vl 脚本里**原样提取** coords_to_perceptionprogram /
format_annot_coords，配上官方 generate_perception_program.emit_perception_program，
从数值缓存重算 P²，再与交付包里的 perception_program 做 byte 级比对。

这一步是"能不能直接用它的 P²"的唯一判据，不靠主观判断。

用法：
  python code/81_pp_audit.py --expert-dir ".../outputs/expert_outputs"
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream"))
import generate_perception_program as pp  # noqa: E402

QDIR = ROOT / "upstream/qwen3vl"


def jl(p: pathlib.Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def extract_fn(path: pathlib.Path, name: str):
    """从源文件里取函数源码并 exec，保证与官方逐字相同。"""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            seg = ast.get_source_segment(src, n)
            ns: dict = {}
            exec(seg, ns)  # noqa: S102
            return ns[name]
    raise KeyError(f"{name} not found in {path}")


def first_diff(a: str, b: str) -> str:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            lo = max(0, i - 60)
            return (f"第 {i} 字符起不同\n"
                    f"  交付: {a[lo:i+120]!r}\n"
                    f"  复算: {b[lo:i+120]!r}")
    if len(a) != len(b):
        return f"长度不同 {len(a)} vs {len(b)}"
    return "无差异"


def audit(name: str, bundle: pathlib.Path, recompute):
    print("=" * 66)
    print(f"[{name}]")
    rows = jl(bundle)
    same = diff = fail = 0
    sample_shown = False
    for r in rows:
        idx = r["idx"]
        try:
            expect = recompute(r)
        except Exception as e:  # noqa: BLE001
            fail += 1
            if fail <= 2:
                print(f"  ! 复算失败 {idx}: {type(e).__name__}: {e}")
            continue
        got = r.get("perception_program", "")
        if got == expect:
            same += 1
        else:
            diff += 1
            if not sample_shown:
                print(f"  示例差异 idx={idx}\n  {first_diff(got, expect)}")
                sample_shown = True
    print(f"  逐字一致 {same}/{len(rows)} = {same/max(len(rows),1):.1%}"
          f"   有差异 {diff}   复算失败 {fail}")
    return same, diff, fail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-dir", required=True)
    args = ap.parse_args(argv)
    E = pathlib.Path(args.expert_dir)

    # ---------------- Visual Correspondence ----------------
    fn_vc = extract_fn(QDIR / "icl_qwen4b_pp_viscorr.py", "coords_to_perceptionprogram")
    ann_vc = {a["idx"]: a for a in jl(
        E / "annotations/Visual_Correspondence/"
            "Visual_Correspondence_val_annotations.jsonl")}
    # annotations 里同一 idx 有两条（image_1 / image_2），合并
    ann_vc2: dict[str, dict] = {}
    for a in jl(E / "annotations/Visual_Correspondence/"
                   "Visual_Correspondence_val_annotations.jsonl"):
        ann_vc2.setdefault(a["idx"], {})[a["image_field"]] = a
    corr = {r["idx"]: r for r in jl(E / "loftr_outdoor_768/correspondences_val.jsonl")}

    def re_vc(row):
        idx = row["idx"]
        a = ann_vc2[idx]
        coords_pp = fn_vc(a["image_1"]["coords"], a["image_2"]["coords"])
        c = corr[idx]
        field = {k: c[k] for k in ("kpts0", "kpts1", "W1", "H1", "W2", "H2")}
        field["conf"] = c.get("confidence")
        corr_pp, _ = pp.emit_perception_program("correspondence", field=field)
        return "\n".join([coords_pp, corr_pp])

    audit("Visual Correspondence (point-detection + correspondence)",
          E / "loftr_outdoor_768/evaluation_bundle/inputs.jsonl", re_vc)

    # ---------------- Object Localization ----------------
    fn_oc = extract_fn(QDIR / "icl_qwen4b_pp_obj_loc.py", "coords_to_perceptionprogram")
    fn_oc_fmt = extract_fn(QDIR / "icl_qwen4b_pp_obj_loc.py", "format_annot_coords")
    ann_oc = {a["idx"]: a for a in jl(
        E / "annotations/Object_Localization/"
            "Object_Localization_val_annotations.jsonl")}
    det_oc = {r["idx"]: r for r in jl(E / "llmdet_tiny/detections.jsonl")}

    def re_oc(row):
        idx = row["idx"]
        coords = fn_oc_fmt(ann_oc[idx]["coords"])
        coords_pp = fn_oc(coords)
        det_pp, _ = pp.emit_perception_program(
            "object-detection", field=det_oc[idx]["detections"])
        return "\n".join([coords_pp, det_pp])

    audit("Object Localization (point-detection + object-detection)",
          E / "llmdet_tiny/evaluation_bundle/inputs.jsonl", re_oc)

    # ---------------- Semantic Correspondence ----------------
    fn_sc = extract_fn(QDIR / "icl_qwen4b_pp_semantic_correspondence.py",
                       "coords_to_perceptionprogram")
    dift = {r["idx"]: r for r in jl(E / "dift_sd21/raw_pp_outputs_2.jsonl")}

    def re_sc(row):
        idx = row["idx"]
        d = dift[idx]
        coords_pp = fn_sc({"src_coords": d["src_coords"]})
        sem_pp, _ = pp.emit_perception_program(
            "semantic", field={"scores": d["scores"], "tgt_coords": d["tgt_coords"]})
        return "\n".join([coords_pp, sem_pp])

    audit("Semantic Correspondence (point-detection + semantic)",
          E / "dift_sd21/evaluation_bundle/inputs.jsonl", re_sc)
    print("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
