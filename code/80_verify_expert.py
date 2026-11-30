"""验证第三方（Codex）公开专家重建是否可用。

只做三件事，全部是"能否用"的硬指标：
  1) 数值能否被上游 emit_perception_program 直接消费（modality 对齐检查）
  2) 用专家数值直接预测答案，与 gold 比对（打分方向是否可信）
  3) 候选点/框坐标是否落在合理范围、与图像尺寸自洽

不写任何模型推理，纯离线。

用法：
  python code/80_verify_expert.py --expert-dir "C:/.../outputs/expert_outputs"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "upstream"))
import generate_perception_program as pp  # noqa: E402


def jl(p: pathlib.Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def gold_map(task: str) -> dict[str, str]:
    df = pd.read_parquet(ROOT / f"data/parquet/{task}_val.parquet")
    return {str(r["idx"]): str(r["answer"]).strip().strip("()").upper()
            for _, r in df.iterrows()}


# ------------------------------------------------------------------ 1) 格式

def check_formats(ed: pathlib.Path):
    print("=" * 60)
    print("[1] 数值 -> 上游生成器 是否可消费")
    ok = {}

    # correspondence
    rows = jl(ed / "loftr_outdoor_768/correspondences_val.jsonl")
    r = rows[0]
    field = {k: r[k] for k in ("kpts0", "kpts1", "W1", "H1", "W2", "H2")}
    field["conf"] = r.get("confidence")
    try:
        txt, _ = pp.emit_perception_program("correspondence", field=field)
        n_items = txt.count("  - p:")
        ok["correspondence"] = f"OK  items={n_items}  len={len(txt)}"
    except Exception as e:  # noqa: BLE001
        ok["correspondence"] = f"FAIL {type(e).__name__}: {e}"

    # semantic
    rows_s = jl(ed / "dift_sd21/raw_pp_outputs_2.jsonl")
    rs = rows_s[0]
    try:
        txt, _ = pp.emit_perception_program(
            "semantic", field={"scores": rs["scores"], "tgt_coords": rs["tgt_coords"]})
        ok["semantic"] = f"OK  len={len(txt)}"
    except Exception as e:  # noqa: BLE001
        ok["semantic"] = f"FAIL {type(e).__name__}: {e}"

    # object-detection
    rows_o = jl(ed / "llmdet_tiny/detections.jsonl")
    ro = rows_o[0]
    try:
        txt, _ = pp.emit_perception_program("object-detection", field=ro["detections"])
        ok["object-detection"] = f"OK  dets={len(ro['detections'])}  len={len(txt)}"
    except Exception as e:  # noqa: BLE001
        ok["object-detection"] = f"FAIL {type(e).__name__}: {e}"

    for k, v in ok.items():
        print(f"  {k:18s} {v}")
    return ok


# ------------------------------------------------------------------ 2) 自检

def check_semantic(ed: pathlib.Path):
    print("=" * 60)
    print("[2a] Semantic Correspondence: DIFT 分数取最大 -> 预测答案")
    rows = jl(ed / "dift_sd21/raw_pp_outputs_2.jsonl")
    g = gold_map("Semantic_Correspondence")
    hit = n = 0
    margin_all = []
    for r in rows:
        sc = r.get("scores") or {}
        if not sc:
            continue
        pred = max(sc, key=sc.get)
        vals = sorted(sc.values(), reverse=True)
        margin_all.append(vals[0] - vals[1])
        gold = g.get(r["idx"])
        if gold is None:
            continue
        hit += int(pred == gold); n += 1
    print(f"  一致 {hit}/{n} = {hit/max(n,1):.1%}   平均 top1-top2 间距 {np.mean(margin_all):.4f}")
    return hit, n


def check_viscorr(ed: pathlib.Path):
    print("=" * 60)
    print("[2b] Visual Correspondence: LoFTR 最近匹配点 -> 最近候选点 -> 预测答案")
    rows = jl(ed / "loftr_outdoor_768/correspondences_val.jsonl")
    ann = jl(ed / "annotations/Visual_Correspondence/"
                 "Visual_Correspondence_val_annotations.jsonl")
    by_idx: dict[str, dict] = {}
    for a in ann:
        by_idx.setdefault(a["idx"], {})[a["image_field"]] = a
    g = gold_map("Visual_Correspondence")

    hit = n = 0
    dists = []
    for r in rows:
        idx = r["idx"]
        a = by_idx.get(idx)
        if not a or "image_1" not in a or "image_2" not in a:
            continue
        ref = a["image_1"]["pixel_coords"][0]
        ref_px = np.array([ref["x"], ref["y"]], dtype=float)
        cands = a["image_2"]["pixel_coords"]
        if len(cands) < 4:
            continue
        k0 = np.asarray(r["kpts0"], dtype=float)
        k1 = np.asarray(r["kpts1"], dtype=float)
        if len(k0) == 0:
            continue
        j = int(np.argmin(np.linalg.norm(k0 - ref_px, axis=1)))
        p = k1[j]
        cd = np.array([[c["x"], c["y"]] for c in cands], dtype=float)
        k = int(np.argmin(np.linalg.norm(cd - p, axis=1)))
        pred = cands[k]["label"].strip().upper()
        dists.append(float(np.min(np.linalg.norm(cd - p, axis=1))))
        gold = g.get(idx)
        if gold is None:
            continue
        hit += int(pred == gold); n += 1
    print(f"  一致 {hit}/{n} = {hit/max(n,1):.1%}   预测点到最近候选的中位距离 {np.median(dists):.1f}px")
    return hit, n


def check_objloc(ed: pathlib.Path):
    print("=" * 60)
    print("[2c] Object Localization: LLMDet 检测框与 A/B 候选框 IoU 比较")
    rows = jl(ed / "llmdet_tiny/detections.jsonl")
    ann = jl(ed / "annotations/Object_Localization/"
                 "Object_Localization_val_annotations.jsonl")
    by_idx = {a["idx"]: a for a in ann}
    g = gold_map("Object_Localization")

    hit = n = skip = 0
    ious = {"A": [], "B": []}
    for r in rows:
        idx = r["idx"]
        dets = r.get("detections") or []
        a = by_idx.get(idx)
        if not dets or not a:
            skip += 1
            continue
        boxes = {b["label"]: b["bbox_pixels"] for b in a.get("boxes", [])}
        if "A" not in boxes or "B" not in boxes:
            skip += 1
            continue
        # 取置信度最高的检测框（LLMDet 已按题目对象短语查询）
        best = max(dets, key=lambda d: d.get("confidence", 0))
        bb = best["bbox_pixels"]
        ia, ib = iou(bb, boxes["A"]), iou(bb, boxes["B"])
        ious["A"].append(ia); ious["B"].append(ib)
        if abs(ia - ib) < 1e-6:
            continue
        pred = "A" if ia > ib else "B"
        gold = g.get(idx)
        if gold is None:
            continue
        hit += int(pred == gold); n += 1
    print(f"  一致 {hit}/{n} = {hit/max(n,1):.1%}  (跳过 {skip} 条：空检测或缺框)")
    print(f"  IoU 均值：候选A {np.mean(ious['A']):.3f} / 候选B {np.mean(ious['B']):.3f}")
    return hit, n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-dir", required=True)
    args = ap.parse_args(argv)
    ed = pathlib.Path(args.expert_dir)
    if not ed.exists():
        raise SystemExit(f"目录不存在: {ed}")

    check_formats(ed)
    check_semantic(ed)
    check_viscorr(ed)
    check_objloc(ed)
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
