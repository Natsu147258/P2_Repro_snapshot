"""147_p2_ceiling.py — 量化"两种表示"在 HardBLINK 深度题上的信息上限。

用途：Table 3 归因（docs/REPORT.md §8.4.0、§8.6）。
结论口径：同一份深度场，像素级采样 vs P² 10x10 区间，哪个能判出"哪一点离相机最近"。

输出三段：
  1. 像素级采样（彩色深度图 / 归一化深度场）argmax 与 gold 的一致率
  2. P² 区间三种排序规则（max / min / mid）的准确率
  3. 三点区间"严格可判"（某点下界 > 其余两点上界）的样本占比

gold 取自 parquet 的 answer 字段（已验证与 tokens jsonl 的 gold 逐条一致），
因此本脚本不依赖任何跑批结果，可独立重跑。

用法：
  P2_LOCAL_EXPERTS=1 ./vs_env/Scripts/python.exe code/147_p2_ceiling.py --points 3
  P2_LOCAL_EXPERTS=1 ./vs_env/Scripts/python.exe code/147_p2_ceiling.py --points 4
  P2_LOCAL_EXPERTS=1 ./vs_env/Scripts/python.exe code/147_p2_ceiling.py --points 5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "upstream" / "VisualSketchpad-main" / "tasks"
SCRATCH = ROOT / "_scratch"


def parse_patches(txt: str) -> list[tuple[int, int, int, float, float]]:
    """P² 深度文本 -> [(p, cx, cy, rmin, rmax)]。"""
    return [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5)))
        for m in re.finditer(
            r"- p: (\d+)\s+c: \[(\d+), (\d+)\]\s+r: \[([-\d.]+), ([-\d.]+)\]", txt
        )
    ]


def load_points(k: int) -> dict[int, list[tuple[str, int, int, str]]]:
    """从 P² 任务目录的 request.json 取 (label, x, y, sample_dir)。"""
    task_dir = TASKS / f"blink_hard{k}_p2" / "processed"
    out: dict[int, list[tuple[str, int, int, str]]] = {}
    for d in sorted(glob.glob(str(task_dir / "val_*"))):
        q = int(re.search(r"_(\d+)$", d).group(1))
        req = json.load(open(os.path.join(d, "request.json"), encoding="utf-8"))
        body = [s for s in req["query"].split("<perceptionprogram>") if "point-detection" in s][-1]
        out[q] = [
            (m.group(3), int(m.group(1)), int(m.group(2)), d)
            for m in re.finditer(r'- c: \((\d+), (\d+)\)\s+b: "([A-E])"', body)
        ]
    return out


def load_gold(k: int) -> dict[int, str]:
    """gold 直接取任务 request.json 的 answer（构造时原样来自 parquet，已校验一致）。

    不读 parquet / 不读跑批结果，脚本因此可独立重跑；vs_env 也不需要 pyarrow。
    """
    task_dir = TASKS / f"blink_hard{k}" / "processed"
    gold = {}
    for d in sorted(glob.glob(str(task_dir / "val_*"))):
        q = int(re.search(r"_(\d+)$", d).group(1))
        req = json.load(open(os.path.join(d, "request.json"), encoding="utf-8"))
        m = re.search(r"([A-E])", str(req.get("answer")))
        if m:
            gold[q] = m.group(1)
    return gold


def build_depth_texts(k: int, points: dict) -> dict[int, str]:
    """缓存缺失时现场生成 P² 深度文本（CPU 上约 50s / 115 条）。"""
    cache = SCRATCH / f"p2_depth_texts_h{k}.json"
    legacy = SCRATCH / "p2_depth_texts.json"
    if cache.exists():
        return {int(a): b for a, b in json.load(open(cache, encoding="utf-8")).items()}
    if k == 3 and legacy.exists():
        return {int(a): b for a, b in json.load(open(legacy, encoding="utf-8")).items()}

    sys.path.insert(0, str(TASKS.parent / "agent"))
    from p2_local_experts import LocalDepthClient

    client = LocalDepthClient()
    texts = {}
    for i, (q, ps) in enumerate(sorted(points.items())):
        texts[q] = client.predict_p2(os.path.join(ps[0][3], "image.png"))
        if i % 25 == 0:
            print(f"  ... {i}/{len(points)}", flush=True)
    SCRATCH.mkdir(exist_ok=True)
    json.dump({str(a): b for a, b in texts.items()}, open(cache, "w", encoding="utf-8"),
              ensure_ascii=False)
    return texts


def pixel_ceiling(points: dict, gold: dict) -> tuple[int, int]:
    """像素级采样：三点在归一化深度场上的 argmax 是否等于 gold。"""
    import torch
    from PIL import Image

    sys.path.insert(0, str(TASKS.parent / "agent"))
    from p2_local_experts import LocalDepthClient

    c = LocalDepthClient()
    c._load()
    ok = n = 0
    for q, ps in sorted(points.items()):
        im = Image.open(os.path.join(ps[0][3], "image.png")).convert("RGB")
        w, h = im.size
        inp = c._proc(images=im, return_tensors="pt").to(c._dev)
        with torch.inference_mode():
            out = c._model(**inp).predicted_depth
        dep = torch.nn.functional.interpolate(
            out.unsqueeze(1), (h, w), mode="bilinear", align_corners=False)[0, 0]
        dep = ((dep - dep.min()) / (dep.max() - dep.min() + 1e-8)).cpu().numpy()
        vals = {}
        for lab, x, y, _ in ps[: len(ps)]:
            px = min(round(x * w / 1000), w - 1)
            py = min(round(y * h / 1000), h - 1)
            vals[lab] = float(dep[py, px])
        if q in gold:
            n += 1
            ok += (max(vals, key=vals.get) == gold[q])
    return ok, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=3, choices=(3, 4, 5))
    args = ap.parse_args()
    k = args.points

    points = load_points(k)
    gold = load_gold(k)
    texts = build_depth_texts(k, points)

    rules = {
        "上限 max(r)": lambda R, L: R[L][1],
        "下限 min(r)": lambda R, L: R[L][0],
        "中点 mid": lambda R, L: (R[L][0] + R[L][1]) / 2,
    }
    hits = {name: 0 for name in rules}
    n_int = strict = strict_ok = 0
    for q in sorted(points):
        ps = parse_patches(texts[q])
        if len(ps) != 100:          # 上游网格在边界少一格的条目，不参与区间统计
            continue
        rng = {}
        for lab, x, y, _ in points[q]:
            best = min(ps, key=lambda t: (t[1] - x) ** 2 + (t[2] - y) ** 2)
            rng[lab] = (best[3], best[4])
        if q not in gold:
            continue
        n_int += 1
        labs = list(rng)
        for name, fn in rules.items():
            hits[name] += (max(labs, key=lambda L: fn(rng, L)) == gold[q])
        near = max(labs, key=lambda L: rng[L][1])
        if all(rng[near][0] > rng[o][1] for o in labs if o != near):
            strict += 1
            strict_ok += (near == gold[q])

    print(f"=== HardBLINK-{k} · P² 10x10 区间（n={n_int}）===")
    for name in rules:
        print("  %-12s acc=%5.1f%% (%d/%d)" % (name, 100 * hits[name] / n_int, hits[name], n_int))
    print("  严格可判(某点下界>其余上界): %d/%d = %.1f%%"
          % (strict, n_int, 100 * strict / n_int))
    print("    其中 argmax==gold: %d (%.1f%%)"
          % (strict_ok, 100 * strict_ok / strict if strict else 0))
    print("  区间重叠/不可判: %d (%.1f%%)"
          % (n_int - strict, 100 * (n_int - strict) / n_int))

    ok, n = pixel_ceiling(points, gold)
    print(f"=== HardBLINK-{k} · 像素级采样（n={n}）===")
    print("  argmax==gold: %d/%d = %.1f%%" % (ok, n, 100 * ok / n))


if __name__ == "__main__":
    main()
