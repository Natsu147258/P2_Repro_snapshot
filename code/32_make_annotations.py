"""阶段5前置 c：用已确认的字母模板批量生成标注。

读取 31_label_clusters.py 产出的 centers_{task}.npz + map_{task}.json，
对每张图检测红环、抠字形、按模板匹配分配字母，输出
    data/derived/points/annotations_{task}.json
格式与上游一致：{idx: [{"label": "A", "x": 218, "y": 338}, ...]}
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from importlib import import_module

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from blink_data import images, load_subset  # noqa: E402
from importlib import import_module as _imp  # noqa: E402

ext = _imp("30_extract_points")
lab = _imp("31_label_clusters")
OUT_DIR = ROOT / "data" / "derived" / "points"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Relative_Depth")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--expect", type=int, default=2)
    ap.add_argument("--img-index", type=int, default=0, help="点画在第几张图上")
    args = ap.parse_args()

    centers = np.load(OUT_DIR / f"centers_{args.task}.npz")["centers"]
    raw = json.loads((OUT_DIR / f"map_{args.task}.json").read_text())["map"]
    if isinstance(raw, str):                     # "c0=B,c1=A"
        raw = {kv.split("=")[0].strip(): kv.split("=")[1].strip()
               for kv in raw.split(",") if "=" in kv}
    letters, valid = [], set()
    for k in sorted(raw, key=lambda s: int(s[1:])):
        letters.append((int(k[1:]), raw[k]))
        valid.add(int(k[1:]))
    print(f"模板: {[(f'c{i}', L) for i, L in letters]}")

    df = load_subset(args.task)
    n = min(args.limit, len(df)) if args.limit else len(df)
    out, low, miss = {}, [], []
    counts = {}

    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        im = images(row)[args.img_index]
        a = np.asarray(im.convert("RGB"))
        items = []
        for (cx, cy, area) in ext.find_rings(a):
            gbox = ext.find_glyph(a, cx, cy)
            if gbox is None:
                continue
            v = lab.norm_crop(im, gbox)
            best, bi = -1.0, -1
            for j in range(len(centers)):
                s = lab.iou(v, centers[j])
                if s > best:
                    best, bi = s, j
            if bi not in valid:
                continue                          # 离群簇（裁坏的字形）直接丢
            L = dict(letters)[bi]
            items.append({"label": L, "x": cx, "y": cy, "iou": round(best, 3)})
            counts[L] = counts.get(L, 0) + 1
            if best < 0.55:
                low.append((idx, L, round(best, 3)))
        if args.expect and len(items) != args.expect:
            miss.append((idx, len(items)))
        items.sort(key=lambda d: d["label"])
        out[idx] = items

    (OUT_DIR / f"annotations_{args.task}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    good = sum(1 for v in out.values() if len(v) == args.expect) if args.expect else len(out)
    print(f"\n共 {len(out)} 张图，点数完全符合预期({args.expect})的：{good}")
    print(f"字母计数: {counts}")
    if low:
        print(f"低置信(<0.55) {len(low)} 个，例: {low[:5]}")
    if miss:
        print(f"点数异常 {len(miss)} 张，例: {miss[:5]}")
    print(f"-> {OUT_DIR / f'annotations_{args.task}.json'}")

    # 抽 6 张画可视化
    vis = OUT_DIR / "verify"
    vis.mkdir(exist_ok=True)
    for j, (idx, items) in enumerate(list(out.items())[:6]):
        row = df[df["idx"] == idx].iloc[0]
        im = images(row)[args.img_index].convert("RGB").copy()
        dr = ImageDraw.Draw(im)
        for it in items:
            dr.ellipse([it["x"] - 11, it["y"] - 11, it["x"] + 11, it["y"] + 11],
                       outline=(0, 255, 0), width=2)
            dr.text((it["x"] + 12, it["y"] - 6), it["label"], fill=(0, 255, 0))
        im.save(vis / f"{idx}.png")
    print(f"抽检图 -> {vis}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
