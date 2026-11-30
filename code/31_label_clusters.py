"""阶段5前置 b：把检测到的标签方块裁剪、归一化、聚类，输出每簇的代表图。

为什么聚类而不是直接 OCR：
    没装 OCR，也不想去猜 BLINK 用的是哪个字体。同一个任务的标记字母只有
    A–E 五种，位图高度一致 —— 直接按像素相似度聚成 5 簇，出一张 montage
    让人眼确认，再把「簇 -> 字母」的映射写进配置即可，准确率接近 100%。

产出：
    data/derived/points/{task}_labels.json   {idx: [{label, x, y}]}  （暂用簇号占位）
    data/derived/points/clusters_{task}.png  每簇一个代表图
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from blink_data import images, load_subset  # noqa: E402
from importlib import import_module  # noqa: E402

ext = import_module("30_extract_points")
OUT_DIR = ROOT / "data" / "derived" / "points"


def norm_crop(im: Image.Image, box, size: int = 16) -> np.ndarray:
    """box 已经是字形紧致 bbox，直接缩放即可（保留少量内边距避免过紧）。"""
    x0, y0, x1, y1 = box
    p = 1
    box = (x0 - p, y0 - p, x1 + p, y1 + p)
    glyph = im.crop(box).convert("L").resize((size, size), Image.LANCZOS)
    return (np.asarray(glyph, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a > 0.5, b > 0.5).sum()
    union = np.logical_or(a > 0.5, b > 0.5).sum()
    return float(inter / union) if union else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Relative_Depth")
    ap.add_argument("--limit", type=int, default=0, help="0=全量")
    ap.add_argument("--expect", type=int, default=2, help="每图预期的点数，0=不限")
    ap.add_argument("--thr", type=float, default=0.55, help="聚类 IoU 阈值")
    ap.add_argument("--letter-map", default="", help='人工映射，如 "c0=B,c1=A"')
    args = ap.parse_args()

    df = load_subset(args.task)
    n = min(args.limit, len(df)) if args.limit else len(df)

    samples = []   # (idx, [(x,y,vec,box), ...])
    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        im = images(row)[0]
        a = np.asarray(im.convert("RGB"))
        rings = ext.find_rings(a)
        kept = []
        for (cx, cy, area) in rings:
            box = ext.find_glyph(a, cx, cy)
            if box is None:
                continue          # 找不到字形的环一律判为误检
            kept.append((cx, cy, norm_crop(im, box), box))
        if args.expect and len(kept) > args.expect:
            kept = kept[:args.expect]
        samples.append((idx, kept))
        if (i + 1) % 20 == 0:
            print(f"  已处理 {i+1}/{n}", flush=True)

    vecs = [v for _, k in samples for (_, _, v, _) in k]
    print(f"共 {len(vecs)} 个标签样本，开始聚类（阈值 {args.thr}）")

    centers, members = [], []
    for v in vecs:
        best, bi = -1.0, -1
        for j, c in enumerate(centers):
            s = iou(v, c)
            if s > best:
                best, bi = s, j
        if best >= args.thr:
            members[bi].append(v)
            centers[bi] = (np.mean(members[bi], axis=0) > 0.5).astype(np.float32)
        else:
            centers.append(v)
            members.append([v])

    order = np.argsort([-len(m) for m in members])
    print(f"聚成 {len(centers)} 簇")
    for rank, j in enumerate(order):
        print(f"  簇{rank}: {len(members[j])} 个")

    # montage：每簇 1 个代表 + 数量
    cell, pad = 64, 10
    W = cell * len(order) + pad * (len(order) + 1)
    canvas = Image.new("RGB", (W, cell + 40), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for rank, j in enumerate(order):
        rep = (members[j][0] * 255).astype(np.uint8)
        img = Image.fromarray(rep).resize((cell, cell), Image.NEAREST).convert("RGB")
        x = pad + rank * (cell + pad)
        canvas.paste(img, (x, pad))
        dr.text((x + 4, pad + cell + 6), f"c{rank}:{len(members[j])}", fill=(0, 0, 0))
    out_png = OUT_DIR / f"clusters_{args.task}.png"
    canvas.save(out_png)
    print(f"montage -> {out_png}")

    # 暂存：用簇号占位，人工确认后再映射成字母
    assign = {}
    for idx, kept in samples:
        items = []
        for (cx, cy, v, box) in kept:
            best, bi = -1.0, -1
            for j, c in enumerate(centers):
                s = iou(v, c)
                if s > best:
                    best, bi = s, j
            rank = int(np.where(order == bi)[0][0])
            items.append({"cluster": f"c{rank}", "x": cx, "y": cy, "iou": round(best, 3)})
        assign[idx] = items
    # 保存簇中心 + 人工给定的 簇->字母 映射，供后续批量标注复用
    np.savez(OUT_DIR / f"centers_{args.task}.npz",
             centers=np.stack([centers[j] for j in order]))
    (OUT_DIR / f"map_{args.task}.json").write_text(
        json.dumps({"map": args.letter_map}, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / f"{args.task}_labels.json").write_text(
        json.dumps(assign, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"labels -> {OUT_DIR / f'{args.task}_labels.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
