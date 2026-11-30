"""阶段5前置 d：以"黑底白字标签"为锚点提取点坐标（v2）。

v1（先找红环）在彩色背景上会失败：CD 光盘这类图里，红环和背景红色连成一片，
连通域尺寸超出阈值直接被过滤。实测 124 张里有 23 张漏检。

v2 改锚点：
    1. 全图扫"被黑框包围的小白色字形"（标签方块在自然图像里极少出现）
    2. 在该字形正下方窗口里找红色像素，取其质心作为点坐标
    3. 字形位图与已确认模板比对得到字母

产出：data/derived/points/annotations_{task}_v2.json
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

ext = import_module("30_extract_points")
lab = import_module("31_label_clusters")
OUT_DIR = ROOT / "data" / "derived" / "points"


def find_all_glyphs(img: np.ndarray):
    """全图找黑框包围的白色小字形，返回 [(bbox, vec)]。"""
    gray = img.mean(axis=2)
    bright = gray > 190
    dark = gray < 70
    labmap, n = ext.component_label(bright)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(labmap == i)
        c = len(xs)
        if c < 4 or c > 200:
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if bw < 3 or bh < 5 or bw > 22 or bh > 22:
            continue
        x0, x1 = xs.min(), xs.max() + 1
        y0, y1 = ys.min(), ys.max() + 1
        pad = 3
        ring = dark[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        if ring.size == 0 or ring.mean() < 0.35:
            continue
        # 字母形状的宽高比大致 0.45–1.5
        if not (0.35 <= bw / bh <= 1.6):
            continue
        out.append(((int(x0), int(y0), int(x1), int(y1)), (int((x0 + x1) / 2), int((y0 + y1) / 2))))
    return out


def ring_below(img: np.ndarray, gx: int, gy: int, img_h: int):
    """在字形下方找红环质心；返回 (x, y) 或 None。"""
    r = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    b = img[..., 2].astype(np.int16)
    red = (r > 130) & (g < 100) & (b < 100)
    y0, y1 = gy + 6, min(img_h, gy + 46)
    x0, x1 = max(0, gx - 26), min(img.shape[1], gx + 26)
    if y1 - y0 < 4:
        return None
    sub = red[y0:y1, x0:x1]
    if sub.sum() < 15:
        return None
    ys, xs = np.nonzero(sub)
    # 取离字形最近的红色块（避免抓到背景里更远的红色）
    cy_local = ys.mean()
    near = np.abs(ys - cy_local) < 12
    if near.sum() >= 12:
        ys, xs = ys[near], xs[near]
    return int(x0 + xs.mean()), int(y0 + ys.mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Relative_Depth")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--expect", type=int, default=2)
    ap.add_argument("--img-index", type=int, default=0)
    args = ap.parse_args()

    centers = np.load(OUT_DIR / f"centers_{args.task}.npz")["centers"]
    raw = json.loads((OUT_DIR / f"map_{args.task}.json").read_text())["map"]
    if isinstance(raw, str):
        raw = {kv.split("=")[0].strip(): kv.split("=")[1].strip()
               for kv in raw.split(",") if "=" in kv}
    valid = {int(k[1:]) for k in raw}

    df = load_subset(args.task)
    n = min(args.limit, len(df)) if args.limit else len(df)
    out, bad = {}, []
    counts = {}

    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        im = images(row)[args.img_index]
        a = np.asarray(im.convert("RGB"))
        items, seen = [], set()
        for bbox, (gx, gy) in find_all_glyphs(a):
            v = lab.norm_crop(im, bbox)
            best, bi = -1.0, -1
            for j in range(len(centers)):
                s = lab.iou(v, centers[j])
                if s > best:
                    best, bi = s, j
            if bi not in valid or best < 0.5:
                continue
            L = raw[f"c{bi}"]
            if L in seen:
                continue
            pt = ring_below(a, gx, gy, a.shape[0])
            if pt is None:
                continue
            seen.add(L)
            items.append({"label": L, "x": pt[0], "y": pt[1], "iou": round(best, 3)})
            counts[L] = counts.get(L, 0) + 1
        items.sort(key=lambda d: d["label"])
        out[idx] = items
        if len(items) != args.expect:
            bad.append((idx, len(items)))

    (OUT_DIR / f"annotations_{args.task}_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    good = sum(1 for v in out.values() if len(v) == args.expect)
    print(f"共 {len(out)} 张，点数符合预期：{good} ({good/len(out):.1%})")
    print(f"字母计数: {counts}")
    if bad:
        print(f"异常 {len(bad)} 张，例: {bad[:6]}")

    vis = OUT_DIR / "verify_v2"
    vis.mkdir(exist_ok=True)
    for idx, items in list(out.items())[:8]:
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
