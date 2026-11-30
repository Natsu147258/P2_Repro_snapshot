"""诊断2：改用「黑底标签方块」做锚点，看覆盖率。

方块在自然图像里是罕见的：10–24px、近正方、内部 ≥60% 极暗、且含 5–120 个白色字形像素。
红环只用来定位坐标（方块正下方 40px 内找红素质心）。
"""
import sys
import pathlib

ROOT = pathlib.Path("/root/autodl-tmp/p2")
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd
from importlib import import_module

ext = import_module("30_extract_points")
m42 = import_module("42_extract_hardblink")


def find_dark_boxes(a: np.ndarray):
    gray = a.mean(axis=2)
    dark = gray < 60
    lab, n = ext.component_label(dark)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        c = len(xs)
        if c < 80 or c > 700:
            continue
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (9 <= bw <= 26 and 9 <= bh <= 26):
            continue
        if abs(bw - bh) > 6:
            continue
        fill = c / (bw * bh)
        if fill < 0.55:            # 方块要基本实心（含字形挖空）
            continue
        # 内部要有白色字形
        inside = gray[y0:y1 + 1, x0:x1 + 1]
        gly = (inside > 170).sum()
        if not (4 <= gly <= 120):
            continue
        out.append((x0, y0, x1, y1, c, round(fill, 2), int(gly)))
    return out


def ring_below_box(a: np.ndarray, box):
    x0, y0, x1, y1 = box[:4]
    gx = (x0 + x1) // 2
    r = a[..., 0].astype(np.int16)
    g = a[..., 1].astype(np.int16)
    b = a[..., 2].astype(np.int16)
    red = (r > 120) & (r - np.maximum(g, b) > 50)
    h, w = red.shape
    yy0, yy1 = min(h, y1 + 1), min(h, y1 + 46)
    xx0, xx1 = max(0, gx - 30), min(w, gx + 31)
    sub = red[yy0:yy1, xx0:xx1]
    if sub.sum() < 12:
        return None
    ys, xs = np.nonzero(sub)
    # 取离方块最近的红点簇
    ys_sorted = np.sort(ys)
    near = ys <= ys_sorted[min(len(ys_sorted) - 1, 40)] + 6
    ys2, xs2 = ys[near], xs[near]
    return int(xx0 + xs2.mean()), int(yy0 + ys2.mean())


split = int(sys.argv[1]) if len(sys.argv) > 1 else 3
df = pd.read_parquet(ROOT / "data" / "hardblink" / "data" / f"blink{split}.parquet")
full, hist = 0, {}
for i in range(len(df)):
    im = m42.to_pil(df.iloc[i]["image"])
    a = np.asarray(im)
    boxes = find_dark_boxes(a)
    pts = [ring_below_box(a, bx) for bx in boxes]
    pts = [p for p in pts if p is not None]
    hist[len(pts)] = hist.get(len(pts), 0) + 1
    if len(pts) == split:
        full += 1
print(f"方块为锚：{full}/{len(df)} = {full/len(df):.1%} 完整")
print("每图点数分布:", dict(sorted(hist.items())))
