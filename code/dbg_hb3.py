"""诊断3：利用「纯色合成」做精确检测。

实测 HardBLINK 的标记是程序化贴上去的纯色：
    红环 = 恰好 (255,0,0)，一张 3 点图 120px = 3 x 40px
    标签框 = 恰好 (0,0,0)，一张 3 点图 327px = 3 x ~109px
自然图像里几乎不可能出现这两种精确值，所以可以零阈值硬匹配。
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

RED = np.array([255, 0, 0], dtype=np.uint8)
BLACK = np.array([0, 0, 0], dtype=np.uint8)


def comps(mask, lo, hi):
    lab, n = ext.component_label(mask)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if lo <= len(xs) <= hi:
            out.append((int(xs.mean()), int(ys.mean()), len(xs),
                        int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    return out


for split in (3, 4, 5):
    df = pd.read_parquet(ROOT / "data" / "hardblink" / "data" / f"blink{split}.parquet")
    hist, redcnt, blkcnt = {}, [], []
    for i in range(len(df)):
        a = np.asarray(m42.to_pil(df.iloc[i]["image"]))
        rm = (a == RED).all(-1)
        bm = (a == BLACK).all(-1)
        rings = comps(rm, 15, 200)
        boxes = comps(bm, 60, 400)
        hist[(len(rings), len(boxes))] = hist.get((len(rings), len(boxes)), 0) + 1
        redcnt.append(int(rm.sum()))
        blkcnt.append(int(bm.sum()))
    print(f"=== blink{split} : {len(df)} 张 ===")
    print("  (环数, 方块数) 分布:", dict(sorted(hist.items(), key=lambda kv: -kv[1])[:6]))
    print(f"  红色像素 min/median/max = {min(redcnt)}/{int(np.median(redcnt))}/{max(redcnt)}")
    print(f"  黑色像素 min/median/max = {min(blkcnt)}/{int(np.median(blkcnt))}/{max(blkcnt)}")
