"""诊断：HardBLINK 里字形提取失败的点长什么样。"""
import sys
import pathlib

ROOT = pathlib.Path("/root/autodl-tmp/p2")
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd
from importlib import import_module

ext = import_module("30_extract_points")
m42 = import_module("42_extract_hardblink")

SPLIT = int(sys.argv[1]) if len(sys.argv) > 1 else 3
N_SHOW = int(sys.argv[2]) if len(sys.argv) > 2 else 2

df = pd.read_parquet(ROOT / "data" / "hardblink" / "data" / f"blink{SPLIT}.parquet")
shown = 0
stat = {"imgs": 0, "rings": 0, "glyph_ok": 0, "imgs_full": 0}
for i in range(len(df)):
    im = m42.to_pil(df.iloc[i]["image"])
    a = np.asarray(im)
    rings = ext.find_rings(a)
    det = m42.detect_points(im)
    stat["imgs"] += 1
    stat["rings"] += len(rings)
    stat["glyph_ok"] += len(det)
    if len(det) == SPLIT:
        stat["imgs_full"] += 1

    if len(det) >= SPLIT or shown >= N_SHOW:
        continue
    shown += 1
    print(f"--- qid{i} rings={len(rings)} glyph_ok={len(det)} ---")
    for r in rings:
        cx, cy = int(r[0]), int(r[1])
        x0, y0 = max(0, cx - 15), max(0, cy - 32)
        crop = im.crop((x0, y0, x0 + 30, y0 + 28))
        v = m42.glyph_of(crop)
        tag = "OK" if v is not None else "NONE"
        print(f"  ring({cx},{cy}) glyph={tag}")
        if v is None:
            g = np.asarray(crop.convert("RGB")).mean(axis=2)
            for row in g[::2]:
                print("    " + "".join("#" if x > 170 else ("+" if x > 90 else ".") for x in row))

print(stat)
