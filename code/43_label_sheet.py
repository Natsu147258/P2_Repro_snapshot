"""生成 HardBLINK 标签裁剪联络表（供人工读字母建模板）。

思路：
  1. 红环检测在这些 336×336 图上极其可靠（实测 3/3 命中）
  2. 标签方块固定在环的正上方 ~4–26px
  3. 裁出该窗口、放大 5 倍、编号拼图 -> 人眼读字母
  4. 读到字母后写 templates_letters.npz，其余图用 IoU 模板匹配

产出：
  data/derived/points/hardblink/sheet_hb{n}.png
  data/derived/points/hardblink/sheet_hb{n}.json  (每个 tile 的 idx/ring 坐标)
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
from importlib import import_module

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ext = import_module("30_extract_points")

HB_DIR = ROOT / "data" / "hardblink"
OUT = ROOT / "data" / "derived" / "points" / "hardblink"

COLS, SCALE = 8, 5
CROP_W, CROP_H = 30, 28      # 环上方的窗口（宽 x 高）
UP = 4                       # 窗口上边界相对环心的偏移


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def glyph_bitmap(crop: Image.Image):
    """从窗口里取白色字形，返回紧致裁切的布尔位图（未缩放）。"""
    a = np.asarray(crop.convert("RGB")).astype(np.float32)
    gray = a.mean(axis=2)
    bright = gray > 170
    # 窗口中心是标签方块，取最亮的那一小块
    lab, n = ext.component_label(bright)
    best, bb = 0, None
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 5 or len(xs) > 120:
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if not (2 <= bw <= 14 and 4 <= bh <= 16):
            continue
        # 要求被暗像素包围（标签方块是黑底）
        pad = 2
        y0, y1 = max(0, ys.min() - pad), ys.max() + 1 + pad
        x0, x1 = max(0, xs.min() - pad), xs.max() + 1 + pad
        dk = (gray[y0:y1, x0:x1] < 70).mean()
        if dk < 0.3:
            continue
        if len(xs) > best:
            best, bb = len(xs), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    return bright[y0:y1, x0:x1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--n-img", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(HB_DIR / "data" / f"blink{args.split}.parquet")
    tiles, metas = [], []
    for i in range(min(args.n_img, len(df))):
        im = to_pil(df.iloc[i]["image"])
        a = np.asarray(im)
        rings = sorted([(r[0], r[1]) for r in ext.find_rings(a)], key=lambda p: (p[1], p[0]))
        for j, (cx, cy) in enumerate(rings):
            x0 = max(0, cx - CROP_W // 2)
            y0 = max(0, cy - UP - CROP_H)
            crop = im.crop((x0, y0, x0 + CROP_W, y0 + CROP_H))
            bm = glyph_bitmap(crop)
            tiles.append((crop, bm))
            metas.append({"qid": int(df.iloc[i]["question_id"]), "ring": j,
                          "x": int(cx), "y": int(cy), "ok": bm is not None})

    cw, ch = CROP_W * SCALE, CROP_H * SCALE + 16
    rows = (len(tiles) + COLS - 1) // COLS
    canvas = Image.new("RGB", (COLS * cw, rows * ch), (30, 30, 30))
    dr = ImageDraw.Draw(canvas)
    for t, (crop, bm) in enumerate(tiles):
        cx, cy = (t % COLS) * cw, (t // COLS) * ch
        canvas.paste(crop.resize((CROP_W * SCALE, CROP_H * SCALE), Image.NEAREST),
                     (cx, cy + 16))
        dr.text((cx + 3, cy + 3), f"{t}", fill=(255, 255, 0))
    path = OUT / f"sheet_hb{args.split}.png"
    canvas.save(path)
    (OUT / f"sheet_hb{args.split}.json").write_text(json.dumps(metas, indent=0))
    print(f"tiles={len(tiles)} 缺字形={sum(1 for m in metas if not m['ok'])} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
