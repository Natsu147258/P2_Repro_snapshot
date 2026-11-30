"""阶段5：为 HardBLINK（3/4/5 点）提取点坐标 + 字母（v2 环锚定法）。

背景（为什么换方法）：
  BLINK 原图用「黑底白字标签」做锚点很稳，但 HardBLINK 的图被缩到 336×336，
  全图扫亮连通域会被自然高光淹没（124 张里每张只有 1 个字形能过筛）。
  反过来，这批图上的红环是高饱和纯红，在 336 尺寸下极稳（实测 3/3 命中）。
  所以改成：红环为锚 -> 取正上方窗口 -> 紧致字形位图 -> 聚类定字母。
  「窗口里没有字形」正好用来过滤误检的红弧（sheet 里 tile2 那种）。

两步：
  1) 首次运行：聚类 + 出 montage，人工读字母后写 --letter-map "c0=A,c1=B,c2=C"
  2) 带 map 重跑：产出最终标注

产出：
  data/derived/points/hardblink/clusters_hb{n}.png / centers_hb{n}.npz / map_hb{n}.json
  data/derived/points/annotations_hardblink{n}.json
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
lab = import_module("31_label_clusters")

HB_DIR = ROOT / "data" / "hardblink"
OUT_DIR = ROOT / "data" / "derived" / "points"
HB_OUT = OUT_DIR / "hardblink"

CROP_W, CROP_H, UP = 30, 28, 4   # 窗口：环上方 4~32px
SIZE = 16                        # 归一化字形尺寸


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def glyph_of(crop: Image.Image):
    """窗口内取白色字形，返回紧致位图或 None。"""
    gray = np.asarray(crop.convert("RGB")).astype(np.float32).mean(axis=2)
    bright = gray > 170
    labmap, n = ext.component_label(bright)
    best, bb = 0, None
    for i in range(1, n):
        ys, xs = np.nonzero(labmap == i)
        if len(xs) < 5 or len(xs) > 120:
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if not (2 <= bw <= 14 and 4 <= bh <= 16):
            continue
        pad = 2
        y0, y1 = max(0, ys.min() - pad), ys.max() + 1 + pad
        x0, x1 = max(0, xs.min() - pad), xs.max() + 1 + pad
        if (gray[y0:y1, x0:x1] < 70).mean() < 0.3:   # 必须是黑底
            continue
        if len(xs) > best:
            best, bb = len(xs), (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    g = Image.fromarray((bright[y0:y1, x0:x1] * 255).astype(np.uint8))
    g = g.resize((SIZE, SIZE), Image.LANCZOS)
    return (np.asarray(g, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)


def iou(a, b) -> float:
    inter = float((a * b).sum())
    union = float(((a + b) > 0).sum())
    return inter / union if union else 0.0


def detect_points(im: Image.Image):
    """返回 [(x, y, vec)]，已过滤掉没有标签的假环。"""
    a = np.asarray(im)
    out = []
    for r in ext.find_rings(a):
        cx, cy = int(r[0]), int(r[1])
        x0, y0 = max(0, cx - CROP_W // 2), max(0, cy - UP - CROP_H)
        crop = im.crop((x0, y0, x0 + CROP_W, y0 + CROP_H))
        v = glyph_of(crop)
        if v is None:
            continue
        out.append((cx, cy, v))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="3")
    ap.add_argument("--thr", type=float, default=0.62)
    ap.add_argument("--letter-map", default="")
    args = ap.parse_args()
    HB_OUT.mkdir(parents=True, exist_ok=True)

    for n in [int(x) for x in args.splits.split(",")]:
        df = pd.read_parquet(HB_DIR / "data" / f"blink{n}.parquet")
        print(f"\n=== blink{n}points : {len(df)} 张 ===")
        per_img, vecs = [], []
        for i in range(len(df)):
            im = to_pil(df.iloc[i]["image"])
            det = detect_points(im)
            per_img.append((int(df.iloc[i]["question_id"]), det))
            vecs.extend([d[2] for d in det])

        centers, assign = [], []
        for v in vecs:
            best, bi = -1.0, -1
            for j, c in enumerate(centers):
                s = iou(v, c)
                if s > best:
                    best, bi = s, j
            if best >= args.thr:
                assign.append(bi)
            else:
                centers.append(v)
                assign.append(len(centers) - 1)
        sizes = np.bincount(assign).tolist() if assign else []
        print(f"  点 {len(vecs)} 个 -> {len(centers)} 簇，大小 {sizes}")

        # montage
        cell, cols = 28, 14
        canvas = Image.new("RGB", (cols * cell + 60, len(centers) * cell), (24, 24, 24))
        dr = ImageDraw.Draw(canvas)
        for ci in range(len(centers)):
            dr.text((6, ci * cell + 10), f"c{ci}", fill=(255, 255, 0))
            shown = 0
            for j, a in enumerate(assign):
                if a != ci or shown >= cols:
                    continue
                canvas.paste(Image.fromarray((vecs[j] * 255).astype(np.uint8)).convert("RGB"),
                             (60 + shown * cell, ci * cell))
                shown += 1
        mp = HB_OUT / f"clusters_hb{n}.png"
        canvas.save(mp)
        np.savez(HB_OUT / f"centers_hb{n}.npz", centers=np.stack(centers))
        print(f"  montage -> {mp}")

        # 字母映射
        mpath = HB_OUT / f"map_hb{n}.json"
        raw = args.letter_map
        if not raw and mpath.exists():
            raw = json.loads(mpath.read_text())["map"]
        mp_map = {}
        if raw:
            if isinstance(raw, str):
                mp_map = {int(kv.split("=")[0].strip().lstrip("c")): kv.split("=")[1].strip()
                          for kv in raw.split(",") if "=" in kv}
            else:
                mp_map = {int(k): v for k, v in raw.items()}
            (mp_map and mpath.write_text(json.dumps({"map": mp_map})))

        out, counts, bad, pos = {}, {}, [], 0
        for qid, det in per_img:
            idx = f"val_hardblink{n}_{qid}"
            items, seen = [], set()
            for (x, y, _v) in det:
                ci = assign[pos]
                pos += 1
                if ci not in mp_map:
                    continue
                L = mp_map[ci]
                if L in seen:
                    continue
                seen.add(L)
                items.append({"label": L, "x": int(x), "y": int(y)})
            items.sort(key=lambda d: d["label"])
            out[idx] = items
            if len(items) != n:
                bad.append((idx, len(items)))
            for it in items:
                counts[it["label"]] = counts.get(it["label"], 0) + 1

        if mp_map:
            (OUT_DIR / f"annotations_hardblink{n}.json").write_text(
                json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  点数正确 {len(out) - len(bad)}/{len(out)}，字母计数 {counts}")
            if bad:
                print(f"  异常 {len(bad)} 例: {bad[:6]}")

            vis = OUT_DIR / f"verify_hb{n}"
            vis.mkdir(exist_ok=True)
            for idx, items in list(out.items())[:6]:
                if not items:
                    continue
                qid = int(idx.rsplit("_", 1)[1])
                im = to_pil(df[df["question_id"] == qid].iloc[0]["image"]).copy()
                d2 = ImageDraw.Draw(im)
                for it in items:
                    d2.ellipse([it["x"] - 9, it["y"] - 9, it["x"] + 9, it["y"] + 9],
                               outline=(0, 255, 0), width=2)
                    d2.text((it["x"] + 10, it["y"] - 5), it["label"], fill=(0, 255, 0))
                im.save(vis / f"hb{n}_{qid}.png")
            print(f"  抽检图 -> {vis}")
        else:
            print("  未提供字母映射，仅出 montage（下一步：--letter-map \"c0=..,c1=..\"）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
