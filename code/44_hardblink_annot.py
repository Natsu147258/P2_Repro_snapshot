"""阶段5 最终版：HardBLINK（3/4/5 点）点坐标 + 字母提取。

关键发现（推翻前两版做法）：
    HardBLINK 的标记是**纯色程序化合成**的：
        红环  == 恰好 (255, 0, 0)      3 点图 120px = 3 x 40px
        标签框 == 恰好 (0, 0, 0)      3 点图 327px = 3 x ~109px
    自然照片里几乎不会出现这两种精确三元组，因此可以零阈值硬匹配。
    实测覆盖率：3/4/5 三个 split 各 124 张，**每张都正好检出 n 个环（372/372）**。
    前一版用「红色阈值 + 连通域」，受红色背景干扰，最差一张只检出 1/3 个环；
    再前一版用「全图扫白色字形」，在 336×336 缩图上被自然高光淹没。

流程：
    1. 纯红连通域 -> 环心（= 点坐标）
    2. 纯黑连通域 -> 候选标签框（尺寸/实心度筛掉纯黑背景）
    3. 每个环配「正上方最近的框」
    4. 框内白色像素 -> 紧致位图 -> 16x16 -> 聚类
    5. 人工读一次 montage 定 簇->字母 映射（3 个 split 各一次），带 map 重跑即产出标注

产出：
    data/derived/points/hardblink/{clusters,centers,map}_hb{n}.*
    data/derived/points/annotations_hardblink{n}.json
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
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ext = import_module("30_extract_points")
HB_DIR = ROOT / "data" / "hardblink"
OUT_DIR = ROOT / "data" / "derived" / "points"
HB_OUT = OUT_DIR / "hardblink"

RED = np.array([255, 0, 0], dtype=np.uint8)
BLACK = np.array([0, 0, 0], dtype=np.uint8)
SIZE = 16


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(__import__("io").BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(__import__("io").BytesIO(cell)).convert("RGB")


def comps(mask: np.ndarray, lo: int, hi: int):
    lab, n = ext.component_label(mask)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if lo <= len(xs) <= hi:
            out.append({"cx": int(xs.mean()), "cy": int(ys.mean()), "n": len(xs),
                        "x0": int(xs.min()), "y0": int(ys.min()),
                        "x1": int(xs.max()), "y1": int(ys.max())})
    return out


def square_boxes(a: np.ndarray):
    bm = (a == BLACK).all(-1)
    out = []
    for b in comps(bm, 55, 420):
        bw, bh = b["x1"] - b["x0"] + 1, b["y1"] - b["y0"] + 1
        if not (8 <= bw <= 26 and 8 <= bh <= 26):
            continue
        if abs(bw - bh) > 6:
            continue
        if b["n"] / (bw * bh) < 0.5:      # 要接近实心（字形会挖掉一部分）
            continue
        out.append(b)
    return out


def glyph_vec(a: np.ndarray, box) -> np.ndarray | None:
    gray = a.mean(axis=2)
    x0, x1 = box["x0"], box["x1"] + 1
    y0, y1 = box["y0"], box["y1"] + 1
    inside = gray[y0:y1, x0:x1]
    m = inside > 165
    ys, xs = np.nonzero(m)
    if len(xs) < 4 or len(xs) > 150:
        return None
    g = Image.fromarray((m[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
    g = g.resize((SIZE, SIZE), Image.LANCZOS)
    return (np.asarray(g, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)


def _match(rings, boxes, used, max_dx, dy_lo, dy_hi):
    """全局按距离贪心配对（不是按环顺序）。

    按环顺序贪心会出现"前一个环抢走了隔壁环的标签框"，导致同一字母出现两次、
    另一个字母丢失（实测 5 点图最多少 2 个点）。改成先把所有 (环,框,距离) 排序，
    距离近的先定，冲突自然减少。
    """
    cand = []
    for ri, r in enumerate(rings):
        for bi, b in enumerate(boxes):
            if bi in used:
                continue
            dx = abs(b["cx"] - r["cx"])
            dy = r["cy"] - b["cy"]
            if dx > max_dx or not (dy_lo <= dy <= dy_hi):
                continue
            cand.append((dx * 2 + abs(dy), ri, bi))
    cand.sort()
    pairs, done_r = [], set()
    for _d, ri, bi in cand:
        if ri in done_r or bi in used:
            continue
        done_r.add(ri)
        used.add(bi)
        pairs.append((rings[ri], bi))
    return pairs


def detect(im: Image.Image, wide: bool = True):
    """返回 [(x, y, vec)]，每个环配最近的标签框。

    主窗口：框在环正上方 3–30px、水平 ±18px（绝大多数点都能命中）。
    兜底窗口：放宽到 ±30px / 上方 2–46px，再不行才试环下方（少数标注在下方）。
    """
    a = np.asarray(im)
    rings = comps((a == RED).all(-1), 15, 240)
    boxes = square_boxes(a)
    used: set[int] = set()

    pairs = _match(rings, boxes, used, 18, 3, 30)
    matched = {id(r) for r, _ in pairs}
    if wide:
        rest = [r for r in rings if id(r) not in matched]
        pairs += _match(rest, boxes, used, 30, 2, 46)
        matched = {id(r) for r, _ in pairs}
        rest = [r for r in rings if id(r) not in matched]
        pairs += _match(rest, boxes, used, 22, -34, -2)

    out = []
    for r, bi in pairs:
        v = glyph_vec(a, boxes[bi])
        if v is None:
            continue
        out.append((r["cx"], r["cy"], v))
    return out


def iou(x, y) -> float:
    u = float(((x + y) > 0).sum())
    return float((x * y).sum()) / u if u else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="3,4,5")
    ap.add_argument("--thr", type=float, default=0.55)
    ap.add_argument("--letter-map", default="")
    args = ap.parse_args()
    HB_OUT.mkdir(parents=True, exist_ok=True)

    for n in [int(x) for x in args.splits.split(",")]:
        df = pd.read_parquet(HB_DIR / "data" / f"blink{n}.parquet")
        print(f"\n=== blink{n}points : {len(df)} 张 ===")
        per_img, vecs = [], []
        for i in range(len(df)):
            det = detect(to_pil(df.iloc[i]["image"]))
            per_img.append((int(df.iloc[i]["question_id"]), det))
            vecs.extend([d[2] for d in det])
        ok_full = sum(1 for _, d in per_img if len(d) == n)
        print(f"  点 {len(vecs)} 个，每图点数正确的 {ok_full}/{len(per_img)}")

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
        print(f"  -> {len(centers)} 簇，大小 {sizes}")

        cell, cols = 26, 16
        canvas = Image.new("RGB", (cols * cell + 58, len(centers) * cell), (20, 20, 20))
        dr = ImageDraw.Draw(canvas)
        for ci in range(len(centers)):
            dr.text((6, ci * cell + 8), f"c{ci}", fill=(255, 255, 0))
            shown = 0
            for j, a_ in enumerate(assign):
                if a_ != ci or shown >= cols:
                    continue
                canvas.paste(Image.fromarray((vecs[j] * 255).astype(np.uint8)).convert("RGB"),
                             (58 + shown * cell, ci * cell))
                shown += 1
        mp = HB_OUT / f"clusters_hb{n}.png"
        canvas.save(mp)
        np.savez(HB_OUT / f"centers_hb{n}.npz", centers=np.stack(centers))
        print(f"  montage -> {mp}")

        mpath = HB_OUT / f"map_hb{n}.json"
        raw = args.letter_map
        if not raw and mpath.exists():
            raw = json.loads(mpath.read_text())["map"]
        mp_map = {}
        if raw:
            mp_map = ({int(kv.split("=")[0].strip().lstrip("c")): kv.split("=")[1].strip()
                       for kv in raw.split(",") if "=" in kv}
                      if isinstance(raw, str) else {int(k): v for k, v in raw.items()})
            mpath.write_text(json.dumps({"map": mp_map}))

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
            print(f"  点数正确 {len(out) - len(bad)}/{len(out)}  字母计数 {counts}")
            if bad:
                print(f"  异常 {len(bad)} 例: {bad[:5]}")
            vis = OUT_DIR / f"verify_hb{n}"
            vis.mkdir(exist_ok=True)
            for idx, items in list(out.items())[:6]:
                qid = int(idx.rsplit("_", 1)[1])
                im = to_pil(df[df["question_id"] == qid].iloc[0]["image"]).copy()
                d2 = ImageDraw.Draw(im)
                for it in items:
                    d2.ellipse([it["x"] - 8, it["y"] - 8, it["x"] + 8, it["y"] + 8],
                               outline=(0, 255, 0), width=2)
                    d2.text((it["x"] + 9, it["y"] - 5), it["label"], fill=(0, 255, 0))
                im.save(vis / f"hb{n}_{qid}.png")
            print(f"  抽检图 -> {vis}")
        else:
            print("  仅出 montage；下一步带 --letter-map 重跑")
    return 0


if __name__ == "__main__":
    sys.exit(main())
