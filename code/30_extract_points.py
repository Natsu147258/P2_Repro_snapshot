"""阶段5前置：从 BLINK 图像里提取带标签的标记点（红环 + 黑底字母）。

为什么需要：BLINK 从未发布点坐标，上游 P² 用的 *_annotations.jsonl 是作者自建、
未开源。四个任务（相对深度 / 视觉对应 / 目标定位 / 语义对应）都依赖"点在哪、
叫什么字母"，只能从图像里反推。

标记的固定结构（放大核对过）：
    黑底白字方块（字母 A/B/C…）
        红环白心（外径 ~14px @500px 图）

输出：
    data/derived/points/{task}.json   {idx: [{label, x, y}, ...]}
    data/derived/points/montage/*.png 可视化，供人工核对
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

OUT_DIR = ROOT / "data" / "derived" / "points"


def component_label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """两遍扫描的连通域标记（8 邻域）。不依赖 scipy。"""
    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            nb = []
            for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and lab[yy, xx]:
                    nb.append(lab[yy, xx])
            if nb:
                m = min(nb)
                lab[y, x] = m
                for n in nb:
                    union(m, n)
            else:
                parent.append(nxt)
                lab[y, x] = nxt
                nxt += 1
    for y in range(h):
        for x in range(w):
            if lab[y, x]:
                lab[y, x] = find(lab[y, x])
    return lab, nxt


def find_rings(img: np.ndarray) -> list[tuple[int, int, int]]:
    """找红环：R 高、G/B 低；要求有孔（中心不红），面积在合理区间。"""
    r = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    b = img[..., 2].astype(np.int16)
    red = (r > 140) & (g < 90) & (b < 90)
    lab, n = component_label(red)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 25 or len(xs) > 800:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (6 <= bw <= 26 and 6 <= bh <= 26):
            continue
        if abs(bw - bh) > max(4, 0.4 * max(bw, bh)):
            continue
        cx, cy = int(xs.mean()), int(ys.mean())
        # 必须有孔：中心 3x3 不能是红的
        c = red[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
        if c.mean() > 0.5:
            continue
        out.append((cx, cy, len(xs)))
    return out


def find_label_box(img: np.ndarray, cx: int, cy: int, max_up: int = 40):
    """在红环正上方找黑底方块，返回 (x0,y0,x1,y1)。"""
    h, w = img.shape[:2]
    gray = img.mean(axis=2)
    best = None
    for dy in range(10, max_up):
        y0 = cy - dy
        if y0 < 0:
            break
        for hh in (14, 16, 18, 20, 22, 24, 26):
            y1 = y0 + hh
            if y1 >= h or y1 > cy - 2:
                break
            for ww in (hh, hh + 2, hh + 4, hh - 2):
                for dx in range(-14, 15, 2):
                    x0 = cx + dx - ww // 2
                    x1 = x0 + ww
                    if x0 < 0 or x1 >= w:
                        continue
                    patch = gray[y0:y1, x0:x1]
                    dark = (patch < 60).mean()
                    if dark > 0.55:          # 方块主体是黑的
                        # 边框要整齐：四边都不是亮的
                        border = np.concatenate([patch[0], patch[-1],
                                                 patch[:, 0], patch[:, -1]])
                        if (border < 120).mean() > 0.75:
                            score = dark
                            if best is None or score > best[0]:
                                best = (score, x0, y0, x1, y1)
    if best is None:
        return None
    return best[1:]


def find_glyph(img: np.ndarray, cx: int, cy: int,
               up=(4, 44), side: int = 26):
    """在红环上方找"黑框包围的白色字形"，返回字形的紧致 bbox。

    比找黑框再抠字稳得多：黑框大小随机，直接找亮像素连通域更可靠。
    """
    h, w = img.shape[:2]
    gray = img.mean(axis=2)
    y0, y1 = max(0, cy - up[1]), max(0, cy - up[0])
    x0, x1 = max(0, cx - side), min(w, cx + side)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None
    win = gray[y0:y1, x0:x1]
    bright = win > 190
    dark = win < 70
    lab, n = component_label(bright)
    best = None
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if not (4 <= len(xs) <= 200):
            continue
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if bw < 3 or bh < 5 or bw > 22 or bh > 22:
            continue
        bx0, bx1 = xs.min(), xs.max() + 1
        by0, by1 = ys.min(), ys.max() + 1
        pad = 3
        ring = dark[max(0, by0 - pad):by1 + pad, max(0, bx0 - pad):bx1 + pad]
        if ring.size == 0 or ring.mean() < 0.35:
            continue                     # 周围不是黑底 -> 不是标签
        if best is None or len(xs) > best[0]:
            best = (len(xs), bx0, by0, bx1, by1)
    if best is None:
        return None
    _, bx0, by0, bx1, by1 = best
    return (x0 + bx0, y0 + by0, x0 + bx1, y0 + by1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Relative_Depth")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--montage-every", type=int, default=1)
    args = ap.parse_args()

    (OUT_DIR / "montage").mkdir(parents=True, exist_ok=True)
    df = load_subset(args.task)
    n = min(args.limit, len(df)) if args.limit else len(df)
    results, stats = {}, []

    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        im = images(row)[0]
        a = np.asarray(im.convert("RGB"))
        rings = find_rings(a)
        canvas = im.convert("RGB").copy()
        dr = ImageDraw.Draw(canvas)
        items = []
        for (cx, cy, area) in rings:
            box = find_label_box(a, cx, cy)
            dr.ellipse([cx - 10, cy - 10, cx + 10, cy + 10],
                       outline=(0, 255, 0), width=2)
            if box:
                dr.rectangle(box, outline=(0, 128, 255), width=2)
            items.append({"x": cx, "y": cy, "area": area, "label_box": box})
        results[idx] = items
        stats.append((idx, len(items), sum(1 for it in items if it["label_box"])))
        if i % args.montage_every == 0:
            canvas.save(OUT_DIR / "montage" / f"{idx}.png")
        print(f"{idx:38s} 环={len(items):2d} 有标签框={stats[-1][2]:2d}")

    (OUT_DIR / f"{args.task}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for s in stats if s[1] > 0)
    print(f"\n{ok}/{len(stats)} 张图检出至少一个环 -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
