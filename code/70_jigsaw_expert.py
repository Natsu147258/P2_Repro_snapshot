"""Jigsaw 专家输出重建 —— 复刻论文 Sec. 3.2.4 / Sec. 4.1。

论文原文（Sec 4.1）：
    "jigsaw uses a mix of Structural Similarity Index Measure (SSIM),
     HSV-hist chi^2 and gradient-based normalized cross-correlation (NCC)
     for structural alignment, color compatibility and edge continuity"

论文原文（Sec 3.2.4）：
    r_p = 参考图缺口周边边条 与 候选边条 之间 structural/edge/color 三者相似度的均值
    基元集合 P = {(left,A),(top,A),(left,B),(top,B)}

实现要点（论文未给的部分，此处必须显式声明为"自定参数"）：
  * BLINK Jigsaw 的几何：主图 W x H，右下角 H/2 x W/2 被纯黑填充；
    候选块尺寸恰为 (H/2, W/2)，正好填这个坑。已用 val_Jigsaw_1/2 核对。
  * 边条宽度 SW（left 用列宽、top 用行高）论文未给，默认 8 px，支持扫描。
  * SSIM 用 skimage，gray 图，win_size 取不超过短边的最大奇数。
  * color 用 HSV 直方图 chi^2，距离 d 映射为相似度 exp(-d)。
  * edge 用 Sobel 幅值图的 NCC，映射到 [0,1]。
  * 三者平均得到 r，再对同一候选的两条边取平均 -> 候选总分。

自检（本脚本的核心价值）：
  用"候选总分 A vs B 谁高"直接预测答案，与 gold 比对。
  若一致率显著高于 50%，说明打分方向与论文一致；这也是唯一可用的
  无监督验证手段（上游未发布 jigsaw_stats.jsonl 实现）。

输出 jsonl 严格对齐 upstream/generate_perception_program.py 的
_row_to_jigsaw_items() 期望格式：
  {"idx": "...", "A": {"left": {..}, "left_bbox": [..], "top": {..}, "top_bbox": [..]}, "B": {...}}
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2gray, rgb2hsv
from skimage.filters import sobel
from skimage.metrics import structural_similarity as sk_ssim

K_STRUCT = "structural-similarity"
K_COLOR = "color-similarity"
K_EDGE = "edge-similarity"


# ---------------------------------------------------------------- 相似度三分量

def sim_structural(ref: np.ndarray, cand: np.ndarray) -> float:
    """SSIM（灰度）。ref/cand 同尺寸 HxWx3。"""
    g1 = rgb2gray(ref)
    g2 = rgb2gray(cand)
    short = min(g1.shape)
    win = short if short % 2 == 1 else short - 1
    if win < 3:
        return 0.0
    v = sk_ssim(g1, g2, data_range=1.0, win_size=win)
    # SSIM ∈ [-1,1] -> [0,1]
    return float((v + 1.0) / 2.0)


def sim_color(ref: np.ndarray, cand: np.ndarray, bins: int = 16) -> float:
    """HSV 直方图 chi^2 -> 相似度。"""
    def hist(img):
        hsv = rgb2hsv(img)
        # H,S 二维直方图（V 对光照敏感，作可分离维度并入）
        h2 = np.histogram2d(
            hsv[..., 0].ravel(), hsv[..., 1].ravel(),
            bins=[bins, bins], range=[[0, 1], [0, 1]])[0]
        h2 = h2 + np.histogram(hsv[..., 2].ravel(), bins=bins, range=(0, 1))[0][:, None]
        s = h2.sum()
        return h2 / s if s > 0 else h2

    h1, h2 = hist(ref), hist(cand)
    # chi-square 距离
    denom = h1 + h2
    d = 0.5 * np.sum(np.where(denom > 0, (h1 - h2) ** 2 / np.maximum(denom, 1e-12), 0.0))
    return float(np.exp(-d))


def sim_edge(ref: np.ndarray, cand: np.ndarray) -> float:
    """梯度幅值 NCC -> [0,1]。"""
    g1 = sobel(rgb2gray(ref)).ravel()
    g2 = sobel(rgb2gray(cand)).ravel()
    g1 = g1 - g1.mean()
    g2 = g2 - g2.mean()
    den = np.linalg.norm(g1) * np.linalg.norm(g2)
    if den < 1e-12:
        return 0.0
    return float((np.dot(g1, g2) / den + 1.0) / 2.0)


# ---------------------------------------------------------------- 边条取样

def strips(main: np.ndarray, piece: np.ndarray, sw: int):
    """返回 {'left': (ref_strip, cand_strip), 'top': (ref_strip, cand_strip)}。

    main : 带右下角缺口的参考图 HxWx3（缺口已被纯黑填充）
    piece: 候选块 hxwx3，尺寸须等于缺口
    """
    H, W = main.shape[:2]
    h, w = piece.shape[:2]
    y0, x0 = H - h, W - w          # 缺口左上角
    assert x0 >= sw and y0 >= sw, (main.shape, piece.shape, sw)

    # left 边界：参考图缺口左侧竖直条 vs 候选块最左竖直条
    ref_left = main[y0:y0 + h, x0 - sw:x0]
    cand_left = piece[:, 0:sw]

    # top 边界：参考图缺口上方水平条 vs 候选块最上水平条
    ref_top = main[y0 - sw:y0, x0:x0 + w]
    cand_top = piece[0:sw, :]

    return {
        "left": (ref_left, cand_left),
        "top": (ref_top, cand_top),
    }


def bbox_piece_side(side: str, piece_hw, sw: int):
    """边条在候选块内的位置，归一化到 0-1000（论文 'in piece coordinates'）。"""
    h, w = piece_hw
    if side == "left":
        return [0, 0, int(round(1000 * sw / w)), 1000]
    return [0, 0, 1000, int(round(1000 * sw / h))]


# ---------------------------------------------------------------- 单样本

def score_sample(main, piece, sw):
    out = {}
    for side, (ref, cand) in strips(main, piece, sw).items():
        r = {
            K_STRUCT: sim_structural(ref, cand),
            K_COLOR: sim_color(ref, cand),
            K_EDGE: sim_edge(ref, cand),
        }
        out[side] = {k: round(v, 6) for k, v in r.items()}
        out[f"{side}_bbox"] = bbox_piece_side(side, piece.shape[:2], sw)
    return out


def cand_total(entry: dict) -> float:
    """候选总分 = 两条边 r 的均值，r = 三分量均值。"""
    vals = []
    for side in ("left", "top"):
        r = entry[side]
        vals.append((r[K_STRUCT] + r[K_COLOR] + r[K_EDGE]) / 3.0)
    return sum(vals) / len(vals)


# ---------------------------------------------------------------- 主流程

def to_rgb(rec) -> np.ndarray:
    im = cv2.imdecode(np.frombuffer(rec["bytes"], np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("decode failed")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="data/parquet/Jigsaw_val.parquet")
    ap.add_argument("--out", default="data/derived/jigsaw/jigsaw_stats.jsonl")
    ap.add_argument("--strip", type=int, default=8, help="边条宽度（px）")
    ap.add_argument("--sweep", default="", help="逗号分隔的 strip 宽度，仅做自检扫描，不写 out")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    root = pathlib.Path(__file__).resolve().parent.parent
    df = pd.read_parquet(root / args.parquet)
    if args.limit:
        df = df.head(args.limit)
    print(f"[jigsaw] {len(df)} 条, strip={args.strip}")

    if args.sweep:
        widths = [int(x) for x in args.sweep.split(",")]
        report = {}
        for sw in widths:
            hit = 0; n = 0; ties = 0
            for _, row in df.iterrows():
                main_img = to_rgb(row["image_1"])
                A = to_rgb(row["image_2"]); B = to_rgb(row["image_3"])
                sa = cand_total(score_sample(main_img, A, sw))
                sb = cand_total(score_sample(main_img, B, sw))
                gold = str(row["answer"]).strip().strip("()").upper()
                if abs(sa - sb) < 1e-9:
                    ties += 1; continue
                pred = "A" if sa > sb else "B"
                hit += int(pred == gold); n += 1
            report[sw] = (hit, n, ties, hit / max(n, 1))
            print(f"  strip={sw:>3}  一致 {hit}/{n} = {hit/max(n,1):.1%}  (tie {ties})")
        best = max(report.items(), key=lambda kv: kv[1][3])
        print(f"[jigsaw] 最佳 strip={best[0]} 一致率 {best[1][3]:.1%}")
        return 0

    outdir = (root / args.out).parent
    outdir.mkdir(parents=True, exist_ok=True)
    hit = 0; n = 0
    with open(root / args.out, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            main_img = to_rgb(row["image_1"])
            A = to_rgb(row["image_2"]); B = to_rgb(row["image_3"])
            rec = {"idx": row["idx"], "A": score_sample(main_img, A, args.strip),
                   "B": score_sample(main_img, B, args.strip)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            gold = str(row["answer"]).strip().strip("()").upper()
            pred = "A" if cand_total(rec["A"]) > cand_total(rec["B"]) else "B"
            hit += int(pred == gold); n += 1
            if n % 25 == 0:
                print(f"  {n}/{len(df)} 累计一致 {hit/n:.1%}")
    print(f"[jigsaw] 写出 {root / args.out}")
    print(f"[jigsaw] 分数预测答案一致率 {hit}/{n} = {hit/max(n,1):.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
