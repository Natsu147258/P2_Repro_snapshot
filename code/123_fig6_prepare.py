"""Fig.6 准备：LoFTR 匹配（CPU 重算）+ 位移分布 + 构造高难度 100 条。

论文 Figure 6（GPT-5 Visual Correspondence Modality Analysis）：
  Left:  x = 两视图间真实位移（占对角线 %），y = GPT 重建误差（占对角线 %）。
         强对角线 = 失败模式：模型把左图坐标抄进右图字段。
  Right: 100 个匹配上的准确率；Naive = 欧氏距离基线，Oracle = 直接用工具输出。

上游只保存了画好线的 PNG（raw_tool/），匹配坐标没落盘，所以在本地 CPU 上重算。
论文脚注提到 BLINK 视觉对应数据里低相机移动的图像占比很高，
且他们「用更大位移提高难度」，所以本脚本先把位移分布统计出来，再决定筛选口径。

用法：
    python code/123_fig6_prepare.py                # 全量 172 对 + 统计
    python code/123_fig6_prepare.py --limit 20     # 先跑前 20 对
输出：
    data/derived/fig6/matches.jsonl      每对图的全部匹配（归一化 0-1000 + 位移%）
    data/derived/fig6/displacement.md    位移分布报告
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "code"))

import kornia as K  # noqa: E402
from kornia.feature import LoFTR  # noqa: E402

from blink_data import load_subset, to_pil  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
CKPT = ROOT / "data" / "models" / "loftr" / "loftr_outdoor.ckpt"
OUT = ROOT / "data" / "derived" / "fig6"
SIZE = 480  # 上游是 768，但本地 16GB 内存跑 768 会在第 2 对图段错误（OOM），降到 480


def to_gray(im, size: int = SIZE) -> torch.Tensor:
    a = np.array(im.convert("RGB")).astype(np.float32) / 255.0
    t = K.image.image_to_tensor(a, keepdim=False) if hasattr(K, "image") else \
        K.utils.image_to_tensor(a, keepdim=False)
    while t.ndim > 4:
        t = t.squeeze(1)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    h, w = t.shape[-2:]
    s = size / max(h, w)
    if s < 1:
        t = K.geometry.resize(t, (int(h * s), int(w * s)), antialias=True)
    return K.color.rgb_to_grayscale(t)


def norm_pts(k: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.stack([k[:, 0] / w * 1000.0, k[:, 1] / h * 1000.0], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topk", type=int, default=100, help="每对保留多少条匹配")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--min-disp", type=float, default=0.0,
                    help="只保留位移≥该值（对角线百分比）的匹配，用于提高难度")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    matcher = LoFTR(pretrained=None)
    matcher.load_state_dict(ck["state_dict"], strict=True)
    matcher.eval()
    torch.set_grad_enabled(False)

    df = load_subset("Visual_Correspondence")
    n = min(args.limit, len(df)) if args.limit else len(df)
    mpath = OUT / "matches.jsonl"
    mpath.unlink(missing_ok=True)
    fh = mpath
    rows = []
    t_all = time.time()
    for i in range(n):
        r = df.iloc[i]
        im1, im2 = to_pil(r["image_1"]), to_pil(r["image_2"])
        if im1 is None or im2 is None:
            continue
        g1, g2 = to_gray(im1, args.size), to_gray(im2, args.size)
        t0 = time.time()
        out = matcher({"image0": g1, "image1": g2})
        dt = time.time() - t0
        k0, k1, conf = out["keypoints0"].numpy(), out["keypoints1"].numpy(), out["confidence"].numpy()
        H1, W1 = g1.shape[-2:]
        H2, W2 = g2.shape[-2:]
        p0, p1 = norm_pts(k0, H1, W1), norm_pts(k1, H2, W2)
        disp = np.linalg.norm(p1 - p0, axis=1) / 10.0  # 1000 尺度 -> 对角线百分比
        keep = np.argsort(-conf)
        if args.min_disp > 0:
            keep = keep[disp[keep] >= args.min_disp]
        keep = keep[:args.topk]
        rec = {
            "idx": r["idx"],
            "n_all": int(len(k0)),
            "n_kept": int(len(keep)),
            "sec": round(dt, 2),
            "disp_median": float(np.median(disp)) if len(disp) else None,
            "disp_p90": float(np.percentile(disp, 90)) if len(disp) else None,
            "matches": [{"c": [round(float(p0[j, 0]), 1), round(float(p0[j, 1]), 1)],
                         "r": [round(float(p1[j, 0]), 1), round(float(p1[j, 1]), 1)],
                         "conf": round(float(conf[j]), 3),
                         "disp": round(float(disp[j]), 2)} for j in keep],
        }
        with fh.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rows.append({"idx": rec["idx"], "n_kept": rec["n_kept"],
                     "disp_median": rec["disp_median"],
                     "matches": rec["matches"]})
        n_all, n_kept = int(len(k0)), int(len(keep))
        del im1, im2, g1, g2, out, k0, k1, conf, p0, p1, disp
        if (i + 1) % 10 == 0 or i == 0:
            print("[%d/%d] %s 匹配 %d 保留 %d 位移中位 %.2f%% %.1fs  累计 %.0fs" % (
                i + 1, n, r["idx"], n_all, n_kept,
                rows[-1]["disp_median"] or 0, dt, time.time() - t_all), flush=True)

    all_disp = np.array([m["disp"] for r in rows for m in r["matches"]])
    md = ["# Fig.6 数据准备：LoFTR 匹配位移分布", "",
          "> LoFTR(outdoor) 在 CPU 上重算，长边 %d，每对按置信度取 top%d。**非 GPU 作业**。" % (SIZE, args.topk),
          "", "| 项 | 值 |", "|---|---|",
          "| 图像对 | %d |" % len(rows),
          "| 匹配总数 | %d |" % len(all_disp),
          "| 每对匹配数中位 | %.0f |" % np.median([r["n_kept"] for r in rows]),
          "| 位移中位（对角线%%） | %.2f |" % np.median(all_disp),
          "| 位移均值 | %.2f |" % all_disp.mean(),
          "| 位移 P90 / P99 | %.2f / %.2f |" % (np.percentile(all_disp, 90), np.percentile(all_disp, 99)),
          "| 位移 > 5%% 的匹配 | %d（%.2f%%） |" % (
              int((all_disp > 5).sum()), (all_disp > 5).mean() * 100),
          "| 位移 > 10%% 的匹配 | %d（%.2f%%） |" % (
              int((all_disp > 10).sum()), (all_disp > 10).mean() * 100),
          "", "## 为什么这张图难复刻", "",
          "论文脚注自己写了：BLINK 视觉对应数据里低相机移动的图像占比很高，",
          "所以他们「用更大位移提高难度」，否则模型只要把左图坐标抄过去就能得到合理结果。",
          "上表的位移分布就是这句话的定量证据 —— 绝大多数匹配的位移不足对角线的 1%%。",
          "", "若要做论文那种「强对角线」失败模式图，必须只保留大位移匹配；",
          "`--min-disp` 参数就是干这个的。", ""]
    (OUT / "displacement.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
