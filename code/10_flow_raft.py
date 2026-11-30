"""阶段2：用 RAFT 对 BLINK Multi-view Reasoning 全量算光流。

产出（都在 data/derived/ 下）：
  flow/{idx}.npy       (H, W, 2) float32，通道 0 = u（水平），通道 1 = v（垂直）
  flow_img/{idx}.png   色轮彩图，给 Raw Tool 基线用
  flow_stats.csv       每条样本的统计量，供符号校验用

用法：
  python 10_flow_raft.py              # 全量
  python 10_flow_raft.py --limit 20   # 先跑 20 条试水
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
# huggingface.co 在本机直连会超时，必须保留系统代理（HTTP(S)_PROXY）
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.models.optical_flow import (Raft_Large_Weights,  # noqa: E402
                                             raft_large)
from torchvision.transforms.functional import pil_to_tensor  # noqa: E402

# 注意：不要依赖 opencv（云上装不上/装一次卡一次），色图用纯 numpy 实现
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from blink_data import images, load_subset  # noqa: E402

FLOW_DIR = ROOT / "data" / "derived" / "flow"
IMG_DIR = ROOT / "data" / "derived" / "flow_img"
STATS = ROOT / "data" / "derived" / "flow_stats.csv"


def pad_to_multiple(x: torch.Tensor, m: int = 8):
    """RAFT 要求 H、W 都是 8 的倍数，用边缘复制补齐，避免缩放带来的精度损失。"""
    _, _, h, w = x.shape
    ph, pw = (-h) % m, (-w) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, h, w


def _hsv2rgb(h_deg: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """纯 numpy 的 HSV->RGB，h 单位为度，s/v 为 [0,1]。"""
    c = v * s
    hp = (h_deg % 360.0) / 60.0
    x = c * (1 - np.abs(hp % 2 - 1))
    z = np.zeros_like(c)
    r = np.select([hp < 1, hp < 2, hp < 3, hp < 4, hp < 5, hp < 6],
                  [c, x, z, z, x, c], default=c)
    g = np.select([hp < 1, hp < 2, hp < 3, hp < 4, hp < 5, hp < 6],
                  [x, c, c, x, z, z], default=z)
    b = np.select([hp < 1, hp < 2, hp < 3, hp < 4, hp < 5, hp < 6],
                  [z, z, x, c, c, x], default=z)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def flow_to_color(flow: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Middlebury 风格色轮：u>0（点向右）落暖色，u<0（点向左）落冷色。

    与上游 Raw Tool 提示词里"紫/红/黄/橙=右，蓝/青/绿=左"的描述一致。
    纯 numpy 实现，不依赖 opencv。
    """
    u, v = flow[..., 0], flow[..., 1]
    mag = np.sqrt(u ** 2 + v ** 2)
    if max_mag is None:
        max_mag = float(max(mag.max(), 1e-6))
    ang = np.arctan2(v, u)
    hue_deg = ((ang + 2 * np.pi) % (2 * np.pi)) / (2 * np.pi) * 360.0
    sat = np.ones_like(mag)
    val = np.clip(mag / max_mag, 0, 1)
    return _hsv2rgb(hue_deg, sat, val)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 = 全量")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="跳过已存在的 npy")
    ap.add_argument("--max-dim", type=int, default=320,
                    help="推理时的最长边；本机显存只够 ~0.9GB，默认 320。0=原分辨率")
    args = ap.parse_args()

    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_subset("Multi-view_Reasoning")
    n = len(df) if args.limit <= 0 else min(args.limit, len(df))
    print(f"device={args.device}  samples={n}")

    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=False).to(args.device).eval()

    rows = []
    for i in range(n):
        s = df.iloc[i]
        idx = str(s["idx"])
        out_npy = FLOW_DIR / f"{idx}.npy"
        if args.resume and out_npy.exists():
            rows.append({"idx": idx, "answer": s["answer"], "status": "skip"})
            continue

        im1_pil, im2_pil = images(s)[:2]
        W0, H0 = im1_pil.size
        # 本机显存实际只能拿到 ~0.9GB，全分辨率(640x480)的 RAFT 会 OOM。
        # P² 只用 10x10 网格的均值，降分辨率对结果几乎无影响；
        # Raw Tool 的彩图再放大回原尺寸。
        scale = 1.0
        if args.max_dim > 0 and max(W0, H0) > args.max_dim:
            scale = args.max_dim / max(W0, H0)
            sz = (max(8, int(round(W0 * scale)) // 8 * 8),
                  max(8, int(round(H0 * scale)) // 8 * 8))
            im1_pil = im1_pil.resize(sz, Image.BILINEAR)
            im2_pil = im2_pil.resize(sz, Image.BILINEAR)

        im1 = pil_to_tensor(im1_pil).float().div(255.0)[None]
        im2 = pil_to_tensor(im2_pil).float().div(255.0)[None]
        im1, h, w = pad_to_multiple(im1.to(args.device))
        im2, _, _ = pad_to_multiple(im2.to(args.device))

        with torch.inference_mode():
            pred = model(im1, im2)[-1]
        flow = pred[0, :, :h, :w].permute(1, 2, 0).float().cpu().numpy()

        # 换算回原图坐标尺度：flow 的位移量随分辨率线性缩放
        if scale != 1.0:
            flow_t = torch.from_numpy(flow).permute(2, 0, 1)[None]
            flow_t = F.interpolate(flow_t, size=(H0, W0), mode="bilinear",
                                   align_corners=False)[0]
            flow = (flow_t.permute(1, 2, 0).numpy() / scale).astype(np.float32)

        np.save(out_npy, flow)
        Image.fromarray(flow_to_color(flow)).save(IMG_DIR / f"{idx}.png")

        u, v = flow[..., 0], flow[..., 1]
        rows.append({
            "idx": idx,
            "answer": s["answer"],
            "status": "ok",
            "H": H0, "W": W0,
            "mean_u": float(u.mean()),
            "mean_v": float(v.mean()),
            "p90_abs_u": float(np.percentile(np.abs(u), 90)),
            "frac_u_pos": float((u > 0).mean()),
        })
        if (i + 1) % 20 == 0 or i == 0:
            print(f"[{i+1}/{n}] {idx} mean_u={rows[-1]['mean_u']:+.3f} "
                  f"frac_u>0={rows[-1]['frac_u_pos']:.2f} ans={s['answer']}")

    write_header = not STATS.exists() or not args.resume
    with open(STATS, "a" if (args.resume and STATS.exists()) else "w",
              newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["idx", "answer", "status", "H", "W",
                                            "mean_u", "mean_v", "p90_abs_u",
                                            "frac_u_pos"])
        if write_header:
            wtr.writeheader()
        for r in rows:
            wtr.writerow({k: r.get(k, "") for k in wtr.fieldnames})
    print(f"done -> {STATS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
