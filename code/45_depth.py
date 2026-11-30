"""阶段5：用 DepthAnything V2 生成 HardBLINK 的深度图（P² 的 depth 工具）。

约定（与上游一致）：
  - 深度值越大 = 越近。DepthAnything 输出的是视差/逆深度，天然满足。
  - 存成 8bit 灰度 PNG（0-255），再 /255 归一化后喂给 emit_perception_program。
  - 上游还对每张图存了一份 `*_depth.png` 供 Raw Tool 模式当第二张图输入
    （Raw Tool 的提示词里写明：depth map 上白色=近、黑色=远）。

用法：
    python 45_depth.py --device cuda --splits 3,4,5
产出：
    data/hardblink/depth/blink{n}/{qid}_depth.png
    data/hardblink/depth/blink{n}/{qid}_depth.npy
"""
from __future__ import annotations

import argparse
import io
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402  (必须在 cv2 之前，虽然已去掉 cv2 依赖)
from PIL import Image  # noqa: E402

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
LOCAL_ID = ROOT / "data" / "models" / "Depth-Anything-V2-Small-hf"
OUT = ROOT / "data" / "hardblink" / "depth"


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--splits", default="3,4,5")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    # 优先用本地权重（hf-mirror 的 API 有 429 限流，直连 resolve 下文件更稳）
    src = str(LOCAL_ID) if (LOCAL_ID / "model.safetensors").exists() else MODEL_ID
    proc = AutoImageProcessor.from_pretrained(src)
    model = AutoModelForDepthEstimation.from_pretrained(src).to(dev).eval()
    print(f"DepthAnything V2-Small loaded from {src} on {dev}")

    total = 0
    for n in [int(x) for x in args.splits.split(",")]:
        df = pd.read_parquet(ROOT / "data" / "hardblink" / "data" / f"blink{n}.parquet")
        outdir = OUT / f"blink{n}"
        outdir.mkdir(parents=True, exist_ok=True)
        n_img = min(args.limit, len(df)) if args.limit else len(df)
        for i in range(n_img):
            qid = int(df.iloc[i]["question_id"])
            png = outdir / f"{qid}_depth.png"
            npyp = outdir / f"{qid}_depth.npy"
            if png.exists() and npyp.exists():
                continue
            im = to_pil(df.iloc[i]["image"])
            inputs = proc(images=im, return_tensors="pt").to(dev)
            with torch.inference_mode():
                pred = model(**inputs).predicted_depth
            d = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=(im.height, im.width),
                mode="bicubic", align_corners=False).squeeze().float().cpu().numpy()
            # 逐图 min-max 到 [0,1]，越大越近
            lo, hi = float(d.min()), float(d.max())
            dn = (d - lo) / (hi - lo + 1e-6)
            np.save(npyp, dn.astype(np.float32))
            Image.fromarray((dn * 255.0).round().astype(np.uint8)).save(png)
            total += 1
            if total % 40 == 0:
                print(f"  {n}: {i+1}/{n_img}", flush=True)
        print(f"blink{n} 完成 -> {outdir}")
    print(f"共生成 {total} 张深度图")
    return 0


if __name__ == "__main__":
    sys.exit(main())
