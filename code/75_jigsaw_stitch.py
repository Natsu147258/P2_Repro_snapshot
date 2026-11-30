"""生成 Jigsaw 工具模式需要的「试拼图」（stitched_A / stitched_B）。

上游 icl_qwen4b_tool_jigsaw.py 期待每条的 tool 目录下有
  {idx}_img1.png  —— 把候选 A 贴进缺口后的完整图
  {idx}_img2.png  —— 把候选 B 贴进缺口后的完整图
模板提示词是：
  "<image>\\n<image>\\n<image>\\nStitched with A:\\n<image>\\nStitched with B:\\n<image>\\n{q}"
即原图三张在前，两张试拼图在后。

缺口几何（已核对）：主图 400×220，右下 1/4（200×110）被纯黑填充；
候选块尺寸恰为 200×110，直接贴入即可，无需缩放或推断裁剪框。

用法： python 75_jigsaw_stitch.py [--limit N]
"""
from __future__ import annotations

import argparse
import io
import pathlib

import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
PARQ = ROOT / "data" / "parquet" / "Jigsaw_val.parquet"
OUT = ROOT / "data" / "derived" / "jigsaw" / "tool"


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQ)
    n = min(args.limit, len(df)) if args.limit else len(df)

    made = 0
    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        main = to_pil(row["image_1"])
        W, H = main.size
        w, h = W // 2, H // 2

        for j, key in enumerate(["image_2", "image_3"], start=1):
            piece = to_pil(row[key])
            if piece.size != (w, h):
                piece = piece.resize((w, h), Image.LANCZOS)
            canvas = main.copy()
            canvas.paste(piece, (w, h))
            canvas.save(OUT / f"{idx}_img{j}.png")

        if i < 3:
            print(f"{idx}: main={main.size} 缺口={w}x{h} -> img1/img2")
        made += 1

    print(f"完成 {made} 条 -> {OUT}")
    files = list(OUT.glob("*.png"))
    print(f"文件数 {len(files)}，合计 {sum(f.stat().st_size for f in files)/2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
