"""BLINK val 的统一加载器。

为什么不用 datasets.load_dataset：
    datasets 5.x 的 builder 只认这个仓库的 'default' 配置，按子任务名加载会报
    "BuilderConfig 'X' not found"。直接读 val parquet 更简单也更快。

字段（六个子任务一致）：
    idx, question, sub_task, image_1..image_4, choices, answer, prompt, explanation
    answer 形如 "(B)"；image_* 是 {'bytes': b'...'} 或 None。
"""
from __future__ import annotations

import io
import pathlib
from functools import lru_cache

import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
PARQUET_DIR = ROOT / "data" / "parquet"

SUBSETS = [
    "Multi-view_Reasoning",
    "Relative_Depth",
    "Visual_Correspondence",
    "Jigsaw",
    "Semantic_Correspondence",
    "Object_Localization",
]

# 每个子任务的候选答案字母数（用于答案抽取的合法字符集）
NUM_CHOICES = {
    "Multi-view_Reasoning": 2,
    "Relative_Depth": 2,
    "Visual_Correspondence": 5,
    "Jigsaw": 2,
    "Semantic_Correspondence": 4,
    "Object_Localization": 2,
}


@lru_cache(maxsize=8)
def load_subset(name: str, split: str = "val") -> pd.DataFrame:
    path = PARQUET_DIR / f"{name}_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 不存在。用 curl 从 HF 拉：\n"
            f"  https://huggingface.co/datasets/BLINK-Benchmark/BLINK/resolve/main/"
            f"{name}/{split}-00000-of-00001.parquet")
    return pd.read_parquet(path)


def to_pil(cell) -> Image.Image | None:
    """parquet 里的图像是 {'bytes': ...} 或 {'path': ...} 或 None。"""
    if cell is None:
        return None
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, Image.Image):
        return cell.convert("RGB")
    raise TypeError(f"无法解析图像字段：{type(cell)}")


def images(row) -> list[Image.Image]:
    out = []
    for i in range(1, 5):
        img = to_pil(row.get(f"image_{i}"))
        if img is not None:
            out.append(img)
    return out


def gold_letter(answer: str) -> str:
    """'(B)' -> 'B'"""
    return answer.strip().strip("()")[0].upper()


if __name__ == "__main__":
    total = 0
    print(f"{'子任务':26s} {'val':>5s}  图像数  选项数")
    for s in SUBSETS:
        df = load_subset(s)
        n_img = len(images(df.iloc[0]))
        print(f"{s:26s} {len(df):5d}  {n_img:5d}  {NUM_CHOICES[s]:5d}")
        total += len(df)
    print(f"{'合计':26s} {total:5d}")
