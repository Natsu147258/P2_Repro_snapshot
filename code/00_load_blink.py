"""阶段0 冒烟：确认 CUDA / 缓存目录，并把 BLINK val 六个子任务的样本数写成台账。

用法：  G:\\P2_Repro\\venv\\Scripts\\python.exe 00_load_blink.py
产出：  ../docs/blink_val_counts.md
"""
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))
# 注意：huggingface.co 在本机直连会超时，必须走系统代理（HTTP(S)_PROXY）。

import torch  # noqa: E402

from blink_data import NUM_CHOICES, SUBSETS, images, load_subset  # noqa: E402


def main() -> int:
    print(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"gpu={torch.cuda.get_device_name(0)}  "
              f"vram total={total / 2**30:.1f}GB free={free / 2**30:.1f}GB")
    print(f"HF_HOME={os.environ['HF_HOME']}\n")

    rows, total = [], 0
    for name in SUBSETS:
        df = load_subset(name)
        n_img = len(images(df.iloc[0]))
        rows.append((name, len(df), n_img, NUM_CHOICES[name]))
        total += len(df)
        print(f"{name:26s} val={len(df):4d}  images={n_img}  choices={NUM_CHOICES[name]}")

    out = ROOT / "docs" / "blink_val_counts.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# BLINK val 样本清点\n\n")
        f.write("| 子任务 | val 样本数 | 每样本图像数 | 选项数 |\n|---|---|---|---|\n")
        for name, n, n_img, k in rows:
            f.write(f"| {name} | {n} | {n_img} | {k} |\n")
        f.write(f"| **合计** | **{total}** | | |\n")
    print(f"\n合计 {total} 条  ->  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
