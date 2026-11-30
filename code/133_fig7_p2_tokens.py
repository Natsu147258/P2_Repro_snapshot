"""Fig.7 的 P² 一侧：离线精确数 token（不调 API、不花钱）。

口径
----
* 消息构造**直接复用** code/95_run_frontier.py 的 build_messages —— 也就是当初真正发给
  闭源模型的那份 prompt，保证 Fig.7 两侧比的是同一批输入。
* 文本：tiktoken o200k_base。
* 图像：OpenAI tile 公式 85 + 170*ceil(w/512)*ceil(h/512)（先缩到 2048，短边缩到 768）。
  图像 token 只取决于**尺寸**，与内容无关，所以直接用 resize 后的 PIL 尺寸算，
  不需要真的编码成 base64。
* 与 VS 侧（code/131_vs_run.py）用完全相同的计数函数，两侧可直接相减。

注意：P² 是**单轮**，VS 是**多轮**（每轮重发全部历史）。Fig.7 的差异正来自这里。

用法
----
    ./venv/Scripts/python.exe code/133_fig7_p2_tokens.py --tasks depth mvr
产出
    results/fig7_vs/tokens_p2_<task>.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

MAX_DIM = 336


def image_tokens_from_size(w: int, h: int) -> int:
    s = min(1.0, 2048 / max(w, h))
    w, h = w * s, h * s
    s = 768 / min(w, h)
    if s < 1:
        w, h = w * s, h * s
    return 85 + 170 * math.ceil(w / 512) * math.ceil(h / 512)


def resized_wh(img, max_dim: int = MAX_DIM):
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return w, h
    if w > h:
        return max_dim, int(h * (max_dim / w))
    return int(w * (max_dim / h)), max_dim


def count_one(enc, system: str, parts, sample) -> dict:
    """parts 是 build_messages 返回的 order 列表：('image',k)/('tool',k)/('text',str)。"""
    text_t = len(enc.encode(system))
    img_t = 0
    for kind, val in parts:
        if kind == "text":
            text_t += len(enc.encode(val))
        elif kind == "image":
            img_t += image_tokens_from_size(*resized_wh(sample.images[val]))
        elif kind == "tool":
            img_t += image_tokens_from_size(*resized_wh(sample.tool_images[val]))
    return {"prompt_text": text_t, "prompt_image": img_t, "prompt_total": text_t + img_t}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["depth"])
    ap.add_argument("--modes", nargs="+", default=["pp", "standard", "tool"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--idx-prefix", default="",
                    help="只统计 idx 以该前缀开头的样本，例如 val_hardblink3 "
                         "（VS 仓库的 124 条深度题正好对应 3 点那批，比较时要同集合）")
    ap.add_argument("--out", default=str(ROOT / "results" / "fig7_vs"))
    args = ap.parse_args()

    import tiktoken
    import importlib.util

    spec = importlib.util.spec_from_file_location("frontier95", ROOT / "code" / "95_run_frontier.py")
    F = importlib.util.module_from_spec(spec)
    sys.modules["frontier95"] = F          # dataclass 需要能回查 __module__
    spec.loader.exec_module(F)

    enc = tiktoken.get_encoding("o200k_base")
    systems = F.load_systems("openai")
    outdir = pathlib.Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        samples = F.load_depth(args.limit) if task == "depth" else F.build_samples(task, args.limit)
        if args.idx_prefix:
            samples = [x for x in samples if str(x.idx).startswith(args.idx_prefix)]
        print("### %s  n=%d" % (task, len(samples)), flush=True)
        res = {}
        for mode in args.modes:
            rows = []
            skip = 0
            for s in samples:
                try:
                    system, parts = F.build_messages("openai", task, mode, s, systems)
                except Exception:
                    skip += 1
                    continue
                rows.append(count_one(enc, system, parts, s))
            if not rows:
                continue
            import statistics as st
            res[mode] = {
                "n": len(rows), "skip": skip,
                "median": st.median([r["prompt_total"] for r in rows]),
                "mean": round(st.mean([r["prompt_total"] for r in rows]), 1),
                "median_text": st.median([r["prompt_text"] for r in rows]),
                "median_image": st.median([r["prompt_image"] for r in rows]),
            }
            print("  %-9s n=%-4d 中位 %6d (文本 %5d + 图像 %4d)  均值 %7.1f" % (
                mode, len(rows), res[mode]["median"], res[mode]["median_text"],
                res[mode]["median_image"], res[mode]["mean"]), flush=True)
        suffix = ("_" + args.idx_prefix.strip("_")) if args.idx_prefix else ""
        p = outdir / ("tokens_p2_%s%s.json" % (task, suffix))
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("  ->", p, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
