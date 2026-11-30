"""Fig.5 准备：多网格深度 P² 的「残缺输入 + 真值」。

论文 Fig.5（GPT-5 Depth Modality Analysis）的做法：
  给模型 5 个 image–P2 配对示例（示范"看图补深度区间"），
  再给一张图 + 一份**被涂掉深度区间**的 P²，要求补写 `r` 字段。
  然后把补出来的 r 还原成 P'×P' 深度图，与真值比 Kendall τ（左图）；
  再把重建的 P² 当作正常 P² 去答 HardBLINK-5（右图）。

本脚本只负责造数据，不调 API：
  data/derived/fig5/img/{qid}.png          原图
  data/derived/fig5/g{g}/items.jsonl       每条：redacted_pp / truth_items / truth_mean_grid
  data/derived/fig5/g{g}/icl.json            5 个 ICL 示例（同一档网格）

用法：
    python code/121_fig5_prepare.py                    # 默认 3,4,5,6,8,10,16 全档
    python code/121_fig5_prepare.py --grids 3,10,16 --limit 20
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import p2_generator as pp  # noqa: E402
from blink_data import to_pil  # noqa: E402

HB = ROOT / "data" / "hardblink"
OUT = ROOT / "data" / "derived" / "fig5"
SPLIT = 5  # HardBLINK-5（五点深度题，论文 Fig.5 右图用的就是 5 点版）


def depth_items(npy: pathlib.Path, g: int) -> tuple[str, list[dict]]:
    field = np.load(npy).astype(np.float32)
    text, meta = pp.emit_perception_program(
        modality="depth", field=field, seg=None, class_names=None,
        grid=(g, g), add_relations=False, tau=0.15, relation_cap=0)
    return text, meta["items"]


def patch_mean(npy: pathlib.Path, g: int) -> list[float]:
    """按与 P² 完全相同的网格切分，返回每格深度均值（行优先，p=1 起）。"""
    field = np.load(npy).astype(np.float32)
    H, W = field.shape
    out = []
    for i in range(g):
        for j in range(g):
            y0, y1 = int(round(i * H / g)), int(round((i + 1) * H / g))
            x0, x1 = int(round(j * W / g)), int(round((j + 1) * W / g))
            patch = field[y0:y1, x0:x1]
            out.append(float(patch.mean()) if patch.size else float("nan"))
    return out


def redact(text: str) -> str:
    """把 `r: [a, b]` 换成 `r: [?, ?]`；其余（p/c/note/grid）保持原样。"""
    n = len(re.findall(r"r: \[[^\]]*\]", text))
    out = re.sub(r"r: \[[^\]]*\]", "r: [?, ?]", text)
    assert out.count("r: [?, ?]") == n > 0, "redact 失败"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", default="3,4,5,6,8,10,16")
    ap.add_argument("--limit", type=int, default=0, help="每条网格档用多少样本（0=全部 124）")
    ap.add_argument("--icl", type=int, default=5, help="ICL 示例个数")
    args = ap.parse_args()

    df = pd.read_parquet(HB / "data" / f"blink{SPLIT}.parquet")
    n = min(args.limit, len(df)) if args.limit else len(df)
    (OUT / "img").mkdir(parents=True, exist_ok=True)

    # 图片落盘一次，避免每个网格重复解码
    for i in range(len(df)):
        qid = int(df.iloc[i]["question_id"])
        p = OUT / "img" / f"{qid}.png"
        if not p.exists():
            to_pil(df.iloc[i]["image"]).save(p)

    grids = [int(x) for x in args.grids.split(",")]
    for g in grids:
        d = OUT / f"g{g}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(n):
            qid = int(df.iloc[i]["question_id"])
            npy = HB / "depth" / f"blink{SPLIT}" / f"{qid}_depth.npy"
            if not npy.exists():
                continue
            text, items = depth_items(npy, g)
            rows.append({
                "qid": qid,
                "img": f"img/{qid}.png",
                "grid": g,
                "redacted_pp": redact(text),
                "truth_pp": text,
                "truth_items": [{"p": it["p"], "c": it["c"], "r": it["r"]} for it in items],
                "truth_mean": patch_mean(npy, g),
            })
        (d / "items.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        # ICL 示例取尾部样本，与评测集不重叠
        icl_rows = rows[-args.icl:] if len(rows) > args.icl else rows[:args.icl]
        (d / "icl.json").write_text(json.dumps({
            "grid": g,
            "examples": [{"img": r["img"], "redacted_pp": r["redacted_pp"],
                          "truth_items": r["truth_items"]} for r in icl_rows],
        }, ensure_ascii=False, indent=1), encoding="utf-8")

        chars = sum(len(r["redacted_pp"]) for r in rows) / max(len(rows), 1)
        print("grid %2d×%-2d  n=%-4d  残缺P²均长 %.0f 字符  ICL=%d" % (
            g, g, len(rows), chars, len(icl_rows)))

    print("\n输出目录：%s" % OUT)


if __name__ == "__main__":
    main()
