# -*- coding: utf-8 -*-
"""构造 VS 侧的 HardBLINK 4/5 点任务目录（baseline 与 P² 两套）。

为什么需要
----------
Table 3 已在 3 点上得出"增益 = P² 上限（≈82）− VS 基线"的分解式，并给出一条可检验的
预测（REPORT.md §8.6）：**若我们的 VS 基线在 4/5 点上跌破 82%，增益应转正**。
本脚本把 4/5 点按同一套官方格式落盘，使两侧严格同批。

与 142/143 的关系
----------------
142/143 是 3 点的专用版，本脚本是**参数化重写**：同一份逻辑，`--points 4|5` 决定数据源，
一次生成 baseline（`blink_hard4`）与 P²（`blink_hard4_p2`）两套目录。

数据来源
--------
    data/hardblink/data/blink{4,5}.parquet                 图像（自带圆圈与字母）+ 问题 + 答案
    data/derived/points/annotations_hardblink{4,5}.json    点坐标（像素），生成 P² 的 coords 块
    results/depth_<model>_{4,5}p_pp.jsonl                  取 qid 集合，与 P² 侧同批

用法
----
    ./venv/Scripts/python.exe code/148_build_vs_hard45.py --points 4
    ./venv/Scripts/python.exe code/148_build_vs_hard45.py --points 5
"""
import argparse
import io
import json
import pathlib

import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ROOT / "upstream" / "VisualSketchpad-main" / "tasks"


def coords_block(items, w, h):
    """上游 coords_to_perceptionprogram 的逐字复刻（与 143 同一份实现）。"""
    lines = ["<perceptionprogram>", "modality: point-detection",
             "granularity: pixels",
             'note: "Each item lists one of the points relative to this task in the following format:',
             "- c: coordinates of the point",
             "- b: label of the point",
             'Coordinates are normalized between (0, 0) in the upper left and (1000, 1000) in the bottom right."',
             "items:"]
    for it in items:
        x = int(round(it["x"] / w * 1000))
        y = int(round(it["y"] / h * 1000))
        lines.append(f"  - c: ({x}, {y})")
        lines.append(f'    b: "{it["label"]}"')
    lines.append("</perceptionprogram>")
    return "\n".join(lines)


def qids_from_p2(k):
    p = ROOT / "results" / f"depth_InternVL3_5-2B-MPO_{k}p_pp.jsonl"
    qids = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            qids.add(int(json.loads(line)["qid"]))
    return qids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, required=True, choices=(3, 4, 5))
    args = ap.parse_args()
    k = args.points

    qids = qids_from_p2(k)
    ann = json.loads(
        (ROOT / "data" / "derived" / "points" / f"annotations_hardblink{k}.json")
        .read_text(encoding="utf-8"))
    df = pd.read_parquet(ROOT / "data" / "hardblink" / "data" / f"blink{k}.parquet")
    df = df[df["question_id"].astype(int).isin(qids)]

    proc_base = TASKS / f"blink_hard{k}" / "processed"
    proc_p2 = TASKS / f"blink_hard{k}_p2" / "processed"
    proc_base.mkdir(parents=True, exist_ok=True)
    proc_p2.mkdir(parents=True, exist_ok=True)

    n = 0
    for _, row in df.iterrows():
        qid = int(row["question_id"])
        cell = row["image"]
        raw = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()

        for sub, prefix, with_coords in (
            (proc_base, f"val_HardBLINK{k}", False),
            (proc_p2, f"val_HardBLINK{k}P2", True),
        ):
            d = sub / f"{prefix}_{qid}"
            d.mkdir(parents=True, exist_ok=True)
            im.save(d / "image.png")
            rel = f"../tasks/{sub.parent.name}/processed/{prefix}_{qid}/image.png"
            q = f"<img src='{rel}'> {question}"
            if with_coords:
                items = ann[f"val_hardblink{k}_{qid}"]
                q += "\n" + coords_block(items, w, h)
            req = {"query": q, "images": [rel], "answer": answer}
            (d / "request.json").write_text(
                json.dumps(req, ensure_ascii=False, indent=4), encoding="utf-8")
        n += 1

    status = "逐条对齐" if n == len(qids) else "数量不一致！"
    print(f"{k} 点构造完成：{n} 条 × 2 套 → {proc_base.name} / {proc_p2.name}")
    print(f"（P² 侧参考 qid 集合 {len(qids)} 条，{status}）")


if __name__ == "__main__":
    main()
