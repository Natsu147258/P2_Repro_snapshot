# -*- coding: utf-8 -*-
"""构造 Table 3 的 **VS + P²** 任务目录（与 blink_hard3 同一批 115 条）。

与 baseline 的唯一差别
----------------------
1. query 末尾附 **点坐标块**（P² 的 coords 部分，坐标归一化到 0–1000）。
   论文 §5.1.2 的说法是"另外提供一个按需返回 A–E 坐标的工具"。这里改为预先给出，
   因为 VS 的工具是无状态的、拿不到"当前是哪条样本"；预置是等价信息，报告里会注明。
2. 跑的时候要设 `P2_DEPTH_MODE=p2`，让 depth 工具返回 P² 文本而不是深度图。
   这一步不在本脚本里，由 runner 的环境变量控制。

为什么坐标要预置而不是靠模型自己从图上读
----------------------------------------
HardBLINK 的图上确实画了 A/B/C 圆圈，但圆圈只有几个像素宽，模型从视觉上无法可靠
读出坐标；Table 1 的 P² 也正是把坐标作为文本块给出。保持同一信息量才能与 P² 那侧可比。

产出
----
    upstream/VisualSketchpad-main/tasks/blink_hard3_p2/processed/val_HardBLINK3P2_<qid>/
        image.png       与 baseline 完全相同的图
        request.json    query = 原问题 + coords 块

用法
----
    ./venv/Scripts/python.exe code/143_build_vs_hard3_p2.py
"""
import io
import json
import pathlib

import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "hardblink" / "data" / "blink3.parquet"
ANN = ROOT / "data" / "derived" / "points" / "annotations_hardblink3.json"
P2_REF = ROOT / "results" / "depth_InternVL3_5-2B-MPO_3p_pp.jsonl"
TASK_ROOT = ROOT / "upstream" / "VisualSketchpad-main" / "tasks" / "blink_hard3_p2"
TASK_NAME = "blink_hard3_p2"


def coords_block(items, w, h):
    """上游 coords_to_perceptionprogram 的逐字复刻（与 46_run_depth.py 同一份实现）。"""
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


def qids_from_p2():
    qids = set()
    for line in P2_REF.read_text(encoding="utf-8").splitlines():
        if line.strip():
            qids.add(int(json.loads(line)["qid"]))
    return qids


def main():
    qids = qids_from_p2()
    ann = json.loads(ANN.read_text(encoding="utf-8"))
    df = pd.read_parquet(PARQUET)
    df = df[df["question_id"].astype(int).isin(qids)]
    proc = TASK_ROOT / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    n = 0
    for _, row in df.iterrows():
        qid = int(row["question_id"])
        cell = row["image"]
        raw = cell["bytes"] if isinstance(cell, dict) else cell
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = im.size

        d = proc / f"val_HardBLINK3P2_{qid}"
        d.mkdir(parents=True, exist_ok=True)
        im.save(d / "image.png")

        items = ann[f"val_hardblink3_{qid}"]
        rel = f"../tasks/{TASK_NAME}/processed/val_HardBLINK3P2_{qid}/image.png"
        question = str(row["question"]).strip()
        req = {
            "query": f"<img src='{rel}'> {question}\n{coords_block(items, w, h)}",
            "images": [rel],
            "answer": str(row["answer"]).strip(),
        }
        (d / "request.json").write_text(
            json.dumps(req, ensure_ascii=False, indent=4), encoding="utf-8")
        n += 1

    status = "逐条对齐" if n == len(qids) else "数量不一致！"
    print(f"构造完成：{n} 条 → {proc}")
    print(f"（baseline qid 集合 {len(qids)} 条，{status}）")


if __name__ == "__main__":
    main()
