# -*- coding: utf-8 -*-
"""把 HardBLINK-3（3 点比较）构造成 Visual Sketchpad 的任务目录。

为什么需要
----------
Fig.7 与 Table 3 的 VS 侧原本跑的是官方 `tasks/blink_depth`，那是 **BLINK 原版
Relative_Depth（2 点比较，只有 A/B 两个选项）**；而 P² 侧与论文 Table 1/3 用的是
**HardBLINK-3（3 点比较，图上 A/B/C 三个标号）**。

两侧任务不同会让 Fig.7 的 token 对比失去意义（2 点题更简单、轮数更少，VS 被低估）。
本脚本把 HardBLINK-3 的 115 条按官方格式落成任务目录，使两侧严格同批同任务。

数据来源
--------
    data/hardblink/data/blink3.parquet          图像（已画好 A/B/C 圆圈与字母）+ 问题 + 答案
    results/depth_<model>_3p_pp.jsonl           取 qid 集合，保证与 P² 侧是同一批 115 条

产出
----
    upstream/VisualSketchpad-main/tasks/blink_hard3/processed/val_HardBLINK3_<qid>/
        image.png       原图（自带圆圈标注，不改一个字）
        request.json    {"query": "<img ...> 原问题", "images": [...], "answer": "(A)"}

用法
----
    ./venv/Scripts/python.exe code/142_build_vs_hard3.py
"""
import io
import json
import pathlib

import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "hardblink" / "data" / "blink3.parquet"
P2_REF = ROOT / "results" / "depth_InternVL3_5-2B-MPO_3p_pp.jsonl"
TASK_ROOT = ROOT / "upstream" / "VisualSketchpad-main" / "tasks" / "blink_hard3"
TASK_NAME = "blink_hard3"


def qids_from_p2():
    qids = set()
    for line in P2_REF.read_text(encoding="utf-8").splitlines():
        if line.strip():
            qids.add(int(json.loads(line)["qid"]))
    return qids


def main():
    qids = qids_from_p2()
    df = pd.read_parquet(PARQUET)
    df = df[df["question_id"].astype(int).isin(qids)]
    proc = TASK_ROOT / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    n = 0
    for _, row in df.iterrows():
        qid = int(row["question_id"])
        cell = row["image"]
        raw = cell["bytes"] if isinstance(cell, dict) else cell
        d = proc / f"val_HardBLINK3_{qid}"
        d.mkdir(parents=True, exist_ok=True)
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.save(d / "image.png")

        # 相对路径以 agent/ 为工作目录（runner 里 os.chdir(AGENT)），与官方格式一致
        rel = f"../tasks/{TASK_NAME}/processed/val_HardBLINK3_{qid}/image.png"
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()          # 已是 "(A)" 形式
        req = {
            "query": f"<img src='{rel}'> {question}",
            "images": [rel],
            "answer": answer,
        }
        (d / "request.json").write_text(
            json.dumps(req, ensure_ascii=False, indent=4), encoding="utf-8")
        n += 1

    status = "逐条对齐" if n == len(qids) else "数量不一致！"
    print(f"构造完成：{n} 条 → {proc}")
    print(f"（P² 侧 qid 集合 {len(qids)} 条，{status}）")


if __name__ == "__main__":
    main()
