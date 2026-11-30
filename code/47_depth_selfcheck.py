"""体检：用深度图 + 我们自建的标注，直接判断"哪个点最近"，与官方答案比对。

这既是管道一致性检验（标注坐标/深度方向/字母映射三者是否自洽），
也是相对深度任务的**天花板基线**——P² 本质就是把这件事喂给模型去做，
所以模型准确率不可能显著超过它（与我们 MVR 里 mean(u) 基线 94.7% 同理）。
"""
import json
import pathlib
import sys

ROOT = pathlib.Path("/root/autodl-tmp/p2")
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd

HB = ROOT / "data" / "hardblink"
ANN = ROOT / "data" / "derived" / "points"
R = 4          # 取点周围 (2R+1)^2 窗口


def main() -> int:
    tot = {"n": 0, "correct": 0}
    for split in (3, 4, 5):
        df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
        ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
        n = c = skip = 0
        for i in range(len(df)):
            qid = int(df.iloc[i]["question_id"])
            gold = str(df.iloc[i]["answer"]).strip()
            items = ann.get(f"val_hardblink{split}_{qid}", [])
            if len(items) != split:
                skip += 1
                continue
            d = np.load(HB / "depth" / f"blink{split}" / f"{qid}_depth.npy")
            best, lab = -1e9, None
            for it in items:
                y, x = it["y"], it["x"]
                patch = d[max(0, y - R):y + R + 1, max(0, x - R):x + R + 1]
                v = float(patch.max())        # 用块内最大深度（更接近"点所在表面"）
                if v > best:
                    best, lab = v, it["label"]
            n += 1
            c += (f"({lab})" == gold)
        print(f"blink{split}: {c}/{n} = {c/n:.1%}   跳过 {skip}")
        tot["n"] += n
        tot["correct"] += c
    print(f"合计: {tot['correct']}/{tot['n']} = {tot['correct']/tot['n']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
