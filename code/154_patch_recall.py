"""154: 路线 1 的前置先验 —— 模型在完整 P² 下"有没有自己提到 gold patch"。

为什么需要这个数：
  路线 1（证据预算）的核心是两阶段：
    阶段 0 只给粗粒度摘要 → 模型点名要看哪 k 个 patch → 阶段 1 只给这 k 个的完整区间
  这要求模型具备"选对 patch"的能力。
  如果模型在已经拿到全量 100 patch 的情况下，推理里压根没提过 gold 所在的那一格，
  那"让它自己选"就不可能选对，路线 1 得改成外部打分（oracle-free selector）。

指标：
  hit@mention = gold 点所在 patch 是否出现在 output 的坐标/patch 引用里
  n_patch     = output 提到过多少个不同 patch（越小说明"压缩空间"越大）

零 API 成本，纯本地统计。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ANN = ROOT / "data" / "derived" / "points"

GRID = 10
CELL = 100  # 坐标归一化到 0–1000 后，每格 100

COORD_RE = re.compile(r"\(\s*(\d{1,4})\s*[,，]\s*(\d{1,4})\s*\)")
PATCH_RE = re.compile(r"[Pp]atch\s*#?\s*(\d{1,3})")

MODELS = [
    ("2B", "InternVL3_5-2B-MPO"),
    ("4B", "InternVL3_5-4B-MPO"),
    ("Qwen", "Qwen3-VL-4B-Thinking"),
]


def patch_from_norm(x: float, y: float) -> int:
    """0–1000 归一化坐标 → patch id（1-based，与上游 pid = r*cols+c+1 一致）。"""
    c = min(int(x // CELL), GRID - 1)
    r = min(int(y // CELL), GRID - 1)
    return r * GRID + c + 1


def patch_from_pixel(x: int, y: int, w: int, h: int) -> int:
    """原始像素坐标 → patch id。**必须先归一化**，点位标注存的是原图像素（336×336），
    而 P² 文本里的坐标是 0–1000 归一化值。漏掉这一步会系统性错格（见 docs/patch_recall.md）。"""
    return patch_from_norm(x / w * 1000.0, y / h * 1000.0)


def img_size(split: int) -> tuple[int, int]:
    import io
    import pandas as pd
    from PIL import Image
    p = ROOT / "data" / "hardblink" / "data" / f"blink{split}.parquet"
    df = pd.read_parquet(p)
    col = "image_1" if "image_1" in df.columns else "image"
    cell = df.iloc[0][col]
    b = cell["bytes"] if isinstance(cell, dict) else cell
    return Image.open(io.BytesIO(b)).size


def load_ann(split: int) -> dict:
    p = ANN / f"annotations_hardblink{split}.json"
    return json.load(open(p, encoding="utf-8"))


def mentioned(o: str) -> set[int]:
    s: set[int] = set()
    for m in COORD_RE.finditer(o):
        x, y = int(m.group(1)), int(m.group(2))
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            s.add(patch_from_norm(x, y))
    for m in PATCH_RE.finditer(o):
        v = int(m.group(1))
        if 1 <= v <= GRID * GRID:  # P² 里 patch 编号从 1 开始
            s.add(v)
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    out: list[str] = []
    w = out.append
    w("# 路线 1 前置先验：从旧输出反推「模型是否定位到 gold 格」——**结论：该指标无效**\n")
    w("> 由 `code/154_patch_recall.py` 生成。零 API 成本，纯本地统计。")
    w("> P² 的网格在原图上切 10×10，patch 编号 1-based（上游 `pid = r*cols+c+1`）；")
    w("> 点位标注存原图像素（336×336），P² 文本里的坐标归一化到 0–1000，两者换算必须显式做。\n")

    allrows = []
    for mk, mdir in MODELS:
        w(f"## {mk}\n")
        w("| 点数 | n | gold 格被提及 | 答对条目中 | 答错条目中 | 平均提及格数 | 撞顶 |")
        w("|---|---|---|---|---|---|---|")
        for split in (3, 4, 5):
            p = RES / f"depth_{mdir}_{split}p_pp.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in open(p, encoding="utf-8")]
            ann = load_ann(split)
            W, H = img_size(split)
            hit = tot = 0
            n_ok = hit_ok = 0
            n_bad = hit_bad = 0
            cnts = []
            capped = 0
            for r in rows:
                key = f"val_hardblink{split}_{r['qid']}"
                pts = ann.get(key)
                if not pts:
                    continue
                gold = str(r.get("gold", "")).strip("() ")
                gp = None
                for it in pts:
                    if it["label"] == gold:
                        gp = patch_from_pixel(int(it["x"]), int(it["y"]), W, H)
                        break
                if gp is None:
                    continue
                o = r.get("output") or ""
                ms = mentioned(o)
                ok = r.get("correct") is True
                tot += 1
                cnts.append(len(ms))
                h = gp in ms
                hit += h
                if ok:
                    n_ok += 1
                    hit_ok += h
                else:
                    n_bad += 1
                    hit_bad += h
                if r.get("n_out_tokens") == 8192:
                    capped += 1
            if not tot:
                continue
            w(f"| {split} | {tot} | **{100*hit/tot:.1f}%** "
              f"| {100*hit_ok/n_ok:.1f}%（n={n_ok}） "
              f"| {100*hit_bad/n_bad:.1f}%（n={n_bad}） "
              f"| {st.mean(cnts):.1f} | {capped} |")
            allrows.append((mk, split, tot, 100 * hit / tot, st.mean(cnts),
                            100 * hit_ok / max(n_ok, 1)))
        w("")

    w("## 汇总\n")
    if allrows:
        th = sum(r[3] * r[2] for r in allrows) / sum(r[2] for r in allrows)
        tc = sum(r[4] * r[2] for r in allrows) / sum(r[2] for r in allrows)
        w(f"- 全样本（n={sum(r[2] for r in allrows)}）：gold patch 提及率 **{th:.1f}%**，"
          f"平均提及 **{tc:.1f}** 个 patch / 100")
        w(f"- 压缩空间：若只保留模型实际提到的 patch，平均保留 **{tc:.0f}%** 的原始 P² 文本")
        w("")
        w("**判读：这个指标没有区分力，不能用来论证任何事。**\n")
        w(f"- 提及率 {th:.0f}%（4B/Qwen 接近 100%）看着很高，但它是**由 prompt 结构决定的恒等式**："
          "`coords_pp_block` 本来就把 A/B/C 的坐标写进了上下文，模型复述题目坐标时必然带出 gold 格。")
        w("- 答对组与答错组几乎无差别（4B/Qwen 两组都是 100%），说明不了模型「是否真的用了定位」。")
        w("- 曾有一版算出 22%（≈ 随机），那是把原图像素当 0–1000 归一化坐标直接分格导致的系统性错格，已修。")
        w("")
        w("**正确做法**：路线 1 的收益（准确率、token、撞顶是否消失）只能靠**配对实跑对照**测，"
          "不能从旧输出反推。见截图方案的「完整 P² / 相关网格 P² / 按需补充 P²」三组设计。")
        w("")

    txt = "\n".join(out) + "\n"
    print(txt)
    if args.write:
        d = ROOT / "docs"
        d.mkdir(exist_ok=True)
        (d / "patch_recall.md").write_text(txt, encoding="utf-8")
        print(f"[written] {d/'patch_recall.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
