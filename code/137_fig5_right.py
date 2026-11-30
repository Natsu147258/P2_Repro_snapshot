"""Fig.5 右图：把重建 P² 拿去答 HardBLINK-5，对比真 P²。

论文原文（Fig.5 caption）：
  "Right: HardBLINK-5 accuracy (y-axis) using GPT-5 Mini's reconstructions
   (GPT Recon.) across grids (x-axis)."
  "The reconstructed P2 fails to be useful: GPT-based performance remains roughly
   flat around 50% across all grid sizes, whereas P2 accuracy improves with finer
   grids, creating a large gap at 16x16."

两条线都由本脚本产出：
  --source recon   用 `results/fig5/g{g}_*_icl5n45.jsonl` 里模型补的 r 填回残缺 P²
  --source truth   用该网格粒度的**真值** P²（同一网格切分，r 未被涂）

两者走完全相同的 prompt 模板（depth 任务的 pp 模式），只换 perceptionprogram 块，
所以差值只反映 P² 质量。

用法：
    export API_KEY=sk-xxx
    python code/137_fig5_right.py --source recon --grids 3,16 --limit 40 \
        --base-url https://api.qiuqiutoken.net/v1 --model gpt-5.6-luna
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

HB = ROOT / "data" / "hardblink"
ANN = ROOT / "data" / "derived" / "points"
FIG5 = ROOT / "data" / "derived" / "fig5"
SRC5 = ROOT / "results" / "fig5"
OUT = ROOT / "results" / "fig5"
PROMPTS = json.loads((ROOT / "data" / "prompts_depth.json").read_text(encoding="utf-8"))
MAX_DIM = 896


def to_pil(cell) -> Image.Image:
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def data_uri(img: Image.Image) -> str:
    w, h = img.size
    s = MAX_DIM / max(w, h)
    if s < 1:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def coords_pp_block(items: list[dict], w: int, h: int) -> str:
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


def depth_pp_truth(npy: pathlib.Path, g: int) -> str:
    import p2_generator as pp
    field = np.load(npy).astype(np.float32)
    text, _ = pp.emit_perception_program(
        modality="depth", field=field, seg=None, class_names=None,
        grid=(g, g), add_relations=False, tau=0.15, relation_cap=0)
    return text


def fill_ranges(redacted: str, ranges: list) -> tuple[str, float]:
    """把 `r: [?, ?]` 按 p 顺序填回模型给的区间；返回 (文本, 覆盖率)。"""
    vals = {int(p): (a, b) for p, a, b in ranges}
    n_r = n_filled = 0
    out_lines, cur_p = [], None
    for line in redacted.split("\n"):
        m = re.match(r"\s*-\s*p:\s*(\d+)", line)
        if m:
            cur_p = int(m.group(1))
            out_lines.append(line)
            continue
        if re.match(r"\s*r:\s*\[", line):
            n_r += 1
            if cur_p in vals:
                n_filled += 1
                a, b = vals[cur_p]
                indent = line[:len(line) - len(line.lstrip())]
                out_lines.append("%sr: [%.4f, %.4f]" % (indent, a, b))
            else:
                out_lines.append(line)
            continue
        out_lines.append(line)
    return "\n".join(out_lines), (n_filled / n_r if n_r else 0.0)


def extract_choice(text: str, valid: str = "ABCDE") -> str | None:
    m = re.findall(rf"(?<!\w)\(\s*([{valid}abcde])\s*\)(?!\w)", text or "")
    return f"({m[-1].upper()})" if m else None


def call(base: str, key: str, model: str, msgs: list, max_tokens: int,
         timeout: int = 240) -> tuple[str, dict]:
    body = json.dumps({"model": model, "messages": msgs,
                       "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode())
    return d["choices"][0]["message"].get("content") or "", d.get("usage") or {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["recon", "truth"], default="recon")
    ap.add_argument("--grids", default="3,16")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base-url", default=os.environ.get("API_BASE", ""))
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--recon-tag", default="icl5n45", help="用哪一组重建结果")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key or not args.base_url:
        print("需要 API_KEY 与 --base-url", file=sys.stderr)
        return 2

    split = 5
    df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
    ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
    qid2i = {int(df.iloc[i]["question_id"]): i for i in range(len(df))}

    system = "\n".join([PROMPTS["pp_system_"], PROMPTS["pp_icl_5p_example"]])

    for g in [int(x) for x in args.grids.split(",")]:
        items_p = FIG5 / f"g{g}" / "items.jsonl"
        recs = {json.loads(l)["qid"]: json.loads(l)
                for l in items_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        ranges_p = {}
        if args.source == "recon":
            for p in SRC5.glob(f"g{g}_*_{args.recon_tag}.jsonl"):
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        r = json.loads(l)
                        if r.get("ranges"):
                            ranges_p[r["qid"]] = r["ranges"]
        if not ranges_p and args.source == "recon":
            print("[g%d] 没有找到重建结果（tag=%s），跳过" % (g, args.recon_tag))
            continue

        out_path = OUT / f"right_{args.source}_g{g}_{args.model}.jsonl"
        done = set()
        if args.resume and out_path.exists():
            done = {json.loads(l)["qid"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}

        qids = sorted(recs) if args.source == "truth" else sorted(ranges_p)
        if args.limit:
            qids = qids[:args.limit]

        ok = tot = trunc = 0
        for j, qid in enumerate(qids):
            if qid in done or qid not in qid2i:
                continue
            i = qid2i[qid]
            im = to_pil(df.iloc[i]["image"])
            q = str(df.iloc[i]["question"]).strip()
            gold = str(df.iloc[i]["answer"]).strip()
            pts = ann[f"val_hardblink{split}_{qid}"]
            cpp = coords_pp_block(pts, im.width, im.height)

            if args.source == "recon":
                dpp, cov = fill_ranges(recs[qid]["redacted_pp"], ranges_p[qid])
            else:
                dpp = depth_pp_truth(HB / "depth" / f"blink{split}" / f"{qid}_depth.npy", g)
                cov = 1.0

            msgs = [{"role": "system", "content": system},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": data_uri(im)}},
                        {"type": "text", "text": "\n".join([q, cpp, dpp])}]}]
            t0 = time.time()
            try:
                text, usage = call(args.base_url, key, args.model, msgs, args.max_tokens)
            except urllib.error.HTTPError as e:
                text, usage = "", {"error": "%s %s" % (e.code, e.read()[:160])}
            except Exception as e:
                text, usage = "", {"error": repr(e)[:160]}
            pred = extract_choice(text)
            ct = (usage or {}).get("completion_tokens") or 0
            tot += 1
            if pred == gold:
                ok += 1
            if ct >= args.max_tokens - 8:
                trunc += 1
            row = {"qid": qid, "grid": g, "source": args.source, "gold": gold, "pred": pred,
                   "correct": (pred == gold) if pred else None, "cov": round(cov, 4),
                   "sec": round(time.time() - t0, 1), "usage": usage, "output": text}
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print("[%s g%d %d/%d] qid=%d gold=%s pred=%s ct=%d cov=%.0f%% %.0fs" % (
                args.source, g, j + 1, len(qids), qid, gold, pred, ct, 100 * cov,
                row["sec"]), flush=True)

        if tot:
            print("== %s grid %d: 准确率 %.1f%% (%d/%d) 未答=%d ==" % (
                args.source, g, 100 * ok / tot, ok, tot, trunc), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
