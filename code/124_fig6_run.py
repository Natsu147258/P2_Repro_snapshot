"""Fig.6 运行：让 GPT 通道补写被涂掉的目标图坐标，统计重建误差 vs 真实位移。

对应论文 Figure 6（GPT-5 Visual Correspondence Modality Analysis）：
  Left : hexbin，x = 两视图真实位移（占对角线 %），y = GPT 重建误差（同口径）
         强对角线 = 失败模式：模型把左图坐标抄进右图字段
  Right: 准确率（Naive 欧氏距离基线 / Oracle 直接用工具 / 重建 P²）

实现口径（论文未公开的细节都在此固定，报告需照抄）：
  · 每题给「拼接标注图」+「残缺 P²」（100 条匹配，r 涂成 [?, ?]），一次补齐
  · 位移与误差都以 0-1000 归一化坐标的欧氏距离除以对角线(1414)计百分比
  · Naive 基线 = 直接抄 c 当 r；Oracle = 真值 r
  · 准确率阈值默认 2% 对角线（论文未给，报告里注明并提供多阈值）

用法：
    export API_KEY=sk-xxx
    python code/124_fig6_run.py --base-url https://api.qiuqiutoken.net/v1 --model gpt-6.2-sol --n 4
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
from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "code"))
from blink_data import load_subset, to_pil  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG6 = ROOT / "data" / "derived" / "fig6"
OUT = ROOT / "results" / "fig6"
DIAG = 1414.2  # 0-1000 坐标下的对角线
MAX_DIM = 512

SYS = (
    "You are a precise geometry assistant. You will see two images of the same scene from "
    "different viewpoints, stitched side by side with colored lines connecting corresponding "
    "points. You will also see a perception program listing correspondences: each item has "
    "p (index), c (the point's coordinates in the LEFT image) and r (the same physical point's "
    "coordinates in the RIGHT image, now REDACTED as [?, ?]). Coordinates are normalized to "
    "0-1000 in each image, with (0,0) at the upper left. For every item, infer r from the image "
    "geometry. Answer one line per item, exactly `p1: [x, y]`, integers 0-1000, nothing else."
)


def to_uri(img: Image.Image) -> str:
    w, h = img.size
    s = MAX_DIM / max(w, h)
    if s < 1:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def annotate(im1: Image.Image, im2: Image.Image, matches: list[dict]) -> Image.Image:
    """左右拼接 + 连线（论文 Fig.3 那种变体）。坐标是 0-1000 归一化。"""
    h = 384
    def fit(im):
        w = int(im.width * h / im.height)
        return im.resize((w, h), Image.LANCZOS)
    a, b = fit(im1), fit(im2)
    canvas = Image.new("RGB", (a.width + b.width, h), "white")
    canvas.paste(a, (0, 0))
    canvas.paste(b, (a.width, 0))
    d = ImageDraw.Draw(canvas)
    for i, m in enumerate(matches):
        x1 = m["c"][0] / 1000 * a.width
        y1 = m["c"][1] / 1000 * h
        x2 = a.width + m["r"][0] / 1000 * b.width
        y2 = m["r"][1] / 1000 * h
        col = (int(80 + 175 * (i % 5) / 4), 60, int(200 - 150 * (i % 5) / 4))
        d.line([(x1, y1), (x2, y2)], fill=col, width=1)
        d.ellipse([x1 - 2, y1 - 2, x1 + 2, y1 + 2], fill=(255, 0, 0))
        d.ellipse([x2 - 2, y2 - 2, x2 + 2, y2 + 2], fill=(0, 120, 255))
    return canvas


def redacted_pp(matches: list[dict]) -> str:
    head = ["<perceptionprogram>", "modality: point-detection", "granularity: pixels",
            'note: "Each item lists one correspondence: c in the left image, r in the right image '
            '(r has been redacted). Coordinates normalized to (0,0) upper left and (1000,1000) '
            'lower right."', "items:"]
    for i, m in enumerate(matches, 1):
        head += ["  - p: %d" % i,
                 "    c: [%d, %d]" % (round(m["c"][0]), round(m["c"][1])),
                 "    r: [?, ?]"]
    head.append("</perceptionprogram>")
    return "\n".join(head)


def answer_lines(matches: list[dict]) -> str:
    return "\n".join("p%d: [%d, %d]" % (i, round(m["r"][0]), round(m["r"][1]))
                     for i, m in enumerate(matches, 1))


def call(base: str, key: str, model: str, messages: list, max_tokens: int) -> tuple[str, dict]:
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    return d["choices"][0]["message"].get("content") or "", d.get("usage") or {}


def parse_xy(text: str) -> dict[int, tuple[float, float]]:
    out = {}
    for m in re.finditer(r"p?\s*(\d+)\s*[:：]\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", text):
        out[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("API_BASE", ""))
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--n", type=int, default=4, help="用几个图像对")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--min-disp", type=float, default=3.0, help="只留位移≥该值（对角线%%）")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--thr", type=float, default=2.0, help="准确率阈值（对角线%%）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not args.dry_run and (not key or not args.base_url):
        print("需要 API_KEY 与 --base-url", file=sys.stderr)
        return 2

    mpath = FIG6 / "matches.jsonl"
    if not mpath.exists():
        print("先跑 code/123_fig6_prepare.py", file=sys.stderr)
        return 2
    recs = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = load_subset("Visual_Correspondence")
    by_idx = {v: i for i, v in enumerate(df["idx"])}   # Series 迭代给的是值，不是行

    picks = []
    for r in recs:
        hi = [m for m in r["matches"] if m["disp"] >= args.min_disp]
        if len(hi) >= 10:
            picks.append((r, sorted(hi, key=lambda m: -m["disp"])[:args.topk]))
    picks = picks[:args.n]
    if len(picks) < 2:
        print("高位移匹配不足，放宽 --min-disp", file=sys.stderr)
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    icl_rec, icl_matches = picks[0]
    icl_im1 = to_pil(df.iloc[by_idx[icl_rec["idx"]]]["image_1"])
    icl_im2 = to_pil(df.iloc[by_idx[icl_rec["idx"]]]["image_2"])
    icl_msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": to_uri(annotate(icl_im1, icl_im2, icl_matches[:20]))}},
        {"type": "text", "text": redacted_pp(icl_matches[:20])}]},
        {"role": "assistant", "content": answer_lines(icl_matches[:20])}]

    rows = []
    for rec, matches in picks[1:]:
        i = by_idx[rec["idx"]]
        im1, im2 = to_pil(df.iloc[i]["image_1"]), to_pil(df.iloc[i]["image_2"])
        msgs = [{"role": "system", "content": SYS}] + icl_msgs + [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": to_uri(annotate(im1, im2, matches))}},
                {"type": "text", "text": redacted_pp(matches)}]}]
        if args.dry_run:
            print("%s: %d 条匹配，prompt 文本 %d 字符" % (
                rec["idx"], len(matches), len(msgs[-1]["content"][1]["text"])))
            continue
        t0 = time.time()
        try:
            text, usage = call(args.base_url, key, args.model, msgs, args.max_tokens)
        except urllib.error.HTTPError as e:
            text, usage = "", {"error": "%s" % e.code}
        except Exception as e:
            text, usage = "", {"error": repr(e)[:150]}
        pred = parse_xy(text)
        per = []
        for k, m in enumerate(matches, 1):
            truth = np.array(m["r"], float)
            c = np.array(m["c"], float)
            p = pred.get(k)
            err = float(np.linalg.norm(np.array(p, float) - truth) / DIAG * 100) if p else None
            per.append({"p": k, "disp": m["disp"], "err": err,
                        "naive_err": float(np.linalg.norm(c - truth) / DIAG * 100)})
        ok = [x["err"] is not None and x["err"] <= args.thr for x in per]
        row = {"idx": rec["idx"], "n": len(matches), "n_pred": len(pred),
               "acc_recon": sum(ok) / len(per) * 100,
               "acc_naive": sum(1 for x in per if x["naive_err"] <= args.thr) / len(per) * 100,
               "err_median": float(np.median([x["err"] for x in per if x["err"] is not None])) if pred else None,
               "sec": round(time.time() - t0, 1), "usage": usage, "per": per,
               "output_head": text[:400]}
        rows.append(row)
        print("[%s] n=%d pred=%d 重建acc=%.1f%% naive=%.1f%% 中位误差=%.1f%% %.0fs" % (
            rec["idx"], row["n"], row["n_pred"], row["acc_recon"], row["acc_naive"],
            row["err_median"] or -1, row["sec"]), flush=True)
        with (OUT / f"recon_{args.model}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if rows:
        print("\n== 汇总（阈值 %.1f%% 对角线）==" % args.thr)
        print("重建 P²  %.1f%%" % np.mean([r["acc_recon"] for r in rows]))
        print("Naive    %.1f%%" % np.mean([r["acc_naive"] for r in rows]))
        print("Oracle   100.0%% (=真值)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
