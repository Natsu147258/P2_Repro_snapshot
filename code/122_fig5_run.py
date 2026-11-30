"""Fig.5 运行：让 GPT 通道补写被涂掉的深度区间，并算 Kendall τ。

对应论文 Figure 5（GPT-5 Depth Modality Analysis）左图：
    "Kendall's Tau (y-axis) between ground-truth and GPT-5 Mini reconstructed P2
     decreases as the grid is refined (x-axis)."

输入由 `121_fig5_prepare.py` 生成。流程：
  5 个 ICL（图 + 残缺 P² → 完整 r 列表） + 目标（图 + 残缺 P²） → 模型输出 r 列表
  → 按格取 (min+max)/2 还原 P×P 深度图 → 与真值 patch mean 比 Kendall τ

用法（key 从环境变量读，绝不写文件）：
    export API_KEY=sk-xxx
    python code/122_fig5_run.py --base-url https://api.qiuqiutoken.net/v1 \
        --model gpt-6.2-sol --grids 3,10,16 --limit 12
    python code/122_fig5_run.py --dry-run          # 只打印首条 prompt 结构，不调 API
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
from PIL import Image
from scipy.stats import kendalltau

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG5 = ROOT / "data" / "derived" / "fig5"
OUT = ROOT / "results" / "fig5"

MAX_DIM = 448  # 论文未公开重建实验的图像分辨率，取与 InternVL 前端一致的 448

SYS = (
    "You are a precise visual measurement assistant. You will see an image and a perception "
    "program describing it as a grid of patches. Each patch has an id (p), a center coordinate "
    "(c), and a depth range (r). In the given program the depth ranges have been REDACTED and "
    "replaced with [?, ?]. Using the image, infer the depth range that each patch actually "
    "occupies. Depth is normalized so that 0 is the farthest and 1 is the nearest surface in "
    "the scene. Answer with one line per patch, exactly in the form `p1: [min, max]`, using "
    "3-4 decimal places, and nothing else."
)


def to_data_uri(img: Image.Image) -> str:
    w, h = img.size
    s = MAX_DIM / max(w, h)
    if s < 1:
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def call(base: str, key: str, model: str, messages: list, max_tokens: int,
         timeout: int = 180) -> tuple[str, dict]:
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        d = json.loads(resp.read().decode())
    return d["choices"][0]["message"].get("content") or "", d.get("usage") or {}


def parse_ranges(text: str, g: int) -> dict[int, tuple[float, float]]:
    """从输出里抠 `pN: [a, b]`；容忍 N: 与 p N 之类的变体。"""
    out = {}
    for m in re.finditer(r"p?\s*(\d+)\s*[:：]\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", text):
        p = int(m.group(1))
        a, b = float(m.group(2)), float(m.group(3))
        if 1 <= p <= g * g:
            out[p] = (min(a, b), max(a, b))
    return out


def tau_of(pred: dict[int, tuple[float, float]], truth_mean: list[float]) -> float | None:
    xs, ys = [], []
    for p, (a, b) in sorted(pred.items()):
        t = truth_mean[p - 1]
        if np.isnan(t):
            continue
        xs.append((a + b) / 2)
        ys.append(t)
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return float(kendalltau(xs, ys).statistic)


def build_messages(rec: dict, icl: list[dict], img_root: pathlib.Path) -> list:
    msgs = [{"role": "system", "content": SYS}]
    for ex in icl:  # icl 为空列表时即 zero-shot
        im = Image.open(img_root / ex["img"]).convert("RGB")
        ans = "\n".join("p%d: [%.4f, %.4f]" % (it["p"], it["r"][0], it["r"][1])
                        for it in ex["truth_items"])
        msgs.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": to_data_uri(im)}},
            {"type": "text", "text": ex["redacted_pp"]}]})
        msgs.append({"role": "assistant", "content": ans})
    im = Image.open(img_root / rec["img"]).convert("RGB")
    msgs.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": to_data_uri(im)}},
        {"type": "text", "text": rec["redacted_pp"]}]})
    return msgs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("API_BASE", ""))
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--grids", default="3,10,16")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--icl", type=int, default=-1,
                    help="用几个 ICL 示例；-1=用 icl.json 里全部，0=zero-shot")
    ap.add_argument("--tag", default="", help="输出文件名后缀，用于区分实验分支")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not args.dry_run and not key:
        print("缺少 API_KEY 环境变量", file=sys.stderr)
        return 2
    if not args.dry_run and not args.base_url:
        print("缺少 --base-url（或 API_BASE）", file=sys.stderr)
        return 2

    OUT.mkdir(parents=True, exist_ok=True)
    for g in [int(x) for x in args.grids.split(",")]:
        d = FIG5 / f"g{g}"
        recs = [json.loads(l) for l in (d / "items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        icl_all = json.loads((d / "icl.json").read_text(encoding="utf-8"))["examples"]
        # 评测集固定排除尾部那批 ICL 样本（无论 --icl 取几），保证各组样本完全相同
        eval_recs = recs[:-len(icl_all)] if len(icl_all) and len(recs) > len(icl_all) else recs
        icl = icl_all if args.icl < 0 else icl_all[:args.icl]
        if args.limit:
            eval_recs = eval_recs[:args.limit]

        suffix = args.tag or ("icl%d" % len(icl))
        out_path = OUT / f"g{g}_{args.model}_{suffix}.jsonl"
        done = set()
        if args.resume and out_path.exists():
            done = {json.loads(l)["qid"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}

        if args.dry_run:
            msgs = build_messages(eval_recs[0], icl, FIG5)
            print("grid %d: %d 条待跑，messages=%d 轮，首条 user 文本 %d 字符" % (
                g, len(eval_recs), len(msgs), len(msgs[-1]["content"][1]["text"])))
            continue

        taus, rows = [], []
        for i, rec in enumerate(eval_recs):
            if rec["qid"] in done:
                continue
            msgs = build_messages(rec, icl, FIG5)
            t0 = time.time()
            try:
                text, usage = call(args.base_url, key, args.model, msgs, args.max_tokens)
            except urllib.error.HTTPError as e:
                text, usage = "", {"error": "%s %s" % (e.code, e.read()[:200])}
            except Exception as e:  # 网络/超时
                text, usage = "", {"error": repr(e)[:200]}
            pred = parse_ranges(text, g)
            tau = tau_of(pred, rec["truth_mean"])
            if tau is not None:
                taus.append(tau)
            # 完整保存，便于事后换口径复算（上一版截 2000 字符，g16 根本无法离线重算）
            row = {"qid": rec["qid"], "grid": g, "n_pred": len(pred), "tau": tau,
                   "ranges": [[p, round(a, 5), round(b, 5)] for p, (a, b) in sorted(pred.items())],
                   "sec": round(time.time() - t0, 1), "usage": usage, "output": text}
            rows.append(row)
            ct = (usage or {}).get("completion_tokens")
            print("[g%d %d/%d] qid=%d pred=%d/%d ct=%s tau=%s %.0fs" % (
                g, i + 1, len(eval_recs), rec["qid"], len(pred), g * g,
                ct if ct is not None else "?",
                ("%.3f" % tau) if tau is not None else "None", row["sec"]), flush=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if taus:
            print("== grid %d: τ 均值 %.3f  中位 %.3f  n=%d ==" % (
                g, float(np.mean(taus)), float(np.median(taus)), len(taus)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
