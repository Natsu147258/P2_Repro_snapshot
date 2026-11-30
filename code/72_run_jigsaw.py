"""Jigsaw 三模式 runner —— 复刻上游 qwen3vl/icl_qwen4b_{pp,tool}_jigsaw.py 与 qwen4b_jigsaw.py。

三模式的差别（全部照抄上游，不自创）：
  standard : 3 张图（主图 + 候选A + 候选B），system 用 qwen4b_jigsaw.py 那句
  pp       : 同上 3 张图，user 文本追加 <perceptionprogram> 块，system 换成
             icl_qwen4b_pp_jigsaw.py 的 system+icl（含举例）
  tool     : 5 张图（主图 + A + B + 试拼A + 试拼B），system 用
             icl_qwen4b_tool_jigsaw.py 的 system+icl

试拼图（stitched）就是论文说的 raw tool：
  "the two images corresponding to trial-and-error of the two candidates
   (i.e. tentative images with bottom right corners overlaid with the candidate
   completions)" —— 把候选块贴到主图右下角缺口处，PIL paste 即可。

生成参数对齐上游：贪心、max_new_tokens=8192、最多 3 次重试且 token 翻倍（cap 32768）。
注意与 MVR 不同：MVR 上游无重试，Jigsaw 上游明确有，故此处保留。

用法：
  python code/72_run_jigsaw.py --model Qwen3-VL-4B-Thinking --modes pp,tool,standard
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import time

import pandas as pd
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
PP_PATH = ROOT / "data/derived/jigsaw/jigsaw_pp.jsonl"

STRICT = re.compile(r"(?<!\w)\(\s*([ABCDEabcde])\s*\)(?!\w)")

SYS_STANDARD = (
    "You are an oracle answering multiple-choice questions about images. "
    "In your answer, only output the letter enclosed by parenthesis---i.e. (A)---"
    "without any prose."
)

SYS_PP = """
        You are an oracle answering multiple-choice questions about images. You will receive extra visual information or instructions in textual format to assist you in answering. They will be enclosed in <perceptionprogram></perceptionprogram> tags. Use this information as much as possible to get more precise answers. When answering, only output the letter enclosed by parenthesis---i.e. (A)---without any prose.
    """

ICL_PP = """
        You are given an image with the lower-right corner missing, two candidate pieces, and a <perceptionprogram> block listing compatibility on the left and top borders of the hole. Decide which candidate fits:
        (A) the second image  (B) the third image

        One demonstrative example of how to use perception program to solve a certain problem is given below.

        Images: (main image with missing corner, candidates A & B)
        Perception: For this particular example, candidate B has higher average (average of left and top borders) similarity, indicating that (B) is correct answer.
        Answer: (B)

        Important Note: The answer above belongs to the example and must not be copied.
        You will now receive a new question. For it compute your own choice and output the answer.
    """

SYS_TOOL = """
        You are an oracle answering multiple-choice questions about images. You are also given two stitched outputs where each missing part is filled in. Use all the images as much as possible to answer. In your answer, only output the letter enclosed by parenthesis---i.e. (A)---without any prose.
    """

ICL_TOOL = """
        You are given an image with the lower-right corner missing, two candidate pieces, and two stitched previews showing how each candidate would look if placed in the missing spot. Decide which candidate fits best with the original image.
        (A) the second image  (B) the third image

        One example of how to use the stitched previews to solve the problem is given below.

        Images: (main image with missing corner, candidates A & B, and two stitched previews)
        Tool output example: the second stitched image (with candidate B) aligns perfectly with the skyline and perspective.
        Answer: (B)

        Important Note: The answer above belongs to the example and must not be copied.
        You will now receive a new question. For it compute your own choice and output the answer.
    """


def extract_choice(text: str) -> str | None:
    m = STRICT.findall(text or "")
    return "(%s)" % m[-1].upper() if m else None


def to_img(rec) -> Image.Image:
    return Image.open(io.BytesIO(rec["bytes"])).convert("RGB")


def stitch(main: Image.Image, piece: Image.Image) -> Image.Image:
    """把候选块贴到主图右下角缺口（缺口尺寸恰等于候选块）。"""
    out = main.copy()
    W, H = out.size
    w, h = piece.size
    out.paste(piece, (W - w, H - h))
    return out


def load_pp() -> dict[str, str]:
    d = {}
    if PP_PATH.exists():
        for line in PP_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                d[r["idx"]] = r["pp"]
    return d


def build_messages(s: pd.Series, mode: str, ppm: dict[str, str]):
    q = (s["prompt"] + "\n" + s["question"]).strip()
    i1, i2, i3 = to_img(s["image_1"]), to_img(s["image_2"]), to_img(s["image_3"])

    if mode == "pp":
        block = ppm.get(str(s["idx"]))
        if block is None:
            raise KeyError(f"缺 PP 文本: {s['idx']}")
        system = "\n".join([SYS_PP, ICL_PP])
        imgs = [i1, i2, i3]
        text = "\n".join([q, block])
    elif mode == "tool":
        system = "\n".join([SYS_TOOL, ICL_TOOL])
        imgs = [i1, i2, i3, stitch(i1, i2), stitch(i1, i3)]
        text = q
    else:
        system = SYS_STANDARD
        imgs = [i1, i2, i3]
        text = q

    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content":
            [{"type": "image", "image": im} for im in imgs]
            + [{"type": "text", "text": text}]},
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    ap.add_argument("--model-dir", default=str(ROOT / "data/models"))
    ap.add_argument("--modes", default="pp,tool,standard")
    ap.add_argument("--parquet", default="data/parquet/Jigsaw_val.parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-retry", action="store_true", help="关闭上游的 3 次重试（仅作对照）")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    args = ap.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if len(modes) != len(set(modes)):
        raise SystemExit(f"modes 有重复: {args.modes}")
    print(f"[jigsaw] modes={modes}（若与预期不符请检查逗号分隔）", flush=True)

    df = pd.read_parquet(ROOT / args.parquet)
    if args.limit:
        df = df.head(args.limit)
    ppm = load_pp()
    print(f"[jigsaw] {len(df)} 条, PP 文本 {len(ppm)} 条", flush=True)

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    mdir = pathlib.Path(args.model_dir) / args.model
    print(f"loading {mdir} ...", flush=True)
    processor = AutoProcessor.from_pretrained(str(mdir))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(mdir), dtype="auto", device_map="auto").eval()

    RESULT_DIR.mkdir(exist_ok=True)
    for mode in modes:
        out_path = RESULT_DIR / f"jigsaw_{args.model}_{mode}.jsonl"
        done: set[str] = set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(json.loads(line)["idx"])
            print(f"[{mode}] 续跑：已完成 {len(done)} 条", flush=True)

        fout = open(out_path, "a", encoding="utf-8")
        t0 = time.time()
        for i in range(len(df)):
            s = df.iloc[i]
            idx = str(s["idx"])
            if idx in done:
                continue
            messages = build_messages(s, mode, ppm)
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)

            tries = 1 if args.no_retry else 3
            budget = args.max_new_tokens
            out, ntok, attempt = "", 0, 0
            while attempt < tries:
                attempt += 1
                t_item = time.time()
                with torch.inference_mode():
                    gen = model.generate(**inputs, do_sample=False,
                                         max_new_tokens=budget)
                trimmed = [o[len(x):] for x, o in zip(inputs.input_ids, gen)]
                out = processor.batch_decode(
                    trimmed, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)[0]
                ntok = len(trimmed[0])
                if extract_choice(out):
                    break
                budget = min(budget * 2, 32768)
            sec = time.time() - t_item

            pred = extract_choice(out)
            gold = str(s["answer"]).strip()
            rec = {"idx": idx, "mode": mode, "gold": gold, "pred": pred,
                   "correct": pred == gold, "n_out_tokens": ntok,
                   "attempt": attempt, "max_new_tokens": budget,
                   "sec": round(sec, 2), "question": s["question"], "output": out}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            el = time.time() - t0
            print(f"[{mode}] {len(done)+1}/{len(df)} {'OK ' if pred == gold else 'x  '} "
                  f"gold={gold} pred={pred} tok={ntok} try={attempt} "
                  f"{sec:.1f}s eta={el/(len(done)+1)*(len(df)-len(done)-1)/3600:.1f}h",
                  flush=True)
            done.add(idx)
        fout.close()

        rows = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if rows:
            acc = sum(r["correct"] for r in rows) / len(rows)
            cap = sum(1 for r in rows if r["n_out_tokens"] >= 8192)
            print(f"[{mode}] 完成 {len(rows)} 条 准确率 {acc:.4f} 撞顶 {cap}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
