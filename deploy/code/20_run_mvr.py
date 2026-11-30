"""阶段3：Multi-view Reasoning 三模式评测（Standard / Raw Tool / P²）。

忠实复刻上游 qwen3vl/ 的做法：
  Standard : 极简 system（"只输出 (A)"）+ 两张图，无 ICL
  Raw Tool : SYSTEM_PROMPT_TOOL + ICL_EXAMPLE_TOOL + 光流彩图
  P²       : SYSTEM_PROMPT_PP   + ICL_EXAMPLE_PP   + <perceptionprogram> 文本

prompt 全部从 data/prompts.json 读取（由 sync_prompts.py 从上游模块直接抽取）。

用法：
  python 20_run_mvr.py --model Qwen3-VL-2B-Instruct --modes standard pp --limit 30
  python 20_run_mvr.py --model Qwen3-VL-2B-Instruct --modes standard tool pp
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import p2_generator as pp  # noqa: E402
from blink_data import images, load_subset  # noqa: E402

FLOW_DIR = ROOT / "data" / "derived" / "flow"
FLOW_IMG_DIR = ROOT / "data" / "derived" / "flow_img"
RESULT_DIR = ROOT / "results"

VANILLA_SYSTEM = (
    "You are an oracle answering multiple-choice questions about images. "
    "In your answer, only output the letter enclosed by parenthesis---i.e. (A)---"
    "without any prose."
)

PROMPTS = json.loads((ROOT / "data" / "prompts.json").read_text(encoding="utf-8"))


def build_system(mode: str) -> str:
    if mode == "standard":
        return VANILLA_SYSTEM
    if mode == "tool":
        return f"{PROMPTS['SYSTEM_PROMPT_TOOL']}\n\n{PROMPTS['ICL_EXAMPLE_TOOL']}"
    if mode == "pp":
        return f"{PROMPTS['SYSTEM_PROMPT_PP']}\n\n{PROMPTS['ICL_EXAMPLE_PP']}"
    raise ValueError(mode)


def build_pp_block(idx: str, grid: int) -> str:
    flow_path = FLOW_DIR / f"{idx}.npy"
    flow = np.load(flow_path)
    text, _ = pp.emit_perception_program(
        modality="flow", field=flow, grid=(grid, grid),
        add_relations=False, relation_cap=500)
    return text


def extract_choice(text: str, valid: str = "AB") -> str | None:
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    for b in reversed(boxed):
        m = re.search(rf"\(?\s*([{valid}])\s*\)?", b.strip())
        if m:
            return f"({m.group(1).upper()})"
    matches = re.findall(rf"(?<!\w)\(\s*([{valid}])\s*\)(?!\w)", text)
    return f"({matches[-1].upper()})" if matches else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-2B-Instruct")
    ap.add_argument("--model-dir", default=str(ROOT / "data" / "models"))
    ap.add_argument("--modes", nargs="+", default=["standard", "pp"],
                    choices=["standard", "tool", "pp"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    mdir = pathlib.Path(args.model_dir) / args.model
    print(f"loading {mdir} ...")
    processor = AutoProcessor.from_pretrained(str(mdir))
    kwargs = dict(dtype="auto", device_map="auto")
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs = dict(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True), device_map="auto")
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(mdir), **kwargs).eval()

    df = load_subset("Multi-view_Reasoning")
    n = len(df) if args.limit <= 0 else min(args.limit, len(df))
    RESULT_DIR.mkdir(exist_ok=True)

    for mode in args.modes:
        system = build_system(mode)
        out_path = RESULT_DIR / f"mvr_{args.model}_{mode}.jsonl"
        rows, t0 = [], time.time()
        for i in range(n):
            s = df.iloc[i]
            idx = str(s["idx"])
            imgs = images(s)[:2]
            question_text = (s["prompt"] + "\n" + s["question"]).strip()

            if mode == "tool":
                tool_img = Image.open(FLOW_IMG_DIR / f"{idx}.png").convert("RGB")
                imgs = imgs + [tool_img]
                user_text = question_text
            elif mode == "pp":
                user_text = question_text + "\n" + build_pp_block(idx, args.grid)
            else:
                user_text = question_text

            messages = [
                {"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content":
                    [{"type": "image", "image": im} for im in imgs]
                    + [{"type": "text", "text": user_text}]},
            ]
            t_item = time.time()
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen = model.generate(**inputs, do_sample=False,
                                     max_new_tokens=args.max_new_tokens)
            trimmed = [o[len(i_):] for i_, o in zip(inputs.input_ids, gen)]
            out = processor.batch_decode(trimmed, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            sec = time.time() - t_item
            pred = extract_choice(out, "AB")
            gold = str(s["answer"]).strip()
            rows.append({
                "idx": idx, "mode": mode, "gold": gold, "pred": pred,
                "correct": pred == gold, "n_out_tokens": len(trimmed[0]),
                "sec": round(sec, 2), "question": s["question"], "output": out,
            })
            mark = "OK " if pred == gold else "x  "
            print(f"[{mode}] {i+1}/{n} {mark} gold={gold} pred={pred} "
                  f"tokens={len(trimmed[0])} {sec:.1f}s", flush=True)

        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        avg_tok = sum(r["n_out_tokens"] for r in rows) / max(len(rows), 1)
        secs = sorted(r["sec"] for r in rows)
        med = secs[len(secs) // 2] if secs else 0.0
        dt = time.time() - t0
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n== {mode}: acc={acc:.2%} ({sum(r['correct'] for r in rows)}/{len(rows)}) "
              f"avg_tokens={avg_tok:.0f} 中位耗时={med:.1f}s 总计={dt:.0f}s "
              f"-> {out_path}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
