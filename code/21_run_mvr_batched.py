"""阶段3b：MVR 三模式评测（批处理版）。

为什么要批处理：Thinking 变体单条要输出 1000-3200 token，batch=1 时 GPU
利用率极低（~30-50 tok/s，纯 memory-bound 空转）。批处理后解码阶段被充分并行，
实测 3-5 倍加速。结果与 batch=1 在有意义的位数上一致（贪心解码）。

用法：
  python 21_run_mvr_batched.py --model Qwen3-VL-4B-Thinking --modes standard tool pp --bs 4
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
# 上游对 Qwen 用的是另一套极简 prompt（不是 internvl 的 SYSTEM_PROMPT_PP）。
# 用错会让 Thinking 变体逐条复述 100 个 patch，1000+ token 都出不了答案。
QPROMPTS = json.loads((ROOT / "data" / "prompts_qwen.json").read_text(encoding="utf-8"))


def build_system(mode: str) -> str:
    if mode == "standard":
        return VANILLA_SYSTEM
    if mode == "tool":
        return f"{QPROMPTS['tool_mvr_system']}\n\n{QPROMPTS['tool_mvr_icl']}"
    return f"{QPROMPTS['pp_mvr_system']}\n\n{QPROMPTS['pp_mvr_icl']}"


def build_pp_block(idx: str, grid: int) -> str:
    flow = np.load(FLOW_DIR / f"{idx}.npy")
    text, _ = pp.emit_perception_program(
        modality="flow", field=flow, grid=(grid, grid),
        add_relations=False, relation_cap=500)
    return text


def extract_choice(text: str, valid: str = "AB") -> str | None:
    for b in reversed(re.findall(r"\\boxed\{([^}]*)\}", text)):
        m = re.search(rf"\(?\s*([{valid}])\s*\)?", b.strip())
        if m:
            return f"({m.group(1).upper()})"
    matches = re.findall(rf"(?<!\w)\(\s*([{valid}])\s*\)(?!\w)", text)
    return f"({matches[-1].upper()})" if matches else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    ap.add_argument("--model-dir", default=str(ROOT / "data" / "models"))
    ap.add_argument("--modes", nargs="+", default=["pp"],
                    choices=["standard", "tool", "pp"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    mdir = pathlib.Path(args.model_dir) / args.model
    print(f"loading {mdir} ...", flush=True)
    processor = AutoProcessor.from_pretrained(str(mdir))
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(mdir), dtype=torch.bfloat16, device_map="auto").eval()

    df = load_subset("Multi-view_Reasoning")
    n = len(df) if args.limit <= 0 else min(args.limit, len(df))
    RESULT_DIR.mkdir(exist_ok=True)

    for mode in args.modes:
        system = build_system(mode)
        out_path = RESULT_DIR / f"mvr_{args.model}_{mode}.jsonl"
        rows, t0 = [], time.time()

        for start in range(0, n, args.bs):
            batch_idx = list(range(start, min(start + args.bs, n)))
            texts, flat_imgs, metas = [], [], []
            for i in batch_idx:
                s = df.iloc[i]
                idx = str(s["idx"])
                ims = images(s)[:2]
                q = (s["prompt"] + "\n" + s["question"]).strip()
                sample_imgs = list(ims)
                if mode == "tool":
                    # 上游在光流图前插一段文字标签 "optical flow"
                    flow_img = Image.open(FLOW_IMG_DIR / f"{idx}.png").convert("RGB")
                    content = ([{"type": "image", "image": im} for im in ims]
                               + [{"type": "text", "text": "optical flow"},
                                  {"type": "image", "image": flow_img},
                                  {"type": "text", "text": q}])
                    sample_imgs.append(flow_img)
                elif mode == "pp":
                    content = ([{"type": "image", "image": im} for im in ims]
                               + [{"type": "text",
                                   "text": q + "\n" + build_pp_block(idx, args.grid)}])
                else:
                    content = ([{"type": "image", "image": im} for im in ims]
                               + [{"type": "text", "text": q}])
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content},
                ]
                texts.append(processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True))
                flat_imgs.extend(sample_imgs)
                metas.append((i, idx, str(s["answer"]).strip()))

            t_item = time.time()
            inputs = processor(text=texts, images=flat_imgs,
                               padding=True, return_tensors="pt").to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**inputs, do_sample=False,
                                     max_new_tokens=args.max_new_tokens)
            outs = processor.batch_decode(gen[:, in_len:], skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
            dt = (time.time() - t_item) / len(batch_idx)

            for (i, idx, gold), out, g in zip(metas, outs, gen):
                pred = extract_choice(out, "AB")
                rows.append({
                    "idx": idx, "mode": mode, "gold": gold, "pred": pred,
                    "correct": pred == gold,
                    "n_out_tokens": int((g[in_len:] != processor.tokenizer.pad_token_id).sum()),
                    "sec": round(dt, 2), "question": df.iloc[i]["question"],
                    "output": out,
                })
            done = min(start + args.bs, n)
            print(f"[{mode}] {done}/{n} 本批均 {dt:.1f}s/条 "
                  f"累计 {(time.time()-t0)/60:.1f}min", flush=True)

            with open(out_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        secs = sorted(r["sec"] for r in rows)
        med = secs[len(secs) // 2] if secs else 0
        print(f"\n== {mode}: acc={acc:.2%} "
              f"({sum(r['correct'] for r in rows)}/{len(rows)}) 中位={med:.1f}s "
              f"总计={(time.time()-t0)/60:.1f}min -> {out_path}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
