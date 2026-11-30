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

PROMPTS_INTERNVL = json.loads((ROOT / "data" / "prompts.json").read_text(encoding="utf-8"))
PROMPTS_QWEN = json.loads((ROOT / "data" / "prompts_qwen.json").read_text(encoding="utf-8"))

# 当前生效的提示词集（由 --prompt-set 在 main 里切换）。
# 上游 qwen3vl/*.py 用的是自带 system + icl_example（无大写警告、无逐 patch 复述指令）；
# internvl 的那套（含 "DO NOT USE THE MOTION..."）套给 Qwen3-VL-Thinking 会让它陷入
# "Wait, the problem says..." 的死循环、跑满 8192 token 仍不吐答案。默认必须用 qwen。
PROMPTS = PROMPTS_QWEN


def build_system(mode: str) -> str:
    if mode == "standard":
        # 上游 qwen4b_mvr.py 与 internvl 的 vanilla system 文本相同
        return VANILLA_SYSTEM
    if mode == "tool":
        if PROMPTS is PROMPTS_QWEN:
            return f"{PROMPTS['tool_mvr_system']}\n{PROMPTS['tool_mvr_icl']}"
        return f"{PROMPTS['SYSTEM_PROMPT_TOOL']}\n{PROMPTS['ICL_EXAMPLE_TOOL']}"
    if mode == "pp":
        if PROMPTS is PROMPTS_QWEN:
            return f"{PROMPTS['pp_mvr_system']}\n{PROMPTS['pp_mvr_icl']}"
        return f"{PROMPTS['SYSTEM_PROMPT_PP']}\n{PROMPTS['ICL_EXAMPLE_PP']}"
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
    ap.add_argument("--retry-null", action="store_true",
                    help="对未抽出答案的样本翻倍 token 预算重试（对齐上游 8192+retry）")
    ap.add_argument("--prompt-set", default="qwen", choices=["qwen", "internvl"],
                    help="用哪套提示词：qwen=上游 qwen3vl/*.py（默认、复刻口径），"
                         "internvl=上游 internvl/ 那套（仅作对照）")
    ap.add_argument("--out-suffix", default="",
                    help="结果文件名后缀，验证时用来避免覆盖正式结果")
    ap.add_argument("--idx-file", default="",
                    help="只跑文件里列出的 idx（每行一个），用于小样本验证")
    args = ap.parse_args()

    global PROMPTS
    PROMPTS = PROMPTS_QWEN if args.prompt_set == "qwen" else PROMPTS_INTERNVL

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
        out_path = RESULT_DIR / f"mvr_{args.model}_{mode}{args.out_suffix}.jsonl"
        only_ids: set[str] = set()
        if args.idx_file:
            only_ids = {ln.strip() for ln in
                        pathlib.Path(args.idx_file).read_text(encoding="utf-8").splitlines()
                        if ln.strip()}
            print(f"[{mode}] 限定 {len(only_ids)} 条 idx", flush=True)

        # 断点续跑：已有结果按 idx 跳过（5 天连续跑，必须做到逐条落盘）
        done_ids, rows = set(), []
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows.append(r)
                    done_ids.add(r["idx"])
            print(f"[{mode}] 续跑：已完成 {len(done_ids)} 条，跳过", flush=True)

        t0 = time.time()
        n_done_this_run = 0
        fout = open(out_path, "a", encoding="utf-8")

        def infer(i: int, budget: int) -> dict:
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
                                     max_new_tokens=budget)
            trimmed = [o[len(i_):] for i_, o in zip(inputs.input_ids, gen)]
            out = processor.batch_decode(trimmed, skip_special_tokens=True,
                                         clean_up_tokenization_spaces=False)[0]
            sec = time.time() - t_item
            pred = extract_choice(out, "AB")
            gold = str(s["answer"]).strip()
            rec = {
                "idx": idx, "mode": mode, "gold": gold, "pred": pred,
                "correct": pred == gold, "n_out_tokens": len(trimmed[0]),
                "sec": round(sec, 2), "question": s["question"], "output": out,
            }
            print(f"[{mode}] {len(done_ids)}/{n} {'OK ' if pred == gold else 'x  '} "
                  f"gold={gold} pred={pred} tokens={len(trimmed[0])} {sec:.1f}s",
                  flush=True)
            return rec

        for i in range(n):
            row_idx = str(df.iloc[i]["idx"])
            if row_idx in done_ids:
                continue
            if only_ids and row_idx not in only_ids:
                continue
            rec = infer(i, args.max_new_tokens)
            rows.append(rec)
            done_ids.add(rec["idx"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()          # 逐条落盘：断电也只丢一条
            n_done_this_run += 1
        fout.close()

        # ── 重试：撞 max_new_tokens 还没给出答案的，翻倍预算再来一次 ──
        # 注意：上游 qwen3vl/*.py 并没有重试，就是 8192 贪心跑一次。
        # 所以正式复刻时**不要**加 --retry-null；此选项仅用于排查。
        nulls = [r for r in rows if not r["pred"]]
        if nulls and args.retry_null:
            budget2 = args.max_new_tokens * 2
            print(f"[{mode}] {len(nulls)} 条未抽出答案，用 {budget2} tokens 重试", flush=True)
            pos = {str(df.iloc[i]["idx"]): i for i in range(n)}
            fixed = 0
            for r in nulls:
                i = pos.get(r["idx"])
                if i is None:
                    continue
                new = infer(i, budget2)
                if new["pred"]:
                    r.update(new)
                    fixed += 1
            with open(out_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"[{mode}] 重试补齐 {fixed}/{len(nulls)} 条", flush=True)

        acc = sum(r["correct"] for r in rows) / max(len(rows), 1)
        avg_tok = sum(r["n_out_tokens"] for r in rows) / max(len(rows), 1)
        secs = sorted(r["sec"] for r in rows)
        med = secs[len(secs) // 2] if secs else 0.0
        dt = time.time() - t0
        print(f"\n== {mode}: acc={acc:.2%} ({sum(r['correct'] for r in rows)}/{len(rows)}) "
              f"avg_tokens={avg_tok:.0f} 中位耗时={med:.1f}s "
              f"本轮 {n_done_this_run} 条 / {dt:.0f}s -> {out_path}\n", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
