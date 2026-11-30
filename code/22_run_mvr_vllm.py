"""22_run_mvr_vllm.py — MVR 的 vLLM 版 runner（加速用，结果需与 transformers 版逐条对比）

存在意义：transformers 下 Qwen3-VL-4B-Thinking 单条 60–200 秒，
346 条深度任务要跑十几小时。vLLM 有 paged attention + 连续批处理，通常快 3–4 倍。

**这个脚本产出的结果不能直接进复刻表**，必须先做一致性校验：
同一批 idx，vllm 与 transformers 的 pred 必须逐条相同，才允许用它跑全量。

用法：
  python 22_run_mvr_vllm.py --model Qwen3-VL-4B-Thinking --mode pp --limit 10
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path("/root/autodl-tmp/p2")
sys.path.insert(0, str(ROOT / "code"))

import numpy as np                       # noqa: E402
from PIL import Image                    # noqa: E402

import p2_generator as p2g               # noqa: E402
from blink_data import images, load_subset   # noqa: E402

FLOW_DIR = ROOT / "data" / "derived" / "flow"
FLOW_IMG_DIR = ROOT / "data" / "derived" / "flow_img"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "data" / "models"

VANILLA_SYSTEM = (
    "You are an oracle answering multiple-choice questions about images. "
    "In your answer, only output the letter enclosed by parenthesis---i.e. (A)---"
    "without any prose.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    ap.add_argument("--mode", default="pp", choices=["standard", "tool", "pp"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--out-suffix", default="_vllm")
    args = ap.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    mpath = str(MODEL_DIR / args.model)
    proc = AutoProcessor.from_pretrained(mpath)
    prompts_json = json.loads((ROOT / "data" / "prompts_qwen.json").read_text(encoding="utf-8"))

    if args.mode == "standard":
        system = VANILLA_SYSTEM
    elif args.mode == "tool":
        system = f"{prompts_json['tool_mvr_system']}\n{prompts_json['tool_mvr_icl']}"
    else:
        system = f"{prompts_json['pp_mvr_system']}\n{prompts_json['pp_mvr_icl']}"

    df = load_subset("Multi-view_Reasoning", "val")
    n = min(args.limit, len(df)) if args.limit else len(df)

    requests, metas = [], []
    for i in range(n):
        row = df.iloc[i]
        idx = str(row["idx"])
        imgs = images(row)[:2]
        q = (str(row["prompt"]) + "\n" + str(row["question"])).strip()

        if args.mode == "tool":
            imgs = imgs + [Image.open(FLOW_IMG_DIR / f"{idx}.png").convert("RGB")]
            user_text = q
        elif args.mode == "pp":
            flow = np.load(FLOW_DIR / f"{idx}.npy")
            pp_text, _ = p2g.emit_perception_program(
                modality="flow", field=flow, grid=(args.grid, args.grid),
                add_relations=False, relation_cap=500)
            user_text = q + "\n" + pp_text
        else:
            user_text = q

        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": im} for im in imgs]
                 + [{"type": "text", "text": user_text}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        requests.append({"prompt": text, "multi_modal_data": {"image": imgs}})
        metas.append((idx, str(row["answer"]).strip()))

    llm = LLM(model=mpath, max_model_len=args.max_model_len,
              limit_mm_per_prompt={"image": 3}, dtype="bfloat16")
    sp = SamplingParams(temperature=0.0, max_tokens=8192)

    outs = llm.generate(requests, sp)
    out_path = RESULT_DIR / f"mvr_{args.model}_{args.mode}{args.out_suffix}.jsonl"
    ok = 0
    import re
    for (idx, gold), o in zip(metas, outs):
        txt = o.outputs[0].text
        m = re.findall(r"(?<!\w)\(\s*([AB])\s*\)(?!\w)", txt)
        pred = f"({m[-1]})" if m else None
        rec = {"idx": idx, "gold": gold, "pred": pred, "correct": pred == gold,
               "output": txt, "n_out_tokens": len(o.outputs[0].token_ids)}
        ok += rec["correct"]
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"== {args.mode}: {ok}/{n} = {100*ok/max(n,1):.2f}% -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
