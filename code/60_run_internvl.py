"""60_run_internvl.py — InternVL3.5 的 MVR 三模式 runner。

严格复用上游 upstream/internvl/icl_internvl3_blink.py 的调用路径，
而不是自己重写图像处理，避免"看起来一样、实际不一样"：

  - MAX_NEW_TOKENS=4600、greedy(do_sample=False, num_beams=1)
  - FORCE_THINK_AFTER=4096：用上游 ThinkClosingLogitsProcessor 强制吐出 </think>，
    否则思维链会吃掉整个预算（Qwen 那边已经吃过这个亏）
  - dynamic_preprocess(image_size=448, max_num=12, use_thumbnail=True)
  - standard : "<image>\\n<image>\\n" + q
  - tool     : "<image>\\n<image>\\n\\nOptical flow:\\n<image>\\n\\n" + q
  - pp       : q + "\\n" + <perceptionprogram> + "\\n<image>\\n<image>"

唯一偏离：use_flash_attn=True。云机未装 flash-attn（编译成本高），
InternVL 会退回 sdpa，数值差异可忽略，但要在台账里标注。

用法：
  python 60_run_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO --modes pp --limit 5
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path("/root/autodl-tmp/p2")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "upstream" / "internvl"))

import numpy as np                      # noqa: E402
import torch                            # noqa: E402
from PIL import Image                   # noqa: E402

import p2_generator as p2g              # noqa: E402
from blink_data import images, load_subset  # noqa: E402

FLOW_DIR = ROOT / "data" / "derived" / "flow"
FLOW_IMG_DIR = ROOT / "data" / "derived" / "flow_img"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "data" / "models" / "ivl"

# 上游 icl_internvl3_blink.py 的常量
MAX_NEW_TOKENS = 4600
FORCE_THINK_AFTER = 4096
GEN_CONFIG = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)


def build_pp_text(idx: str, grid: int) -> str:
    flow = np.load(FLOW_DIR / f"{idx}.npy")
    text, _ = p2g.emit_perception_program(
        modality="flow", field=flow, grid=(grid, grid),
        add_relations=False, relation_cap=500)
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    # 上游 icl_internvl3_blink.py 指定的正是 -MPO 版；普通版没有 MPO 微调，
    # 实测 P² 只有 49.6%（论文 69.17），别再用普通版
    ap.add_argument("--model", default="OpenGVLab/InternVL3_5-2B-MPO")
    ap.add_argument("--modes", default="pp")
    ap.add_argument("--problem", default="multi_view_reasoning",
                    help="PromptLoader 的 problem 名（决定 system/ICL 取哪套）")
    ap.add_argument("--subset", default="Multi-view_Reasoning")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch", type=int, default=1,
                    help="上游是 BATCH_SIZE=8，但 3090 上实测批 8 慢 2.3 倍且 3/8 条预测翻转、准确率更低（padding 副作用），故默认 1；仅在 48G 卡上可试 8")
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    from icl_internvl3_blink import build_transform, dynamic_preprocess, extract_choice
    from ml_utils.utils import batch_chat_multi_image
    from prompts import PromptLoader

    path = MODEL_DIR / args.model
    print(f"loading {path}", flush=True)
    model = AutoModel.from_pretrained(
        str(path), dtype=torch.bfloat16, load_in_8bit=False,
        low_cpu_mem_usage=True, use_flash_attn=True,
        trust_remote_code=True, device_map="auto").eval()
    # 某些 InternVL 分支在无 flash-attn 时会忽略 dtype 参数退到 fp32（实测 2B 占 14.4GiB），
    # 这里强制转一次，并打印真实 dtype 与显存占用以便核对
    model = model.to(torch.bfloat16)
    print(f"dtype={next(model.parameters()).dtype} "
          f"cuda_alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, use_fast=False)

    loader = PromptLoader(problem=args.problem)
    df = load_subset(args.subset, "val")
    transform = build_transform(input_size=448)
    tag = args.model.split("/")[-1]

    for mode in args.modes.split(","):
        # 上游 InternVL 里 standard 模式叫 "cot"（cot / tool / pp 三档）
        system = loader.get_system_prompt("cot" if mode == "standard" else mode)
        if mode in ("pp", "tool"):
            system = f"{system}\n\n{loader.get_icl_example(mode)}"
        model.system_message = system

        out_path = RESULT_DIR / f"mvr_{tag}_{mode}{args.out_suffix}.jsonl"
        done = set()
        if args.resume and out_path.exists():
            for line in out_path.read_text().splitlines():
                if line.strip():
                    done.add(json.loads(line)["idx"])

        n = min(args.limit, len(df)) if args.limit else len(df)
        ok = 0
        # 上游 icl_internvl3_blink.py:26 BATCH_SIZE = 8，本 runner 早期是 batch=1
        # （慢 6-8 倍，且偏离上游生成条件）。这里按上游批大小分组，OOM 时自动降到 1。
        bs = max(1, int(getattr(args, "batch", 8)))
        i = 0
        while i < n:
            chunk = []
            while i < n and len(chunk) < bs:
                row = df.iloc[i]
                idx = str(row["idx"])
                i += 1
                if idx in done:
                    continue
                imgs = images(row)[:2]
                q = (str(row["prompt"]) + "\n" + str(row["question"])).strip()
                gold = str(row["answer"]).strip()

                pv1 = torch.stack([transform(im) for im in
                                   dynamic_preprocess(imgs[0], image_size=448,
                                                      use_thumbnail=True, max_num=12)])
                pv2 = torch.stack([transform(im) for im in
                                   dynamic_preprocess(imgs[1], image_size=448,
                                                      use_thumbnail=True, max_num=12)])

                if mode == "standard":
                    prompt = f"<image>\n<image>\n{q}"
                    pvs, npl = [pv1, pv2], [pv1.size(0), pv2.size(0)]
                elif mode == "tool":
                    flow_im = Image.open(FLOW_IMG_DIR / f"{idx}.png").convert("RGB")
                    pvt = torch.stack([transform(im) for im in
                                       dynamic_preprocess(flow_im, image_size=448,
                                                          use_thumbnail=True, max_num=12)])
                    prompt = f"<image>\n<image>\n\nOptical flow:\n<image>\n\n{q}"
                    pvs = [pv1, pv2, pvt]
                    npl = [pv1.size(0), pv2.size(0), pvt.size(0)]
                else:  # pp
                    prompt = f"{q}\n{build_pp_text(idx, args.grid)}\n<image>\n<image>"
                    pvs, npl = [pv1, pv2], [pv1.size(0), pv2.size(0)]
                chunk.append({"idx": idx, "gold": gold, "prompt": prompt,
                              "pvs": pvs, "npl": npl})
            if not chunk:
                continue

            t1 = time.time()
            resps = None
            try:
                pixel_values = torch.cat([p for c in chunk for p in c["pvs"]],
                                         dim=0).to(torch.bfloat16).cuda()
                resps = batch_chat_multi_image(
                    model, tok, pixel_values, [c["prompt"] for c in chunk],
                    [c["npl"] for c in chunk], GEN_CONFIG,
                    think_closing_tokens=FORCE_THINK_AFTER)
            except Exception as e:
                print(f"[{mode}] 批 {len(chunk)} 失败 {type(e).__name__}: "
                      f"{str(e)[:160]}；降级逐条", flush=True)
                torch.cuda.empty_cache()
                resps = []
                for c in chunk:
                    try:
                        pv = torch.cat(c["pvs"], dim=0).to(torch.bfloat16).cuda()
                        r = batch_chat_multi_image(
                            model, tok, pv, [c["prompt"]], [c["npl"]], GEN_CONFIG,
                            think_closing_tokens=FORCE_THINK_AFTER)[0]
                    except Exception as e2:
                        print(f"[{mode}] {c['idx']} ERR {type(e2).__name__}", flush=True)
                        r = ""
                    resps.append(r)
            sec = (time.time() - t1) / max(len(chunk), 1)

            for c, resp in zip(chunk, resps):
                pred = extract_choice(resp, problem=args.problem)
                rec = {"idx": c["idx"], "mode": mode, "gold": c["gold"], "pred": pred,
                       "correct": pred == c["gold"], "sec": round(sec, 1),
                       "batch": len(chunk), "output": resp}
                ok += rec["correct"]
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{mode}] {c['idx']} {'OK ' if rec['correct'] else 'x  '} "
                      f"gold={c['gold']} pred={pred} {sec:.1f}s/b "
                      f"(批{len(chunk)})", flush=True)

        print(f"== {mode}: {ok}/{n} = {100*ok/max(n,1):.2f}% -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
