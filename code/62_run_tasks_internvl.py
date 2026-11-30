"""62_run_tasks_internvl.py — InternVL3.5 的 BLINK 四任务（Jigsaw / VisCorr / Semantic / ObjLoc）runner。

与 60_run_internvl.py（MVR）同一套骨架：复用上游 `batch_chat_multi_image`
+ `ThinkClosingLogitsProcessor`（FORCE_THINK_AFTER=4096），MAX_NEW_TOKENS=4600，
贪心解码。prompt 模板逐字取自上游：

  icl_internvl3_blink.py:244-390（call_internvl3_batch）
  eval_config/raw_tool_config/{jigsaw,visual_correspondence,
                              semantic_correspondence,object_localization}.json

图像顺序（上游据此拼 <image> 标签）：
  cot  : image_1 [, image_2 [, image_3]]                 + q
  tool : jigsaw  3 原图 + 试拼 A + 试拼 B
         objloc  image_1 + detections 可视化
         viscorr image_1 + image_2 + correspondence map
         semantic image_1 + image_2 + similarity map
  pp   : q + P² + <image>×n

P² 用 **InternVL 侧**生成的文本（`data/derived/tasks_ivl/`，code/84 产出），
与 Qwen 侧那份不同：点块写法 `(x, y)` + 4 空格分组，note 缩进也不同。
各模型行用各自上游副本，才是逐字复刻。

用法：
  python 62_run_tasks_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO \
      --tasks Jigsaw --modes pp --limit 3
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(os.environ.get("P2_ROOT", "/root/autodl-tmp/p2"))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "upstream" / "internvl"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

PARQ = ROOT / "data" / "parquet"
DERIVED = ROOT / "data" / "derived"
TASKDIR = DERIVED / "tasks_ivl"
JIGDIR = DERIVED / "jigsaw"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "data" / "models" / "ivl"

MAX_NEW_TOKENS = 4600
FORCE_THINK_AFTER = 4096
GEN_CONFIG = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)

TASKS = {
    "Jigsaw": dict(problem="jigsaw", nimg=3, raw=None,
                   tool_tpl="Main image with missing corner\n<image>\nCandidate A\n<image>\n"
                            "Candidate B\n<image>\nStitched preview with candidate A\n<image>\n"
                            "Stitched preview with candidate B\n<image>\n"),
    "Object_Localization": dict(problem="object_localization", nimg=1, raw="llmdet_tiny",
                                tool_tpl="Target image\n<image>\nDetections\n<image>\n"),
    "Semantic_Correspondence": dict(problem="semantic_correspondence", nimg=2, raw="dift_sd21",
                                    tool_tpl="Source\n<image>\nTarget\n<image>\n"
                                             "Semantic similarity map\n<image>\n"),
    "Visual_Correspondence": dict(problem="visual_correspondence", nimg=2, raw="loftr_outdoor_768",
                                  tool_tpl="Image 1\n<image>\nImage 2\n<image>\n"
                                           "Here is a map of correspondences to assist you\n<image>\n"),
}


def load_pp(task: str) -> dict:
    out = {}
    for line in (TASKDIR / f"{task}_inputs.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["idx"]] = r.get("pp") or ""
    return out


def to_pil(cell):
    if isinstance(cell, dict):
        return Image.open(__import__("io").BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(__import__("io").BytesIO(cell)).convert("RGB")


def tool_paths(task: str, idx: str) -> list[pathlib.Path]:
    if task == "Jigsaw":
        d = JIGDIR / "tool"
        return [d / f"{idx}_img1.png", d / f"{idx}_img2.png"]
    d = DERIVED / TASKS[task]["raw"] / "raw_tool"
    return [d / f"{idx}.png"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OpenGVLab/InternVL3_5-2B-MPO")
    ap.add_argument("--tasks", default="Jigsaw,Object_Localization,"
                                       "Semantic_Correspondence,Visual_Correspondence")
    ap.add_argument("--modes", default="pp")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1,
                    help="上游是 BATCH_SIZE=8，但 3090 上实测批 8 慢 2.3 倍且 3/8 条预测翻转、准确率更低（padding 副作用），故默认 1；仅在 48G 卡上可试 8")
    ap.add_argument("--resume", action="store_true")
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
    model = model.to(torch.bfloat16)
    print(f"dtype={next(model.parameters()).dtype} "
          f"cuda_alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, use_fast=False)

    transform = build_transform(input_size=448)
    tag = args.model.split("/")[-1]

    def prep(im):
        return torch.stack([transform(x) for x in
                            dynamic_preprocess(im, image_size=448,
                                               use_thumbnail=True, max_num=12)])

    for task in args.tasks.split(","):
        cfg = TASKS[task]
        problem = cfg["problem"]
        loader = PromptLoader(problem=problem)
        df = pd.read_parquet(PARQ / f"{task}_val.parquet")
        pp_map = load_pp(task)

        for mode in args.modes.split(","):
            sys_mode = "cot" if mode == "standard" else mode
            system = loader.get_system_prompt(sys_mode)
            if sys_mode in ("pp", "tool"):
                system = f"{system}\n\n{loader.get_icl_example(sys_mode)}"
            model.system_message = system

            out_path = RESULT_DIR / f"task_{task}_{tag}_{mode}.jsonl"
            done = set()
            if args.resume and out_path.exists():
                for line in out_path.read_text().splitlines():
                    if line.strip():
                        done.add(json.loads(line)["idx"])

            n = min(args.limit, len(df)) if args.limit else len(df)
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
                    q = str(row["prompt"]) + "\n" + str(row["question"])
                    q = q.strip()
                    gold = str(row["answer"]).strip()

                    pvs = []
                    for k in range(cfg["nimg"]):
                        pvs.append(prep(to_pil(row[f"image_{k+1}"])))

                    if mode == "pp":
                        pp_text = pp_map.get(idx)
                        if not pp_text:
                            print(f"[{task}/{mode}] {idx} 缺 P²，跳过", flush=True)
                            continue
                        prompt = f"{q}\n{pp_text}\n" + "<image>\n" * cfg["nimg"]
                    elif mode == "tool":
                        for p in tool_paths(task, idx):
                            pvs.append(prep(Image.open(p).convert("RGB")))
                        prompt = f"{cfg['tool_tpl']}{q}"
                    else:
                        prompt = "<image>\n" * cfg["nimg"] + q

                    npl = [pv.size(0) for pv in pvs]
                    chunk.append({"idx": idx, "gold": gold, "prompt": prompt,
                                  "pvs": pvs, "npl": npl})
                if not chunk:
                    continue

                t1 = time.time()
                try:
                    pixel_values = torch.cat([p for c in chunk for p in c["pvs"]],
                                             dim=0).to(torch.bfloat16).cuda()
                    resps = batch_chat_multi_image(
                        model, tok, pixel_values, [c["prompt"] for c in chunk],
                        [c["npl"] for c in chunk], GEN_CONFIG,
                        think_closing_tokens=FORCE_THINK_AFTER)
                except Exception as e:  # noqa: BLE001
                    print(f"[{task}/{mode}] 批 {len(chunk)} 失败 {type(e).__name__}: "
                          f"{str(e)[:140]}；降级逐条", flush=True)
                    torch.cuda.empty_cache()
                    resps = []
                    for c in chunk:
                        try:
                            pv = torch.cat(c["pvs"], dim=0).to(torch.bfloat16).cuda()
                            r = batch_chat_multi_image(
                                model, tok, pv, [c["prompt"]], [c["npl"]], GEN_CONFIG,
                                think_closing_tokens=FORCE_THINK_AFTER)[0]
                        except Exception as e2:  # noqa: BLE001
                            print(f"[{task}/{mode}] {c['idx']} ERR "
                                  f"{type(e2).__name__}", flush=True)
                            r = ""
                        resps.append(r)
                sec = (time.time() - t1) / max(len(chunk), 1)

                for c, resp in zip(chunk, resps):
                    pred = extract_choice(resp, problem=problem)
                    rec = {"idx": c["idx"], "task": task, "mode": mode,
                           "gold": c["gold"], "pred": pred,
                           "correct": bool(pred) and pred == c["gold"],
                           "batch": len(chunk), "sec": round(sec, 1), "output": resp}
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(f"[{task}/{mode}] {c['idx']} "
                          f"{'OK ' if rec['correct'] else 'x  '} "
                          f"gold={c['gold']} pred={pred} {sec:.1f}s/b "
                          f"(批{len(chunk)})", flush=True)
                del pixel_values
                torch.cuda.empty_cache()

            rows = [json.loads(x) for x in out_path.read_text().splitlines() if x.strip()] \
                if out_path.exists() else []
            if rows:
                ok = sum(1 for r in rows if r.get("correct"))
                print(f"== {task} {mode}: {ok}/{len(rows)} = {100*ok/len(rows):.2f}%\n",
                      flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
