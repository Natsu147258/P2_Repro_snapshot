"""BLINK 四任务（Visual Corr / ObjLoc / Semantic Corr / Jigsaw）· Qwen3-VL 版。

设计要点：**不手抄 prompt**。system 与 ICL 全部用 AST 从上游 qwen3vl 脚本里
原样取出再执行，这样逐字节与上游一致（手抄过一次，semantic 就抄出了缩进差异）。

上游签名不统一，按任务适配：
  - obj_loc / semantic / jigsaw 的 pp 版是 build_conversation(sample, pp_text)
  - viscorr 的 pp 版是 call_qwen3_4b_pp(question, coords_pp, correspondence_pp)，
    但它内部还会调 generate，不能直接 exec；改为只提取它的 system/icl 字符串常量，
    再按它内部的拼接顺序复现 messages（见 build_viscorr_pp）

数据：
  data/parquet/{Task}_val.parquet                     原图 + 题目 + 答案
  data/derived/tasks/{Task}_inputs.jsonl              我们重建的 P²（字段 idx/pp/gold）
  data/derived/jigsaw/jigsaw_pp.jsonl                  Jigsaw 的 P²

用法：
  python 74_run_tasks_qwen.py --tasks Object_Localization --modes pp --limit 3
  python 74_run_tasks_qwen.py --tasks all --modes pp,standard
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

UP = ROOT / "upstream" / "qwen3vl"
PARQ = ROOT / "data" / "parquet"
TASKDIR = ROOT / "data" / "derived" / "tasks"
JIGDIR = ROOT / "data" / "derived" / "jigsaw"
RESULT_DIR = ROOT / "results"

TASKS = {
    "Visual_Correspondence": dict(
        nimg=2,
        pp=("icl_qwen4b_pp_viscorr.py", None),          # 特殊处理
        tool=("icl_qwen4b_tool_viscorr.py", None),      # 特殊处理
        std=("qwen4b_viscorr.py", None),
        raw="loftr_outdoor_768"),
    "Object_Localization": dict(
        nimg=1,
        pp=("icl_qwen4b_pp_obj_loc.py", "build_conversation"),
        tool=("icl_qwen4b_tool_obj_loc.py", "build_conversation"),
        std=("qwen4b_obj_loc.py", "build_conversation"),
        raw="llmdet_tiny"),
    "Semantic_Correspondence": dict(
        nimg=2,
        pp=("icl_qwen4b_pp_semantic_correspondence.py", "build_conversation"),
        tool=("icl_qwen4b_tool_semantic_correspondence.py", "build_conversation"),
        std=("qwen4b_semantic_correspondence.py", "build_conversation"),
        raw="dift_sd21"),
    "Jigsaw": dict(
        nimg=3,
        pp=("icl_qwen4b_pp_jigsaw.py", "build_conversation"),
        tool=("icl_qwen4b_tool_jigsaw.py", "build_conversation"),
        std=("qwen4b_jigsaw.py", "build_conversation"),
        raw=None),
}
DERIVED = ROOT / "data" / "derived"


def _src(name: str) -> str:
    return (UP / name).read_text(encoding="utf-8")


def load_fn(fname: str, fn_name: str):
    """AST 取出上游某个函数定义，独立命名空间里 exec 后返回函数对象。"""
    src = _src(fname)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            seg = ast.get_source_segment(src, node)
            from PIL import Image
            ns: dict = {"Image": Image, "np": __import__("numpy"), "os": os}
            exec(seg, ns)
            return ns[fn_name]
    raise LookupError(f"{fname} 里没有 {fn_name}")


def str_assign(fname: str, fn_name: str) -> dict:
    """取函数体内的字符串常量赋值，如 system = \"\"\"...\"\"\"。"""
    src = _src(fname)
    tree = ast.parse(src)
    out: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)):
                    out[stmt.targets[0].id] = stmt.value.value
    return out


# 逐任务生成预算 —— 上游四个脚本给的并不一样，必须分开对齐（2026-11-22 查证）：
#   Visual_Correspondence  icl_qwen4b_pp_viscorr.py:75  max_new_tokens=32768（单次、无重试）
#   Jigsaw                 MAX_NEW_TOKENS=8192 / CAP=32768 / TRIES=3 / ×2.0
#   Object_Localization    8192 / CAP=8192 / TRIES=1
#   Semantic_Correspondence 8192 / CAP=8192 / TRIES=1
# 教训：VisCorr 的 P² 里塞了 100 条 keypoint correspondence，Thinking 模式会逐条核算，
# 8192 根本写不完（实测 44/77 撞顶、答案全空），必须给足 32768 才能复现论文的 88.37。
TASK_BUDGET = {"Visual_Correspondence": 32768}


def build_viscorr_pp(sample: dict, pp_text: str) -> list[dict]:
    """逐字复现 icl_qwen4b_pp_viscorr.py:call_qwen3_4b_pp 的 messages 构造。

    上游是 '\n'.join([question, coords_pp, correspondence_pp])，我们重建时把
    coords+c orrespondence 两块合并成了一个 pp 字段，所以这里只拼两块。
    """
    consts = str_assign("icl_qwen4b_pp_viscorr.py", "call_qwen3_4b_pp")
    system_prompt = "\n".join([consts["system"], consts["icl_example"]])
    q = sample["prompt"] + "\n" + sample["question"]
    prompt = "\n".join([q, pp_text])
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": sample["image_1"]},
            {"type": "image", "image": sample["image_2"]},
            {"type": "text", "text": prompt},
        ]},
    ]


def build_viscorr_std(sample: dict) -> list[dict]:
    consts = str_assign("qwen4b_viscorr.py", "call_qwen3_4b_vanilla")
    q = sample["prompt"] + "\n" + sample["question"]
    return [
        {"role": "system", "content": [{"type": "text", "text": consts["system"]}]},
        {"role": "user", "content": [
            {"type": "image", "image": sample["image_1"]},
            {"type": "image", "image": sample["image_2"]},
            {"type": "text", "text": q},
        ]},
    ]


def build_viscorr_tool(sample: dict, tool_img) -> list[dict]:
    """逐字复现 icl_qwen4b_tool_viscorr.py:call_qwen3_4b_tool 的 messages 构造。

    上游顺序：image1 / image2 / "Visual Correspondence Map" / tool 图 / prompt。
    """
    consts = str_assign("icl_qwen4b_tool_viscorr.py", "call_qwen3_4b_tool")
    system_prompt = "\n".join([consts["system"], consts["icl_example"]])
    prompt = (sample["prompt"] + "\n" + sample["question"]).strip()
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": sample["image_1"]},
            {"type": "image", "image": sample["image_2"]},
            {"type": "text", "text": "Visual Correspondence Map"},
            {"type": "image", "image": tool_img},
            {"type": "text", "text": prompt},
        ]},
    ]


def load_tool_imgs(task: str, idx: str) -> list:
    """工具模式辅助图的**路径**。Jigsaw 需试拼图 A/B 两张，其余各一张工具输出图。"""
    if task == "Jigsaw":
        d = JIGDIR / "tool"
        return [d / f"{idx}_img1.png", d / f"{idx}_img2.png"]
    d = DERIVED / TASKS[task]["raw"] / "raw_tool"
    if not d.exists():
        alt = os.environ.get("P2_RAWTOOL_BASE")
        if alt:
            d = pathlib.Path(alt) / TASKS[task]["raw"] / "raw_tool"
        else:
            raise FileNotFoundError(f"缺工具图目录：{d}")
    return [d / f"{idx}.png"]


def build_tool_msgs(task: str, sample: dict, tool_paths: list) -> list[dict]:
    """按上游各自的签名喂入：obj_loc 收**路径**（内部自己 Image.open），
    semantic / jigsaw / viscorr 收 PIL 图像。"""
    from PIL import Image
    if task == "Object_Localization":
        fname, fn = TASKS[task]["tool"]
        return load_fn(fname, fn)(sample, str(tool_paths[0]))
    imgs = [Image.open(p).convert("RGB") for p in tool_paths]
    if task == "Visual_Correspondence":
        return build_viscorr_tool(sample, imgs[0])
    fname, fn = TASKS[task]["tool"]
    f = load_fn(fname, fn)
    if task == "Jigsaw":
        return f(sample, imgs[0], imgs[1])
    return f(sample, imgs[0])


def to_pil(cell):
    from PIL import Image
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def norm_gold(g: str) -> str:
    g = str(g).strip()
    m = re.search(r"[A-Ea-e]", g)
    return f"({m.group(0).upper()})" if m else g


def extract_choice(text: str) -> str | None:
    m = re.findall(r"(?<!\w)\(\s*([A-Ea-e])\s*\)(?!\w)", text)
    if m:
        return f"({m[-1].upper()})"
    b = re.search(r"\\boxed\{\(?\s*([A-Ea-e])\s*\)?\}", text)
    return f"({b.group(1).upper()})" if b else None


def load_pp_map(task: str) -> dict:
    if task == "Jigsaw":
        p = JIGDIR / "jigsaw_pp.jsonl"
    else:
        p = TASKDIR / f"{task}_inputs.jsonl"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["idx"]] = r.get("pp") or r.get("perception_program") or ""
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--modes", default="pp")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    tasks = list(TASKS) if args.tasks == "all" else args.tasks.split(",")
    model_path = str(ROOT / "data" / "models" / args.model)
    proc = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype="auto", device_map="auto").eval()
    print(f"model={args.model} budget={args.max_new_tokens}", flush=True)

    for task in tasks:
        cfg = TASKS[task]
        df = pd.read_parquet(PARQ / f"{task}_val.parquet")
        pp_map = load_pp_map(task)

        for mode in args.modes.split(","):
            out_path = RESULT_DIR / f"task_{task}_{args.model.split('/')[-1]}_{mode}.jsonl"
            done = set()
            if args.resume and out_path.exists():
                for line in out_path.read_text().splitlines():
                    if line.strip():
                        done.add(json.loads(line)["idx"])

            n = min(args.limit, len(df)) if args.limit else len(df)
            for i in range(n):
                row = df.iloc[i]
                idx = str(row["idx"])
                if idx in done:
                    continue
                gold = norm_gold(row["answer"])
                sample = {
                    "idx": idx,
                    "prompt": str(row["prompt"]),
                    "question": str(row["question"]),
                    "image_1": to_pil(row["image_1"]),
                }
                if cfg["nimg"] >= 2:
                    sample["image_2"] = to_pil(row["image_2"])
                if cfg["nimg"] >= 3:
                    sample["image_3"] = to_pil(row["image_3"])

                if mode == "pp":
                    pp_text = pp_map.get(idx)
                    if not pp_text:
                        print(f"[{task}/{mode}] {idx} 缺 P²，跳过", flush=True)
                        continue
                    if task == "Visual_Correspondence":
                        msgs = build_viscorr_pp(sample, pp_text)
                    else:
                        fname, fn = cfg["pp"]
                        msgs = load_fn(fname, fn)(sample, pp_text)
                elif mode == "tool":
                    msgs = build_tool_msgs(task, sample, load_tool_imgs(task, idx))
                else:
                    if task == "Visual_Correspondence":
                        msgs = build_viscorr_std(sample)
                    else:
                        fname, fn = cfg["std"]
                        msgs = load_fn(fname, fn)(sample)

                images = [c["image"] for c in msgs[1]["content"] if c["type"] == "image"]
                text = proc.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True)
                inputs = proc(text=[text], images=images,
                              return_tensors="pt").to(model.device)
                t1 = time.time()
                budget = TASK_BUDGET.get(task, args.max_new_tokens) if mode == "pp" \
                    else args.max_new_tokens
                with torch.inference_mode():
                    gen = model.generate(**inputs, do_sample=False, num_beams=1,
                                         max_new_tokens=budget)
                trimmed = [o[len(i_):] for i_, o in zip(inputs.input_ids, gen)]
                out = proc.batch_decode(trimmed, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)[0]
                sec = time.time() - t1
                pred = extract_choice(out)
                ntok = len(trimmed[0])
                rec = {"idx": idx, "task": task, "mode": mode, "gold": gold,
                       "pred": pred, "status": "answered" if pred else "unresolved",
                       "correct": (pred == gold) if pred else None,
                       "n_out_tokens": ntok, "budget": budget,
                       "sec": round(sec, 2), "output": out}
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mark = "OK " if rec["correct"] else ("x  " if pred else "-- ")
                print(f"[{task}/{mode}] {i+1}/{n} {mark} gold={gold} pred={pred} "
                      f"tok={ntok} {sec:.1f}s", flush=True)

            rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()] \
                if out_path.exists() else []
            if rows:
                n_ok = sum(1 for r in rows if r.get("correct"))
                n_ans = sum(1 for r in rows if r.get("pred"))
                print(f"\n== {task} {mode}: 非空 {n_ok}/{n_ans} "
                      f"({100*n_ok/max(n_ans,1):.2f}%) 全量 {n_ok}/{len(rows)} "
                      f"({100*n_ok/len(rows):.2f}%)\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
