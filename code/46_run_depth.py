"""阶段5：HardBLINK 相对深度（3/4/5 点）三模式评测。

与上游 icl_qwen4b_{pp,tool}_rde.py 对齐的部分：
  - 三种模式的 system / ICL 全部取自 data/prompts_depth.json（AST 抽取，逐字节一致）
  - P² = coords_pp（点坐标，0–1000 归一化） + depth_pp（10×10 patch 深度区间）
    depth_pp 严格照上游 icl_qwen4b_pp_rde.py:209-217 的传参：
    grid=(10,10), add_relations=False, tau=0.15, relation_cap=0 → 完全没有 relations 行
    （InternVL 侧上游是 True + cap=0，会留下 11 字符的裸 `relations:`，见 61 的
    --no-add-relations；路线一把两边对齐到「无 relations 行」）。
    （论文 Algorithm 1 描述了关系，但上游代码在深度任务上关掉了，表格数字来自后者。）
  - Raw Tool = 原图 + 深度图（第二张图，深度图上白=近、黑=远）+ 原问题
  - Standard = 只有原图 + 原问题（对应 qwen4b_rde.py 的 vanilla 口径）
  - 答案抽取用上游同款正则：(X)，X ∈ A–E

路线一（route1_v2）：--dpp-mode 在 full / subset / adaptive / random 之间切换，
**唯一被改的是 depth P² 那一块文本**。记录格式见 code/route1_common.py。

数据：
  data/hardblink/data/blink{n}.parquet          题目 + 答案（agianbig/hardblink_eval）
  data/derived/points/annotations_hardblink{n}.json   我们自建的 A–E 坐标
  data/hardblink/depth/blink{n}/{qid}_depth.npy       DepthAnything V2 深度（越大越近）

用法：
  python 46_run_depth.py --model Qwen3-VL-4B-Thinking --modes pp --splits 3
  # 路线一匹配实验（预算必须显式，四组统一 8192，见 docs 的 W3 模板）：
  python 46_run_depth.py --modes pp --splits 3 --dpp-mode subset \
      --max-new-tokens 8192 --outdir results/route1_v2 --out-suffix _r1subset
  python 46_run_depth.py --modes pp --splits 3 --dpp-mode subset --dry-run --limit 2
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import pathlib
import re
import sys
import time
from importlib import import_module

SCHEMA = 3          # route1_v2：见 code/route1_common.py 的 build_record
LEGACY_SCHEMA = 2   # 旧记录（46 原始版本 / 61 探索版）
DEFAULT_BUDGET = 8192

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
# torch / transformers 只在真正推理时导入：--dry-run 与本地烟测必须在
# 无 GPU、甚至 torch 无法加载的机器上也能跑（本机 pagefile 紧张时
# torch 的 CUDA DLL 会直接 WinError 1455）。

pp = import_module("p2_generator")

_s = importlib.util.spec_from_file_location("route1_common",
                                            ROOT / "code" / "route1_common.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)

RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)
HB = ROOT / "data" / "hardblink"
ANN = ROOT / "data" / "derived" / "points"
PROMPTS = json.loads((ROOT / "data" / "prompts_depth.json").read_text(encoding="utf-8"))

STANDARD_SYSTEM = (
    "You are an oracle answering multiple-choice questions about images. In your answer, "
    "only output the letter enclosed by parenthesis---i.e. (A)---without any prose."
)


def to_pil(cell) -> "object":
    from PIL import Image
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    return Image.open(io.BytesIO(cell)).convert("RGB")


def coords_pp_block(items: list[dict], w: int, h: int) -> str:
    """上游 coords_to_perceptionprogram 的逐字复刻（坐标归一化到 0–1000）。"""
    lines = ["<perceptionprogram>", "modality: point-detection",
             "granularity: pixels",
             'note: "Each item lists one of the points relative to this task in the following format:',
             "- c: coordinates of the point",
             "- b: label of the point",
             'Coordinates are normalized between (0, 0) in the upper left and (1000, 1000) in the bottom right."',
             "items:"]
    for it in items:
        x = int(round(it["x"] / w * 1000))
        y = int(round(it["y"] / h * 1000))
        lines.append(f"  - c: ({x}, {y})")
        lines.append(f'    b: "{it["label"]}"')
    lines.append("</perceptionprogram>")
    return "\n".join(lines)


def depth_pp_block(npy_path: pathlib.Path, add_relations: bool = False,
                   relation_cap: int = 1000) -> str:
    field = np.load(npy_path).astype(np.float32)
    text, _ = pp.emit_perception_program(
        modality="depth", field=field, seg=None, class_names=None,
        grid=(10, 10), add_relations=add_relations, tau=0.15,
        relation_cap=relation_cap)
    return text


_D155 = None


def dpp_generator():
    """按需加载 155（subset / adaptive / random 的生成器）。"""
    global _D155
    if _D155 is None:
        s = importlib.util.spec_from_file_location(
            "d155", ROOT / "code" / "155_p2_subset.py")
        _D155 = importlib.util.module_from_spec(s)
        s.loader.exec_module(_D155)
    return _D155


def build_depth_pp(dpp_mode: str, split: int, qid: int,
                   add_relations: bool, relation_cap: int,
                   seed: int) -> tuple[str, dict]:
    """返回 (depth P² 文本, 该组的元信息)。full 组走与旧结果完全相同的路径。"""
    if dpp_mode == "full":
        txt = depth_pp_block(HB / "depth" / f"blink{split}" / f"{qid}_depth.npy",
                             add_relations=add_relations, relation_cap=relation_cap)
        return txt, {"listed_patches": None, "k_patches": 100,
                     "n_candidate_cells": None, "same_cell": None}

    d155 = dpp_generator()
    field, cands = d155.load_case(split, qid)
    txt = d155.build(dpp_mode, field, cands, seed=seed, split=split, qid=qid)
    pids, k, same = d155.candidate_cells(cands)
    listed = d155.listed_patches(dpp_mode, [p for p, _, _ in cands.values()],
                                 seed=seed, split=split, qid=qid)
    return txt, {"listed_patches": listed, "k_patches": k,
                 "n_candidate_cells": k, "same_cell": same}


def extract_choice(text: str, valid: str = "ABCDE") -> str | None:
    m = re.findall(rf"(?<!\w)\(\s*([{valid}abcde])\s*\)(?!\w)", text)
    return f"({m[-1].upper()})" if m else None


def build_system(mode: str, k: int) -> str:
    if mode == "standard":
        return STANDARD_SYSTEM
    key = "pp" if mode == "pp" else "tool"
    return "\n".join([PROMPTS[f"{key}_system_"], PROMPTS[f"{key}_icl_{k}p_example"]])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-VL-4B-Thinking")
    ap.add_argument("--modes", default="pp")
    ap.add_argument("--splits", default="3,4,5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-items", type=int, default=0,
                    help="本轮最多跑多少条（配合 --redo-from 试探用）")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help=f"生成预算。不传＝旧默认 {DEFAULT_BUDGET}（记录 budget_source=default）；"
                         "路线一（--dpp-mode != full）必须显式传")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--add-relations", action="store_true",
                    help="depth_pp 打开 in_front_of 关系（论文 3.2.1 / Algorithm 1 要求）")
    ap.add_argument("--relation-cap", type=int, default=1000,
                    help="关系条数上限；注意 0 会把关系块整体截空（曾经踩过）")
    ap.add_argument("--tag", default="", help="输出文件名后缀，用于 A/B 分文件")
    ap.add_argument("--redo-from", default="",
                    help="从该 jsonl 里挑 pred 为空的条目重跑（用于撞顶补跑），"
                         "配合 --tag 写到新文件，不动主结果")
    ap.add_argument("--dpp-mode", default="full", choices=list(rc.DPP_MODES),
                    help="路线一：full=上游原样100格；subset/adaptive/random=裁剪组，"
                         "生成逻辑见 code/155_p2_subset.py")
    ap.add_argument("--dpp-seed", type=int, default=rc.DEFAULT_DPP_SEED,
                    help="random 组的固定种子（与 split/qid 一起决定抽到哪些格）")
    ap.add_argument("--qids", default="",
                    help="只跑这些 question_id（逗号分隔），用于冻结的配对子集")
    ap.add_argument("--out-suffix", default="",
                    help="输出文件名后缀（与 --tag 等价，两个 runner 同名参数）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只构造 prompt 与记录、打印 JSON，不加载模型、不写结果文件")
    ap.add_argument("--outdir", default="results", help="相对 ROOT 的输出目录")
    ap.add_argument("--retry-null", action="store_true",
                    help="已废弃：贪心解码下重试产出与首次逐字相同，只会把算力再烧一遍")
    args = ap.parse_args()
    if args.retry_null:
        print("[拒绝] --retry-null 已废弃。贪心解码对撞顶条目重试得到同一结果，"
              "纯属重复烧算力；如需更大预算请直接改 --max-new-tokens。", flush=True)
        return 2

    budget, budget_src = rc.resolve_budget(args.max_new_tokens, DEFAULT_BUDGET,
                                           args.dpp_mode)
    gen = rc.gen_config(max_new_tokens=budget)
    qid_filter = ({int(x) for x in args.qids.split(",") if x.strip()}
                  if args.qids else None)
    out_dir = (ROOT / args.outdir) if not pathlib.Path(args.outdir).is_absolute() \
        else pathlib.Path(args.outdir)
    suffix = args.out_suffix or (("__" + args.tag) if args.tag else "")

    def prepare(i: int, split: int, mode: str, system: str) -> dict:
        """构造一路输入。dry-run 与实际推理共用，保证两者输入必然一致。"""
        row = df.iloc[i]
        qid = int(row["question_id"])
        items = ann[f"val_hardblink{split}_{qid}"]
        im = to_pil(row["image"])
        q = str(row["question"]).strip()
        gold = str(row["answer"]).strip()

        dep = None
        cpp = dpp = None
        dpp_meta = {"listed_patches": None, "k_patches": None,
                    "n_candidate_cells": None, "same_cell": None}
        imgs = [im]
        if mode == "tool":
            dep = to_pil({"bytes": (HB / "depth" / f"blink{split}" /
                                    f"{qid}_depth.png").read_bytes()})
            imgs.append(dep)
            prompt_text = q
        elif mode == "pp":
            cpp = coords_pp_block(items, im.width, im.height)
            dpp, dpp_meta = build_depth_pp(
                args.dpp_mode, split, qid, args.add_relations,
                args.relation_cap if args.add_relations else 0, args.dpp_seed)
            prompt_text = "\n".join([q, cpp, dpp])
        else:
            prompt_text = q

        return {"qid": qid, "gold": gold, "prompt_text": prompt_text,
                "coords_text": cpp, "dpp_text": dpp, "dpp_meta": dpp_meta,
                "imgs": imgs, "im": im, "dep": dep,
                "image_shas": [rc.image_sha256(row["image"])] +
                              ([rc.sha256_hex((HB / "depth" / f"blink{split}" /
                                               f"{qid}_depth.png").read_bytes())]
                               if dep is not None else [])}

    def record(s, split, mode, system, extra_fields=None, **kw) -> dict:
        m = s["dpp_meta"]
        extra = {"add_relations": bool(args.add_relations),
                 "relation_cap": (int(args.relation_cap) if args.add_relations else 0)}
        if extra_fields:
            extra.update(extra_fields)
        return rc.build_record(
            runner="46_run_depth.py", model=args.model, model_rev=MODEL_REV,
            split=split, mode=mode, qid=s["qid"],
            dpp_mode=args.dpp_mode, dpp_seed=args.dpp_seed,
            listed_patches=m["listed_patches"], k_patches=m["k_patches"],
            n_candidate_cells=m["n_candidate_cells"], same_cell=m["same_cell"],
            budget=budget, budget_source=budget_src, gen=gen,
            system=system, prompt_text=s["prompt_text"],
            dpp_text=s["dpp_text"], coords_text=s["coords_text"],
            image_shas=s["image_shas"], n_image_tiles=None,
            gold=s["gold"], extra=extra, **kw)

    MODEL_REV = "unloaded"

    # ---------- dry-run：不加载任何模型 ----------
    if args.dry_run:
        n_dry = args.limit or 3
        for split in [int(x) for x in args.splits.split(",")]:
            df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
            ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
            for mode in args.modes.split(","):
                system = build_system(mode, split)
                got = 0
                for i in range(len(df)):
                    if got >= n_dry:
                        break
                    qid = int(df.iloc[i]["question_id"])
                    if len(ann.get(f"val_hardblink{split}_{qid}", [])) != split:
                        continue
                    if qid_filter and qid not in qid_filter:
                        continue
                    s = prepare(i, split, mode, system)
                    rc.print_dry(record(s, split, mode, system, status="dry_run",
                                        pred=None, output=""))
                    got += 1
        return 0

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import torch

    model_path = str(ROOT / "data" / "models" / args.model)
    proc = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype="auto", device_map="auto").eval()
    MODEL_REV = rc.model_fingerprint(pathlib.Path(model_path),
                                     getattr(model.config, "_commit_hash", "") or "")
    tk = getattr(proc, "tokenizer", None)
    print(f"model={args.model} rev={MODEL_REV} on {model.device} "
          f"budget={budget}({budget_src}) dpp_mode={args.dpp_mode} "
          f"seed={args.dpp_seed} schema={SCHEMA}", flush=True)

    for split in [int(x) for x in args.splits.split(",")]:
        df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
        ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
        for mode in args.modes.split(","):
            system = build_system(mode, split)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"depth_{args.model}_{split}p_{mode}{suffix}.jsonl"
            rc.guard_out_path(out_path, args.resume)
            done = set()
            only: set[int] = set()
            if args.redo_from:
                src = pathlib.Path(args.redo_from)
                for line in src.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if not r.get("pred"):
                        only.add(int(r["qid"]))
                print(f"[redo-from] {src.name} 撞顶 {len(only)} 条待补跑 "
                      f"budget={budget}", flush=True)
            if args.resume and out_path.exists():
                for line in out_path.read_text().splitlines():
                    if line.strip():
                        done.add(json.loads(line)["qid"])
            rows, t0 = [], time.time()
            n = min(args.limit, len(df)) if args.limit else len(df)
            skipped = 0

            def infer(i: int, split_: int, mode_: str, system_: str) -> dict:
                t_start = time.time()
                s = prepare(i, split_, mode_, system_)
                im, dep = s["im"], s["dep"]
                if mode_ == "tool":
                    content = [{"type": "image", "image": im},
                               {"type": "image", "image": dep},
                               {"type": "text", "text": s["prompt_text"]}]
                else:
                    content = [{"type": "image", "image": im},
                               {"type": "text", "text": s["prompt_text"]}]

                msgs = [{"role": "system", "content": [{"type": "text", "text": system_}]},
                        {"role": "user", "content": content}]
                text = proc.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=True)
                inputs = proc(text=[text], images=s["imgs"],
                              return_tensors="pt").to(model.device)
                n_in = int(inputs.input_ids.shape[1])
                n_text = (len(tk(text, add_special_tokens=False)["input_ids"])
                          if tk is not None else None)
                t1 = time.time()
                err = None
                try:
                    with torch.inference_mode():
                        gen_out = model.generate(**inputs, **gen)
                    trimmed = [o[len(i_):] for i_, o in zip(inputs.input_ids, gen_out)]
                    out = proc.batch_decode(trimmed, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0]
                    ntok = len(trimmed[0])
                except Exception as e:  # noqa: BLE001 —— 单条失败不能丢整批
                    print(f"[{mode_}/{split_}p] {s['qid']} ERR "
                          f"{type(e).__name__}: {str(e)[:120]}", flush=True)
                    out, ntok, err = "", 0, type(e).__name__
                sec_gen = time.time() - t1
                pred = extract_choice(out)
                # 撞顶/未答 ≠ 答错：论文口径记 None，必须单独计数
                status = rc.classify_status(pred, ntok, budget, error=err)
                rec = record(s, split_, mode_, system_, pred=pred, status=status,
                             output=out, n_out_tokens=ntok,
                             n_in_tokens=n_in, n_text_tokens=n_text,
                             n_image_tokens=(n_in - n_text) if n_text is not None else None,
                             sec_gen=sec_gen, sec_total=time.time() - t_start,
                             # sec：兼容 97/98/eta 这些按旧字段读耗时的脚本
                             extra_fields={"error": err, "sec": round(sec_gen, 2)})
                mark = "OK " if rec["correct"] else ("x  " if pred else "-- ")
                print(f"[{mode_}/{split_}p] {s['qid']} {mark} gold={s['gold']} "
                      f"pred={pred} tok={ntok}/{budget} {sec_gen:.1f}s "
                      f"in={n_in} dpp={args.dpp_mode}", flush=True)
                return rec

            for i in range(n):
                if args.max_items and len(rows) >= args.max_items:
                    print(f"[max-items] 已跑 {len(rows)} 条，停止本轮", flush=True)
                    break
                qid = int(df.iloc[i]["question_id"])
                idx = f"val_hardblink{split}_{qid}"
                if len(ann.get(idx, [])) != split:
                    skipped += 1          # 标注不足，跳过（计入 skipped）
                    continue
                if qid in done:
                    continue
                if qid_filter and qid not in qid_filter:
                    continue
                if only and qid not in only:
                    continue
                rec = infer(i, split, mode, system)
                rows.append(rec)
                rc.append_jsonl(out_path, rec)

            # 不再做「翻倍预算重试」：贪心解码下重试与首次逐字相同，
            # 只会把同一批撞顶条目再烧一遍（旧配置 4096+retry8192 已废弃）。

            allrows = rows
            if args.resume and out_path.exists():
                allrows = [json.loads(l) for l in out_path.read_text().splitlines()
                           if l.strip()]
            if allrows:
                # 旧记录（schema<2）把 None 记成 False，这里统一按 output 重判，
                # 保证同一次汇总里口径一致
                n_ans = n_ok = n_tr = 0
                for r in allrows:
                    gold = (r.get("gold") or "").strip()
                    p = r.get("pred") or extract_choice(r.get("output", ""))
                    if not p:
                        n_tr += 1
                        continue
                    n_ans += 1
                    n_ok += (p == gold)
                secs = [r.get("sec_gen", r.get("sec")) or 0 for r in allrows]
                med = sorted(secs)[len(secs) // 2]
                acc_ans = n_ok / n_ans if n_ans else 0.0
                acc_all = n_ok / len(allrows)
                print(f"\n== {mode} {split}p [{args.dpp_mode}]: 非撞顶 {acc_ans:.2%} "
                      f"({n_ok}/{n_ans}) 全量 {acc_all:.2%} 撞顶 {n_tr} "
                      f"(跳过={skipped}) 中位={med:.1f}s -> {out_path}\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
