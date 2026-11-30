"""HardBLINK 相对深度（3/4/5 点）· InternVL3.5-MPO 版。

与 46_run_depth.py（Qwen 版）的区别只在「怎么喂给模型」，数据与 P² 文本完全一致，
保证两个模型行之间的对比是公平的。记录格式两边完全统一，见 code/route1_common.py。

提示词模板逐字取自上游 internvl/icl_internvl3_blink.py:244-390：
  - CoT/standard : "<image>\\n" + question
  - tool         : "Target image\\n<image>\\nDepth map\\n<image>\\n" + question
                   （= eval_config/raw_tool_config/hardblink{3,4,5}pointscenter.json 的 template）
  - pp           : question + "\\n" + pp_prompt + "\\n<image>"

system / ICL 取自上游 internvl/prompts/hardblink{n}pointscenter（InternVL 专用，
与 Qwen 的 prompts_depth.json 不是同一套，混用会让模型跑偏）。

生成参数与上游一致：greedy、脚本默认 max_new_tokens=4600、4096 处强制 </think>。
路线一匹配实验必须显式传 --max-new-tokens，且四组一律 8192（不再沿用脚本默认，
两个 runner 的默认值不同，靠默认值会让模型行之间不可比）。

用法：
  python 61_run_depth_internvl.py --model OpenGVLab/InternVL3_5-2B-MPO --modes pp --splits 3
  python 61_run_depth_internvl.py --modes pp --splits 3 --dpp-mode random \
      --max-new-tokens 8192 --outdir results/route1_v2 --out-suffix _r1random
  python 61_run_depth_internvl.py --modes pp --splits 3 --dpp-mode subset --dry-run --limit 2
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "upstream" / "internvl"))

import pandas as pd  # noqa: E402

# 复用 Qwen 版的 P² 生成与答案抽取，避免两份实现漂移
_spec = importlib.util.spec_from_file_location("d46", ROOT / "code" / "46_run_depth.py")
d46 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d46)
coords_pp_block = d46.coords_pp_block
to_pil = d46.to_pil
build_depth_pp = d46.build_depth_pp
# 注意：不要用 Qwen 版的 extract_choice（只认 "(A)"），InternVL 输出的是 \boxed{A}，
# 上游 icl_internvl3_blink.extract_choice 两者都认，按 problem 取合法选项集

_s = importlib.util.spec_from_file_location("route1_common",
                                            ROOT / "code" / "route1_common.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)

HB = ROOT / "data" / "hardblink"
ANN = ROOT / "data" / "derived" / "points"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "data" / "models" / "ivl"

DEFAULT_BUDGET = 4600
FORCE_THINK_AFTER = 4096

TOOL_TEMPLATE = "Target image\n<image>\nDepth map\n<image>\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="OpenGVLab/InternVL3_5-2B-MPO")
    ap.add_argument("--modes", default="pp")
    ap.add_argument("--splits", default="3,4,5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--add-relations", dest="add_relations", action="store_true",
                    default=True,
                    help="上游 pp_tools/eval_blink.py:236 传 True（默认，复现上游）")
    ap.add_argument("--no-add-relations", dest="add_relations", action="store_false",
                    default=argparse.SUPPRESS,
                    help="关掉 relations 块。上游是 add_relations=True + relation_cap=0，"
                         "结果是只在「本题存在至少一条关系」的样本上残留一行裸 "
                         "'relations:'（11 字符、无条目）——实测 split3/4/5 分别是 "
                         "6.5%%/7.3%%/6.5%%，其余样本两开关输出逐字节相同。"
                         "路线一跑批时用它，让 InternVL full 与 Qwen full 及裁剪三组的 "
                         "P² 结构一致；报告需注明这 7%% 样本与上游默认差 11 字符。")
    ap.add_argument("--relation-cap", type=int, default=0,
                    help="上游 eval_blink 的 relation_cap 默认 0 —— 生成器在第一条"
                         "关系处就 break，结果只剩一行裸 'relations:'（实测 11 字符，"
                         "无任何条目）。这是上游真实行为，不要为了「有内容」调大，"
                         "否则 prompt 变长、与论文口径不符；路线一改用 --no-add-relations")
    ap.add_argument("--batch", type=int, default=1,
                    help="上游是 BATCH_SIZE=8，但 3090 上实测批 8 慢 2.3 倍且 3/8 条预测翻转、准确率更低（padding 副作用），故默认 1；仅在 48G 卡上可试 8")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help=f"生成预算。不传＝旧默认 {DEFAULT_BUDGET}（记录 budget_source=default）；"
                         "路线一（--dpp-mode != full）必须显式传")
    ap.add_argument("--dpp-mode", default="full", choices=list(rc.DPP_MODES),
                    help="路线 1 对照实验：full=上游原样100格（默认，行为不变）；"
                         "subset=只保留候选点所在格；adaptive=subset+区间不可判时补点级读数；"
                         "random=随机抽与 subset 同样多的格。生成逻辑见 code/155_p2_subset.py")
    ap.add_argument("--dpp-seed", type=int, default=rc.DEFAULT_DPP_SEED,
                    help="random 组的固定种子（与 split/qid 一起决定抽到哪些格）")
    ap.add_argument("--qids", default="",
                    help="只跑这些 question_id（逗号分隔），用于冻结的配对子集")
    ap.add_argument("--out-suffix", default="",
                    help="输出文件名后缀。跑对照组时**必须**给一个，否则会覆盖正式结果")
    ap.add_argument("--outdir", default="results", help="相对 ROOT 的输出目录")
    ap.add_argument("--dry-run", action="store_true",
                    help="只构造 prompt 与记录、打印 JSON，不加载模型、不写结果文件")
    args = ap.parse_args()

    budget, budget_src = rc.resolve_budget(args.max_new_tokens, DEFAULT_BUDGET,
                                           args.dpp_mode)
    gen_cfg = rc.gen_config(max_new_tokens=budget)
    qid_filter = ({int(x) for x in args.qids.split(",") if x.strip()}
                  if args.qids else None)
    out_dir = (ROOT / args.outdir) if not pathlib.Path(args.outdir).is_absolute() \
        else pathlib.Path(args.outdir)

    # 先在无模型状态下把「方法侧」准备好：dry-run 与真实推理走同一个 prepare()
    def prepare(i: int, df, ann, split: int, mode: str) -> dict:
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
        image_shas = [rc.image_sha256(row["image"])]
        if mode == "tool":
            dep_bytes = (HB / "depth" / f"blink{split}" / f"{qid}_depth.png").read_bytes()
            dep = to_pil({"bytes": dep_bytes})
            imgs.append(dep)
            image_shas.append(rc.sha256_hex(dep_bytes))
            prompt_text = f"{TOOL_TEMPLATE}{q}"
        elif mode == "pp":
            cpp = coords_pp_block(items, im.width, im.height)
            dpp, dpp_meta = build_depth_pp(
                args.dpp_mode, split, qid, args.add_relations,
                args.relation_cap, args.dpp_seed)
            prompt_text = f"{q}\n{cpp}\n{dpp}\n<image>"
        else:  # standard / CoT
            prompt_text = f"<image>\n{q}"

        return {"qid": qid, "gold": gold, "prompt_text": prompt_text,
                "coords_text": cpp, "dpp_text": dpp, "dpp_meta": dpp_meta,
                "imgs": imgs, "im": im, "dep": dep, "image_shas": image_shas}

    def record(s, split, mode, system, *, n_image_tiles=None,
               extra_fields=None, **kw) -> dict:
        m = s["dpp_meta"]
        extra = {"add_relations": bool(args.add_relations),
                 # 关掉 relations 时 cap 已失效，记 0 免得报告里出现「cap=0 却有/没有关系块」的自相矛盾
                 "relation_cap": int(args.relation_cap) if args.add_relations else 0,
                 "batch": int(args.batch)}
        if extra_fields:
            extra.update(extra_fields)
        return rc.build_record(
            runner="61_run_depth_internvl.py", model=args.model, model_rev=MODEL_REV,
            split=split, mode=mode, qid=s["qid"],
            dpp_mode=args.dpp_mode, dpp_seed=args.dpp_seed,
            listed_patches=m["listed_patches"], k_patches=m["k_patches"],
            n_candidate_cells=m["n_candidate_cells"], same_cell=m["same_cell"],
            budget=budget, budget_source=budget_src, gen=gen_cfg,
            system=system, prompt_text=s["prompt_text"],
            dpp_text=s["dpp_text"], coords_text=s["coords_text"],
            image_shas=s["image_shas"], n_image_tiles=n_image_tiles,
            gold=s["gold"], extra=extra, **kw)

    MODEL_REV = "unloaded"
    if args.dry_run:
        n_dry = args.limit or 3
        for split in [int(x) for x in args.splits.split(",")]:
            df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
            ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
            model_name = f"hardblink{split}pointscenter"
            # system 与真实跑批一致（上游 PromptLoader，纯文本，无需模型）
            sys.path.insert(0, str(ROOT / "upstream" / "internvl"))
            from prompts import PromptLoader  # noqa: E402
            loader = PromptLoader(problem=model_name)
            for mode in args.modes.split(","):
                system = loader.get_system_prompt("cot" if mode == "standard" else mode)
                if mode in ("pp", "tool"):
                    system = f"{system}\n\n{loader.get_icl_example(mode)}"
                got = 0
                for i in range(len(df)):
                    if got >= n_dry:
                        break
                    qid = int(df.iloc[i]["question_id"])
                    if len(ann.get(f"val_hardblink{split}_{qid}", [])) != split:
                        continue
                    if qid_filter and qid not in qid_filter:
                        continue
                    s = prepare(i, df, ann, split, mode)
                    rc.print_dry(record(s, split, mode, system, status="dry_run",
                                        pred=None, output=""))
                    got += 1
        return 0

    import torch
    from transformers import AutoModel, AutoTokenizer
    from icl_internvl3_blink import (build_transform, dynamic_preprocess,
                                     extract_choice)
    from ml_utils.utils import batch_chat_multi_image
    from prompts import PromptLoader

    path = MODEL_DIR / args.model
    print(f"loading {path}", flush=True)
    # 不能用 device_map="auto"：当前 transformers 的 infer_auto_device_map 会读
    # model.all_tied_weights_keys，而 InternVL 自定义模型没有该属性（只到 4.x 契约）。
    # 2B bf16 权重 4.4GB 单卡放得下，直接 .cuda() 更稳。
    # transformers 5.x 与上游锁定的 4.57 不兼容：5.x 在 _finalize_model_loading /
    # infer_auto_device_map 里读 model.all_tied_weights_keys（4.56 引入的新契约），
    # 而 InternVL 的自定义代码只定义了 _tied_weights_keys，于是 AttributeError。
    # 这里在加载前给动态模块的类补一个空 dict，等价于「没有 tied weights」，
    # 不改变权重语义（InternVL 的 lm_head 与 embed 本就不共享）。
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    try:
        _mc = get_class_from_dynamic_module(
            "modeling_internvl_chat.InternVLChatModel", str(path),
            trust_remote_code=True)
        if not hasattr(_mc, "all_tied_weights_keys"):
            _mc.all_tied_weights_keys = {}
    except Exception as _e:  # 类名变动时不影响主流程
        print(f"[warn] all_tied_weights_keys patch 跳过: {type(_e).__name__}", flush=True)

    model = AutoModel.from_pretrained(
        str(path), dtype=torch.bfloat16, low_cpu_mem_usage=True,
        use_flash_attn=True, trust_remote_code=True).eval()
    model = model.to(torch.bfloat16).cuda()
    # 8GB 卡上必须收紧：不关梯度 + 不清缓存时，生成阶段峰值会顶到 5.6GB 以上并 OOM
    model.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"dtype={next(model.parameters()).dtype} "
          f"cuda_alloc={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True, use_fast=False)
    transform = build_transform(input_size=448)
    tag = args.model.split("/")[-1]
    MODEL_REV = rc.model_fingerprint(path)
    print(f"model={args.model} rev={MODEL_REV} budget={budget}({budget_src}) "
          f"dpp_mode={args.dpp_mode} seed={args.dpp_seed} schema={rc.SCHEMA}",
          flush=True)

    n_img_tok_per_tile = int(getattr(model, "num_image_token", 256))

    def prep(im):
        tiles = dynamic_preprocess(im, image_size=448, use_thumbnail=True, max_num=12)
        pv = torch.stack([transform(t) for t in tiles])
        return pv, pv.size(0)

    for split in [int(x) for x in args.splits.split(",")]:
        df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
        ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text())
        loader = PromptLoader(problem=f"hardblink{split}pointscenter")

        for mode in args.modes.split(","):
            system = loader.get_system_prompt("cot" if mode == "standard" else mode)
            if mode in ("pp", "tool"):
                system = f"{system}\n\n{loader.get_icl_example(mode)}"
            model.system_message = system

            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"depth_{tag}_{split}p_{mode}{args.out_suffix}.jsonl"
            rc.guard_out_path(out_path, args.resume)
            done = set()
            if args.resume and out_path.exists():
                for line in out_path.read_text().splitlines():
                    if line.strip():
                        done.add(json.loads(line)["qid"])

            n = min(args.limit, len(df)) if args.limit else len(df)
            skipped = 0
            bs = max(1, int(getattr(args, "batch", 8)))
            i = 0
            while i < n:
                chunk = []
                while i < n and len(chunk) < bs:
                    qid = int(df.iloc[i]["question_id"])
                    i += 1
                    idx = f"val_hardblink{split}_{qid}"
                    if len(ann.get(idx, [])) != split:
                        skipped += 1
                        continue
                    if qid in done:
                        continue
                    if qid_filter and qid not in qid_filter:
                        continue

                    s = prepare(i - 1, df, ann, split, mode)
                    pv1, n1 = prep(s["im"])
                    if mode == "tool":
                        pvt, nt = prep(s["dep"])
                        pvs, npl = [pv1, pvt], [n1, nt]
                    else:
                        pvs, npl = [pv1], [n1]
                    chunk.append({"s": s, "pvs": pvs, "npl": npl})
                if not chunk:
                    continue

                t1 = time.time()
                errs = [None] * len(chunk)
                try:
                    pixel_values = torch.cat([p for c in chunk for p in c["pvs"]],
                                             dim=0).to(torch.bfloat16).cuda()
                    resps = batch_chat_multi_image(
                        model, tok, pixel_values,
                        [c["s"]["prompt_text"] for c in chunk],
                        [c["npl"] for c in chunk], gen_cfg,
                        think_closing_tokens=FORCE_THINK_AFTER)
                except Exception as e:
                    print(f"[{mode}/{split}p] 批 {len(chunk)} 失败 {type(e).__name__}: "
                          f"{str(e)[:150]}；降级逐条", flush=True)
                    torch.cuda.empty_cache()
                    resps = []
                    for c in chunk:
                        try:
                            pv = torch.cat(c["pvs"], dim=0).to(torch.bfloat16).cuda()
                            r = batch_chat_multi_image(
                                model, tok, pv, [c["s"]["prompt_text"]], [c["npl"]],
                                gen_cfg, think_closing_tokens=FORCE_THINK_AFTER)[0]
                        except Exception as e2:
                            print(f"[{mode}/{split}p] {c['s']['qid']} ERR "
                                  f"{type(e2).__name__}", flush=True)
                            r = ""
                            errs[len(resps)] = type(e2).__name__
                        resps.append(r)
                sec_batch = time.time() - t1
                gc.collect()
                torch.cuda.empty_cache()

                for c, resp, err in zip(chunk, resps, errs):
                    s = c["s"]
                    n_tiles = sum(c["npl"])
                    n_text = len(tok.encode(s["prompt_text"], add_special_tokens=False))
                    n_out = len(tok.encode(resp, add_special_tokens=False))
                    n_img = n_tiles * n_img_tok_per_tile
                    n_in_est = n_text + n_img
                    pred = extract_choice(resp, problem=f"hardblink{split}pointscenter")
                    status = rc.classify_status(pred, n_out, budget, error=err)
                    rec = record(s, split, mode, system,
                                 n_image_tiles=n_tiles,
                                 pred=pred, status=status, output=resp,
                                 n_in_tokens=n_in_est, n_text_tokens=n_text,
                                 n_image_tokens=n_img,
                                 n_out_tokens=n_out,
                                 # batch>1 时按批均摊，单独看 sec_total
                                 sec_gen=(sec_batch / max(len(chunk), 1)),
                                 sec_total=(sec_batch / max(len(chunk), 1)),
                                 extra_fields={"error": err,
                                               "n_in_tokens_src": "estimate",
                                               # sec：兼容按旧字段读耗时的脚本
                                               "sec": round(sec_batch /
                                                            max(len(chunk), 1), 2)})
                    rc.append_jsonl(out_path, rec)
                    mark = "OK " if rec["correct"] else ("x  " if pred else "-- ")
                    print(f"[{mode}/{split}p] {s['qid']} {mark} gold={s['gold']} "
                          f"pred={pred} tok={n_out}/{budget} "
                          f"{sec_batch/max(len(chunk),1):.1f}s/b (批{len(chunk)})",
                          flush=True)

            rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()] \
                if out_path.exists() else []
            if rows:
                n_ok = sum(1 for r in rows if r.get("correct"))
                n_ans = sum(1 for r in rows if r.get("pred"))
                n_cap = sum(1 for r in rows if r.get("status") == "truncated")
                print(f"\n== {tag} {mode} {split}p [{args.dpp_mode}]: 非空 {n_ok}/{n_ans} "
                      f"({100*n_ok/max(n_ans,1):.2f}%) 全量 {n_ok}/{len(rows)} "
                      f"({100*n_ok/len(rows):.2f}%) 撞顶={n_cap} 跳过={skipped}\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
