"""158: 路线 1 的 token 成本与机制拆解。

两个问题：
  1. 字符数降 70% 是真的省 token 吗？（用 InternVL 自己的 tokenizer 计，别用字符估）
  2. 增益是均匀分布，还是集中在「区间本就分不开」的难样本上？

计 token 只加载 tokenizer，不加载模型，内存占用小。

撞顶口径与 157 一致：走 route1_common.is_truncated（status == "truncated"），
不再写死 4600 这类预算数字；判不了的记录单列「未知」。
被撞顶的记录 `correct` 为 null，如果不单列，就会被静默算成「答错」。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
HB = ROOT / "data" / "hardblink"

_s = importlib.util.spec_from_file_location(
    "route1_common", ROOT / "code" / "route1_common.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)


def mod(name: str, rel: str):
    s = importlib.util.spec_from_file_location(name, ROOT / "code" / rel)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="InternVL3_5-2B-MPO")
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--outdir", default="results",
                    help="结果目录（相对 ROOT 或绝对路径）。route1_v2 用 results/route1_v2")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    res_dir = (ROOT / args.outdir) if not pathlib.Path(args.outdir).is_absolute() \
        else pathlib.Path(args.outdir)

    d155 = mod("d155", "155_p2_subset.py")
    d46 = mod("d46", "46_run_depth.py")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(ROOT / "data" / "models" / "ivl" / args.model), trust_remote_code=True,
        use_fast=False)

    def load_group(tag: str) -> dict[int, dict]:
        p = res_dir / f"depth_{args.model}_{args.split}p_pp{tag}.jsonl"
        if not p.exists():
            return {}
        return {json.loads(l)["qid"]: json.loads(l)
                for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}

    F = load_group("")
    S = load_group("_r1subset")
    A = load_group("_r1adaptive")
    common = sorted(set(F) & set(S) & set(A))
    if not common:
        print("没有三组共有的 qid"); return 1

    import pandas as pd
    df = pd.read_parquet(HB / "data" / f"blink{args.split}.parquet")
    ann = json.loads((ROOT / "data" / "derived" / "points" /
                      f"annotations_hardblink{args.split}.json").read_text())

    rows = []
    # full 组的 relations 开关按记录里实际用的值（route1_v2 InternVL 为 False）
    full_rel = rc.add_relations_of(next(iter(F.values()))) if F else True
    for q in common:
        row = df[df["question_id"] == q].iloc[0]
        items = ann[f"val_hardblink{args.split}_{q}"]
        field, cands = d155.load_case(args.split, q)
        coords = d46.coords_pp_block(items, 336, 336)
        qtext = str(row["question"]).strip()
        texts = {
            "full": d46.depth_pp_block(HB / "depth" / f"blink{args.split}" /
                                       f"{q}_depth.npy", add_relations=full_rel,
                                       relation_cap=0),
            "subset": d155.build("subset", field, cands),
            "adaptive": d155.build("adaptive", field, cands),
        }
        ntok = {k: len(tok.encode(f"{qtext}\n{coords}\n{v}", add_special_tokens=False))
                for k, v in texts.items()}
        stats = d155.patch_stats(field, d155.patch_boxes(*field.shape))
        dec, _ = d155.decide(cands, stats)
        pids = [p for p, _, _ in cands.values()]
        rows.append({"qid": q, "decidable": bool(dec),
                     "dup": len(pids) != len(set(pids)), "ntok": ntok,
                     "correct": {"full": F[q].get("correct") is True,
                                 "subset": S[q].get("correct") is True,
                                 "adaptive": A[q].get("correct") is True}})

    out = []
    w = out.append
    w("# 路线 1：token 成本与机制拆解\n")
    w(f"> `{args.model}`，{args.split} 点，n={len(rows)}（三组共同 qid）。"
      "由 `code/158_route1_cost.py` 生成。\n")

    w("## 1. 真实 token 成本（InternVL tokenizer 实计，含问题与坐标块）\n")
    w("| 组 | 输入 token 中位 | 均值 | 相对 full |")
    w("|---|---|---|---|")
    base = st.median([r["ntok"]["full"] for r in rows])
    for g in ("full", "subset", "adaptive"):
        vals = [r["ntok"][g] for r in rows]
        w(f"| {g} | {st.median(vals):.0f} | {st.mean(vals):.0f} | "
          f"{st.median(vals)/base:.2f}× |")
    w("")

    # 撞顶披露：撞顶记录 correct=null，若不单列会被静默算成「答错」
    groups = {"full": F, "subset": S, "adaptive": A}
    caps = {g: rc.count_truncated([d[q] for q in common]) for g, d in groups.items()}
    w("### 撞顶披露（status == \"truncated\"；判不了的单列「未知」）\n")
    w("| 组 | 定撞顶 | 未知 |")
    w("|---|---|---|")
    for g in ("full", "subset", "adaptive"):
        hit, unk = caps[g]
        w(f"| {g} | {hit} | {unk} |")
    w("")
    if any(h for h, _ in caps.values()):
        w("> 撞顶条目的 `correct` 为 null。下面各表沿用论文惯例**按答错计入分母**，"
          "所以读准确率时要连带看这张表：撞顶多的组会被低估。\n")
    if any(u for _, u in caps.values()):
        w("> 「未知」= 该批记录缺 `budget`（或 `n_out_tokens`），无法判定是否撞顶；"
          "**不等于**未撞顶。旧 runner 只写 status 不写 budget，且把撞顶混在 "
          "unresolved 里，所以老结果这一列必然是「未知」。\n")

    w("## 2. 增益是否集中在「区间本就分不开」的样本\n")
    w("| 分层 | n | full | subset | adaptive | Δ(subset−full) |")
    w("|---|---|---|---|---|---|")
    for label, sel in (("区间可判", [r for r in rows if r["decidable"]]),
                       ("区间不可判", [r for r in rows if not r["decidable"]])):
        if not sel:
            continue
        n = len(sel)
        f_ok = sum(1 for r in sel if r["correct"]["full"])
        s_ok = sum(1 for r in sel if r["correct"]["subset"])
        a_ok = sum(1 for r in sel if r["correct"]["adaptive"])
        w(f"| {label} | {n} | {100*f_ok/n:.1f}% | {100*s_ok/n:.1f}% | "
          f"{100*a_ok/n:.1f}% | {100*(s_ok-f_ok)/n:+.1f}pp |")
    w("")

    # 同格分层：两点落在同一 patch 时，subset 给出的区间完全相同，
    # 结构性无法区分；这是 adaptive 唯一有理论收益的场景（5 点题占 12.1%）。
    w("## 2b. 按「是否存在两点同格」分层\n")
    w("| 分层 | n | full | subset | adaptive | Δ(subset−full) | Δ(adaptive−subset) |")
    w("|---|---|---|---|---|---|---|")
    for label, sel in (("有两点同格", [r for r in rows if r["dup"]]),
                       ("无同格", [r for r in rows if not r["dup"]])):
        if not sel:
            continue
        m = len(sel)
        f_ok = sum(1 for r in sel if r["correct"]["full"])
        s_ok = sum(1 for r in sel if r["correct"]["subset"])
        a_ok = sum(1 for r in sel if r["correct"]["adaptive"])
        w(f"| {label} | {m} | {100*f_ok/m:.1f}% | {100*s_ok/m:.1f}% | "
          f"{100*a_ok/m:.1f}% | {100*(s_ok-f_ok)/m:+.1f}pp | "
          f"{100*(a_ok-s_ok)/m:+.1f}pp |")
    w("")

    n = len(rows)
    w("## 3. 三组一致 / 翻转的分布\n")
    same = sum(1 for r in rows if r["correct"]["full"] == r["correct"]["subset"])
    gain = sum(1 for r in rows if r["correct"]["subset"] and not r["correct"]["full"])
    loss = sum(1 for r in rows if r["correct"]["full"] and not r["correct"]["subset"])
    w(f"- 结果相同 {same}/{n}（{100*same/n:.1f}%），subset 转对 {gain}，转错 {loss}")
    both_wrong = sum(1 for r in rows
                     if not any(r["correct"].values()))
    w(f"- 三组全错的样本 {both_wrong}/{n}（{100*both_wrong/n:.1f}%）——裁剪救不回来的硬样本")
    w("")

    txt = "\n".join(out) + "\n"
    print(txt)
    if args.write:
        out_md = ROOT / "docs" / f"route1_cost_{args.split}p.md"
        out_md.write_text(txt, encoding="utf-8")
        print(f"[written] docs/{out_md.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
