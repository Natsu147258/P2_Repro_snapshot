"""157: 路线 1 配对实验汇总（full / subset / adaptive 三组）+ McNemar。

为什么必须配对：三组跑的是同一批 qid、同一模型、同一生成参数，
唯一变量是 depth P² 文本。非配对比较会把人眼看不见的题目难度差算进组间差。

指标：
  - 准确率（只看三组都完成的 qid，保证分母一致）
  - 平均输入字符数（runner 记的 prompt_chars，含 coords_pp + depth_pp）
  - 撞顶条目数（status == "truncated"；老记录缺 budget/n_out_tokens 时
    单列「未知」，不当成 0 —— 见 route1_common.is_truncated）
  - McNemar 精确二项检验（配对，双侧）

用法：
  python 157_route1_pairs.py --model InternVL3_5-2B-MPO --suffix _r1 --write
  python 157_route1_pairs.py --model InternVL3_5-2B-MPO --suffix _r1random \\
      --outdir results/route1_v2        # route1_v2 结果放在子目录
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
GROUPS = ["full", "subset", "adaptive"]

_s = importlib.util.spec_from_file_location(
    "route1_common", ROOT / "code" / "route1_common.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)


def load(path: pathlib.Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[int(r["qid"])] = r
    return out


_D155 = None
_D46 = None


def full_chars(split: int, qid: int, *, add_relations: bool = True,
               relation_cap: int = 0) -> int:
    """旧结果没记 prompt_chars；用 runner 同一条路径（depth_pp_block）离线重算。

    注意不能用 155.build_full：它不生成 relations 块，而历史正式结果走的是
    depth_pp_block(add_relations=True, relation_cap=0) —— 上游在 cap=0 时仍残留
    一行裸 `relations:`，两者差 11 字符。route1_v2 的 InternVL full 用
    --no-add-relations，所以 add_relations 必须由调用方按该组记录里实际的值传进来，
    不能在这里写死 True。
    """
    global _D155, _D46
    import importlib.util
    if _D155 is None:
        s = importlib.util.spec_from_file_location(
            "d155", ROOT / "code" / "155_p2_subset.py")
        _D155 = importlib.util.module_from_spec(s)
        s.loader.exec_module(_D155)
    if _D46 is None:
        s2 = importlib.util.spec_from_file_location(
            "d46", ROOT / "code" / "46_run_depth.py")
        _D46 = importlib.util.module_from_spec(s2)
        s2.loader.exec_module(_D46)
    return len(_D46.depth_pp_block(ROOT / "data" / "hardblink" / "depth" /
                                  f"blink{split}" / f"{qid}_depth.npy",
                                  add_relations=add_relations,
                                  relation_cap=relation_cap))


def binom_two_sided(b: int, c: int) -> float:
    """McNemar 精确检验：H0 下 b/(b+c) ~ Bin(b+c, 0.5)，双侧。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap(pa: list[bool], pb: list[bool], iters: int = 10000,
                     seed: int = 20261125) -> tuple[float, float]:
    """配对 bootstrap：对 qid 重采样，返回准确率差 (b-a) 的 95% 百分位区间。"""
    import random
    rng = random.Random(seed)
    n = len(pa)
    diffs = []
    for _ in range(iters):
        sa = sb = 0
        for _ in range(n):
            i = rng.randrange(n)
            sa += pa[i]
            sb += pb[i]
        diffs.append(100 * (sb - sa) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="InternVL3_5-2B-MPO")
    ap.add_argument("--suffix", default="_r1")
    ap.add_argument("--splits", default="3,4,5")
    ap.add_argument("--outdir", default="results",
                    help="结果目录（相对 ROOT 或绝对路径）。route1_v2 用 results/route1_v2")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    res_dir = (ROOT / args.outdir) if not pathlib.Path(args.outdir).is_absolute() \
        else pathlib.Path(args.outdir)

    out: list[str] = []
    w = out.append
    w("# 路线 1 配对实验：完整 P² / 相关网格 P² / 按需补充 P²\n")
    w(f"> 模型 `{args.model}`，三组同批 qid、同生成参数，仅 depth P² 文本不同。")
    w("> 由 `code/157_route1_pairs.py` 生成。\n")

    for split in [int(x) for x in args.splits.split(",")]:
        data: dict[str, dict[int, dict]] = {}
        for g in GROUPS:
            p = res_dir / f"depth_{args.model}_{split}p_pp{args.suffix}{g}.jsonl"
            if p.exists():
                data[g] = load(p)
            elif g == "full":
                # full 组直接用正式结果（无后缀），避免为了配对重跑一遍
                legacy = res_dir / f"depth_{args.model}_{split}p_pp.jsonl"
                if legacy.exists():
                    data[g] = load(legacy)
                    print(f"[info] full 组用正式结果 {legacy.name}")
        if len(data) < 2:
            w(f"## {split} 点\n\n（缺文件，跳过：现有 {list(data)}）\n")
            continue

        common = set.intersection(*[set(d) for d in data.values()])
        common = sorted(common)
        if not common:
            w(f"## {split} 点\n\n（无共同 qid）\n")
            continue

        w(f"## {split} 点（n={len(common)}）\n")
        w("| 组 | 准确率 | 平均输入字符 | 相对 full | 撞顶（「未知」单列） |")
        w("|---|---|---|---|---|")
        base_chars = None
        acc = {}
        # full 组的 relations 开关按记录里实际用的值（route1_v2 InternVL 为 False），
        # 用来离线重算字符数；老记录没有该字段 → 上游默认 True
        full_rel = (rc.add_relations_of(next(iter(data["full"].values())))
                    if data.get("full") else True)
        for g in GROUPS:
            if g not in data:
                continue
            rows = [data[g][q] for q in common]
            ok = sum(1 for r in rows if r.get("correct") is True)
            a = 100 * ok / len(rows)
            acc[g] = (ok, len(rows))
            ch = [r.get("prompt_chars") or 0 for r in rows]
            if not any(ch) and g == "full":
                ch = [full_chars(split, q, add_relations=full_rel,
                                 relation_cap=0) for q in common]
            mc = sum(ch) / len(ch) if ch else 0
            if g == "full":
                base_chars = mc
            cap = rc.fmt_truncated(rows)
            rel = f"{(mc/base_chars):.2f}×" if base_chars else "-"
            w(f"| {g} | **{a:.1f}%**（{ok}/{len(rows)}） | {mc:.0f} | {rel} | {cap} |")
        w("")
        if full_rel is False:
            w("> full 组用 `--no-add-relations` 跑（无裸 `relations:` 行）："
              "约 7% 的样本与上游默认 prompt 差 11 字符，其余样本逐字节相同"
              "（生成器只在找到关系时才残留那行）；这是 route1_v2 的有意选择。\n")

        # 全量口径：以 full 的 qid 全集为分母，缺记录/未答一律计错（论文惯例）
        if "full" in data:
            universe = sorted(data["full"])
            w(f"全量口径（分母 = full 全集 n={len(universe)}，未答计错）：")
            for g in GROUPS:
                if g not in data:
                    continue
                ok = sum(1 for q in universe if data[g].get(q, {}).get("correct") is True)
                miss = len(universe) - len([q for q in universe if q in data[g]])
                w(f"- {g}：{ok}/{len(universe)} = **{100*ok/len(universe):.1f}%**"
                  + (f"（缺记录 {miss} 条）" if miss else ""))
            w("")
        if "full" in acc:
            for g in GROUPS[1:]:
                if g not in acc:
                    continue
                b = c = 0
                for q in common:
                    a_ok = data["full"][q].get("correct") is True
                    b_ok = data[g][q].get("correct") is True
                    if a_ok and not b_ok:
                        b += 1
                    elif b_ok and not a_ok:
                        c += 1
                p = binom_two_sided(b, c)
                verdict = "无显著差异" if p >= 0.05 else (f"{g} 更差" if b > c else f"{g} 更优")
                lo, hi = paired_bootstrap(
                    [data["full"][q].get("correct") is True for q in common],
                    [data[g][q].get("correct") is True for q in common])
                w(f"- **full vs {g}**：full 对而 {g} 错 {b} 条，反之 {c} 条，"
                  f"McNemar 精确 p = {p:.3f} → {verdict}；"
                  f"Δ 准确率 95% CI [{lo:+.1f}, {hi:+.1f}]pp")
            w("")

    txt = "\n".join(out) + "\n"
    print(txt)
    if args.write:
        d = ROOT / "docs"
        (d / "route1_pilot.md").write_text(txt, encoding="utf-8")
        print(f"[written] {d/'route1_pilot.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
