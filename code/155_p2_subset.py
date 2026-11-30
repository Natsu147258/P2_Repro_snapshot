"""155: 「相关网格 P²」/「按需补充 P²」/「随机 K 格 P²」生成器（路线 1 的输入侧）。

四组对照：
  full     上游原样，100 格
  subset   只保留候选点落入的格（3/4/5 格），grid 声明仍是 10×10
  adaptive subset + 仅当区间不可分辨时，对「仍可能最近」的候选补点级精确读数
  random   从 100 格里无放回随机抽 K 格，K = 该题 subset 的实际格数（去重后）

设计约束（务必保持）：
  - patch 边界用上游 `_grid_iter`，**不能自己 linspace**，否则与基线错格
  - 点位标注是原图像素（336×336），P² 坐标归一化到 0–1000，换算必须显式做
  - note 头原样照抄上游 NOTES["depth"]，只在 items 上裁剪，保证可比性
  - depth 值越大越近（0=最远，1=最近）
  - random 组与 subset 组共用同一句中性头行（`_list_note`），保证四组里
    只有「列了哪些格」这一处变量；随机性由记录里的 dpp_mode / dpp_seed 承担，
    不由 prompt 承担

用法：
  python 155_p2_subset.py --split 3 --qid 0 --mode subset
  python 155_p2_subset.py --split 3 --qid 0 --mode adaptive
  python 155_p2_subset.py --split 3 --qid 0 --mode random --seed 20261129
  python 155_p2_subset.py --summary          # 全量字符数/裁掉比例
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from importlib import import_module  # noqa: E402
pp = import_module("p2_generator")  # 46/61 同款入口（自带 NOTES 与 _grid_iter）

_s = importlib.util.spec_from_file_location("route1_common",
                                            ROOT / "code" / "route1_common.py")
rc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rc)

GRID = (10, 10)
TOTAL_PATCHES = GRID[0] * GRID[1]

HB = ROOT / "data" / "hardblink"
ANN = ROOT / "data" / "derived" / "points"


# ---------------- 网格与点位 ----------------

def patch_boxes(H: int, W: int) -> dict[int, tuple[int, int, int, int, int, int]]:
    """pid -> (y0, y1, x0, x1, xc_norm, yc_norm)，与上游完全一致。"""
    out = {}
    for p, y0, y1, x0, x1, xc, yc in pp._grid_iter(H, W, *GRID):
        out[p] = (y0, y1, x0, x1, int(xc * 1000 / W), int(yc * 1000 / H))
    return out


def patch_of_pixel(x: float, y: float, W: int, H: int) -> int:
    """原图像素 → patch id（1-based）。

    边界必须用与 `_grid_iter` **完全相同**的 `np.linspace(0, W, cols+1, dtype=int)`，
    不能归一化后 `//100`：336 图的实际边界是 0,33,67,100,…（33.6 的倍数取整），
    归一化后变成 0,98,199,…，不是 100 的整数倍，在格子边界附近会错格。
    """
    y_edges = np.linspace(0, H, GRID[0] + 1, dtype=int)
    x_edges = np.linspace(0, W, GRID[1] + 1, dtype=int)
    c = int(np.searchsorted(x_edges, x, side="right") - 1)
    r = int(np.searchsorted(y_edges, y, side="right") - 1)
    c = max(0, min(c, GRID[1] - 1))
    r = max(0, min(r, GRID[0] - 1))
    return r * GRID[1] + c + 1


def patch_stats(field: np.ndarray, boxes) -> dict[int, tuple[float, float, float]]:
    """pid -> (min, max, mean)。"""
    out = {}
    for p, (y0, y1, x0, x1, _, _) in boxes.items():
        v = field[y0:y1, x0:x1].astype(np.float32).reshape(-1)
        if v.size == 0:
            out[p] = (float("nan"), float("nan"), float("nan"))
        else:
            out[p] = (float(v.min()), float(v.max()), float(v.mean()))
    return out


# ---------------- 文本构造 ----------------

def header(rows: int, cols: int, extra: list[str] | None = None) -> list[str]:
    h = [
        "<perceptionprogram>",
        "modality: depth",
        "granularity: patch",
        "grid:",
        f"  rows: {rows}",
        f"  cols: {cols}",
        f'note: "{pp.NOTES["depth"].strip()}"',
    ]
    if extra:
        h.extend(extra)
    h.append("items:")
    return h


def item_lines(pid: int, c: tuple[int, int], lo: float, hi: float) -> list[str]:
    # 格式必须与上游 emit_perception_program 的 depth 分支一致（:.4g）。
    # 曾经用 :.4f，结果同一 patch 在 full 里写 0.01628、在 subset 里写 0.0163 ——
    # 等于悄悄改变了四组「深度证据的精度」，是必须消除的混杂。
    return [f"  - p: {pid}", f"    c: [{c[0]}, {c[1]}]", f"    r: [{lo:.4g}, {hi:.4g}]"]


def build_full(field: np.ndarray) -> str:
    """上游样例（Qwen 口径：add_relations=False，无 relations 块）。

    注意：InternVL runner 的 full 组走的是它自己的上游口径
    （add_relations=True + relation_cap=0，因 cap 检查在 append 之后会残留 1 条关系），
    与这里的文本差一个 relations 块。要复核 InternVL full 的字符数请直接用
    code/157_route1_pairs.py:full_chars()，不要用本函数。
    """
    t, _ = pp.emit_perception_program(
        modality="depth", field=field, seg=None, class_names=None,
        grid=GRID, add_relations=False, tau=0.15, relation_cap=0)
    return t


def _list_note(n_listed: int) -> str:
    """subset / random / adaptive 共用同一句中性头行（Muse Gate 1 裁定）。

    三条边界，都是「别引入新变量」的推论：
      - 不写 "(only those containing a candidate point)"：对 random 组是假话，
        而我们又不允许给 random 组换一句措辞（那就变成两个变量）。
      - 不写 "(a random subset of patches)"：如实，但会让模型知道证据被稀释，
        这一认知差异会混进组间差。随机性由记录里的 dpp_mode / dpp_seed 承担。
      - 保留 "All other patches are omitted."：这句对 subset 与 random 两组都成立
        （random 组的其余 96–97 格确实没列出来），是真陈述，不该删。
    """
    return (f"subset: {n_listed} of {TOTAL_PATCHES} patches are listed below. "
            f"All other patches are omitted.")


def _patch_list_text(field: np.ndarray, pids: list[int], note: str) -> str:
    """按给定 patch id 列表拼 P² 文本体。subset / random 共用同一条路径。"""
    boxes = patch_boxes(*field.shape)
    stats = patch_stats(field, boxes)
    lines = header(*GRID, extra=[note])
    for p in pids:
        lo, hi, _ = stats[p]
        _, _, _, _, xn, yn = boxes[p]
        lines += item_lines(p, (xn, yn), lo, hi)
    lines.append("</perceptionprogram>")
    return "\n".join(lines)


def build_subset(field: np.ndarray, keep: list[int]) -> str:
    uniq = sorted(set(keep))  # 两点可能落在同一格，必须去重，否则同一 patch 会重复列出
    return _patch_list_text(field, uniq, _list_note(len(uniq)))


def build_random(field: np.ndarray, keep: list[int], seed: int,
                 split: int, qid: int) -> str:
    """随机 K 格：K 严格等于该题 subset 的去重格数，抽取由 (seed, split, qid) 定死。

    为什么不带「候选点格」：Random-K 的用途是证明收益来自「按问题选格」，
    一旦把相关格塞进随机组，对照组就被人为抬高了。
    """
    pids = listed_patches("random", keep, seed=seed, split=split, qid=qid)
    return _patch_list_text(field, pids, _list_note(len(pids)))


def candidate_cells(cands) -> tuple[list[int], int, bool]:
    """候选点所在格：返回 (去重后 pid 列表, 格数, 是否存在两点同格)。"""
    pids = [p for p, _, _ in cands.values()]
    return sorted(set(pids)), len(set(pids)), len(pids) != len(set(pids))


def listed_patches(mode: str, pids: list[int], *, seed: int,
                   split: int, qid: int) -> list[int]:
    """该组实际列出的 patch id（与文本内容同源，runner 直接记日志）。"""
    uniq = sorted(set(pids))
    if mode == "random":
        return rc.pick_random_patches(len(uniq), seed, split, qid,
                                      total=TOTAL_PATCHES)
    if mode in ("subset", "adaptive"):
        return uniq
    raise ValueError(f"{mode} 不是裁剪模式")


def decide(cands: dict[str, tuple[int, float, float]], stats) -> tuple[bool, list[str]]:
    """区间能否唯一判定最近点。

    cands: label -> (pid, x, y)
    返回 (decidable, 仍需补读数的 label 列表)
    """
    lo = {L: stats[p][0] for L, (p, _, _) in cands.items()}
    hi = {L: stats[p][1] for L, (p, _, _) in cands.items()}
    # 某点 i 的区间下界高于所有其他点的上界 → 它必然最近
    for L in cands:
        others = [hi[M] for M in cands if M != L]
        if others and lo[L] > max(others):
            return True, []
    # 不可判：保留所有「上界不低于全局最大下界」的候选（其余必然不是最近）
    max_lo = max(lo.values())
    alive = [L for L in cands if hi[L] >= max_lo]
    return False, alive


def build_adaptive(field: np.ndarray, cands: dict[str, tuple[int, float, float]],
                   stats, boxes) -> str:
    ok, alive = decide(cands, stats)
    keep = [p for p, _, _ in cands.values()]
    base = build_subset(field, keep)
    if ok:
        return base
    lines = base.split("\n")
    tail = lines.pop()  # </perceptionprogram>
    lines.append("point-samples:")
    for L in sorted(alive):
        pid, x, y = cands[L]
        v = float(field[int(round(y)), int(round(x))])
        xn = int(round(x / field.shape[1] * 1000))
        yn = int(round(y / field.shape[0] * 1000))
        lines.append(f'  - b: "{L}"')
        lines.append(f"    c: [{xn}, {yn}]")
        lines.append(f"    r: {v:.6f}")
    lines.append(tail)
    return "\n".join(lines)


# ---------------- 数据装载 ----------------

def load_case(split: int, qid: int):
    ann = json.loads((ANN / f"annotations_hardblink{split}.json").read_text(encoding="utf-8"))
    pts = ann[f"val_hardblink{split}_{qid}"]
    field = np.load(HB / "depth" / f"blink{split}" / f"{qid}_depth.npy").astype(np.float32)
    H, W = field.shape
    cands = {it["label"]: (patch_of_pixel(it["x"], it["y"], W, H),
                           float(it["x"]), float(it["y"])) for it in pts}
    return field, cands


def build(mode: str, field: np.ndarray, cands, *, seed: int | None = None,
          split: int | None = None, qid: int | None = None) -> str:
    """cands: {label: (pid, x, y)}。random 组必须给 seed/split/qid。"""
    if mode == "full":
        return build_full(field)
    if mode == "random":
        if seed is None or split is None or qid is None:
            raise ValueError("mode=random 需要显式 seed / split / qid（随机组必须可复现）")
        return build_random(field, [p for p, _, _ in cands.values()], seed, split, qid)
    boxes = patch_boxes(*field.shape)
    stats = patch_stats(field, boxes)
    if mode == "subset":
        return build_subset(field, [p for p, _, _ in cands.values()])
    if mode == "adaptive":
        return build_adaptive(field, cands, stats, boxes)
    raise ValueError(mode)


# ---------------- CLI ----------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--qid", type=int, default=0)
    ap.add_argument("--mode", default="subset",
                    choices=["full", "subset", "adaptive", "random"])
    ap.add_argument("--seed", type=int, default=rc.DEFAULT_DPP_SEED,
                    help="random 组的固定随机种子")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        import pandas as pd
        print("| 点数 | n | 两点同格 | 区间可判 | 可判中正确 | 点读数排序正确 | 合并上限 |")
        print("|---|---|---|---|---|---|---|")
        for split in (3, 4, 5):
            df = pd.read_parquet(HB / "data" / f"blink{split}.parquet")
            gold = {int(r.question_id): str(r.answer_letter).strip() for r in df.itertuples()}
            n = dec = dec_ok = pt_ok = comb_ok = dup_n = 0
            for qid, g in gold.items():
                try:
                    field, cands = load_case(split, qid)
                except (FileNotFoundError, KeyError):
                    continue
                boxes = patch_boxes(*field.shape)
                stats = patch_stats(field, boxes)
                ok, _ = decide(cands, stats)
                n += 1
                _pids = [p for p, _, _ in cands.values()]
                dup_n += len(_pids) != len(set(_pids))
                pv = {L: float(field[int(round(y)), int(round(x))])
                      for L, (_, x, y) in cands.items()}
                pred_pt = max(pv, key=pv.get)
                pt_ok += pred_pt == g
                if ok:
                    dec += 1
                    lo = {L: stats[p][0] for L, (p, _, _) in cands.items()}
                    hi = {L: stats[p][1] for L, (p, _, _) in cands.items()}
                    pred_i = None
                    for L in cands:
                        others = [hi[M] for M in cands if M != L]
                        if others and lo[L] > max(others):
                            pred_i = L
                            break
                    hit = pred_i == g
                    dec_ok += hit
                    comb_ok += hit
                else:
                    comb_ok += pred_pt == g
            if not n:
                continue
            print(f"| {split} | {n} | {dup_n}（{100*dup_n/n:.1f}%） | "
                  f"{dec}（{100*dec/n:.1f}%） | "
                  f"{100*dec_ok/max(dec,1):.1f}% | {100*pt_ok/n:.1f}% | "
                  f"**{100*comb_ok/n:.1f}%** |")
        print("\n合并上限 = 区间可判的用区间判，不可判的用点读数排序，两步都取最优。")
        print("这个数是 adaptive 规则的**规则天花板**，不含模型。")
        print("「两点同格」= 有两个候选点落在同一 patch，subset 组的区间对它们完全相同，"
              "该情形下 subset 组结构性无法区分（不是模型问题），必须靠 adaptive 补读数。")
        return 0

    if args.summary:
        print("| 点数 | n | full 字符 | subset | 裁掉 | adaptive | 补读数占比 |")
        print("|---|---|---|---|---|---|---|")
        for split in (3, 4, 5):
            n = len(json.loads((ANN / f"annotations_hardblink{split}.json")
                               .read_text(encoding="utf-8")))
            qids = range(min(n, 124))
            cf, cs, ca, nad = [], [], [], 0
            for q in qids:
                try:
                    field, cands = load_case(split, q)
                except FileNotFoundError:
                    continue
                f_ = build("full", field, cands)
                s_ = build("subset", field, cands)
                a_ = build("adaptive", field, cands)
                cf.append(len(f_)); cs.append(len(s_)); ca.append(len(a_))
                if "point-samples:" in a_:
                    nad += 1
            if not cf:
                continue
            mf, ms, ma = st.median(cf), st.median(cs), st.median(ca)
            print(f"| {split} | {len(cf)} | {mf:.0f} | {ms:.0f} | "
                  f"**{100*(1-ms/mf):.1f}%** | {ma:.0f} | {100*nad/len(cf):.1f}% |")
        return 0

    field, cands = load_case(args.split, args.qid)
    txt = build(args.mode, field, cands, seed=args.seed,
                split=args.split, qid=args.qid)
    pids, k, same = candidate_cells(cands)
    print(f"# split={args.split} qid={args.qid} mode={args.mode} "
          f"chars={len(txt)} patches={len(cands)} cells={k} same_cell={same}")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
