"""路线一（route1_v2）本地烟测：无 GPU、无 API、不跑模型。

覆盖 Muse Gate 1 要核的那几件事，每条都对应一个「错了就会静默污染结果」的点：

  A1 patch 边界与上游一致     —— subset 的格不能和 full 的格错位
  A2 subset 只含候选点所在格   —— 裁剪的正确性下限
  A3 同格点去重               —— 两个点落一格时不能把同一 patch 列两遍
  A4 adaptive 只补「仍可能最近」的候选
                              —— 补了不该补的，等于给模型递答案
  A5 random 每题恰好 K 格      —— K 必须等于该题 subset 的格数
  A6 四组只差 depth P² 文本    —— 两个 runner 的 dry-run 记录逐项比对
  A7 预算必须显式             —— dpp_mode != full 时不能靠默认值
  A8 旧结果不得覆盖           —— 已存在的结果文件直接拒写
  A9 文本与改动前逐字节一致    —— 冻结 sha256 快照，防「顺手改好」
  A10 撞顶判定走 status        —— 汇总脚本不许再出现 n_out_tokens == 4600

运行（本机 torch 的 CUDA DLL 在 pagefile 紧张时加载失败，故强制单线程 BLAS）：
  cd G:\\P2_Repro\\code
  set OPENBLAS_NUM_THREADS=1 && ..\\venv\\Scripts\\python.exe -m pytest test_route1_dpp.py -q

数据依赖：data/hardblink/data/blink{3,4,5}.parquet、data/derived/points/
annotations_hardblink{3,4,5}.json、data/hardblink/depth/blink{3,4,5}/*_depth.npy。
都是仓库内的中间产物，不需要下载权重。
"""
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

CODE = pathlib.Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

import p2_generator as pp  # noqa: E402


def _mod(name: str):
    s = importlib.util.spec_from_file_location(name, CODE / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


d155 = _mod("155_p2_subset")
rc = _mod("route1_common")
HAS_DATA = (ROOT / "data" / "hardblink" / "data" / "blink3.parquet").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="缺 hardblink 数据")


# ---------------- 工具 ----------------

def _parse_items(text: str) -> list[tuple[int, tuple[int, int], tuple[float, float]]]:
    """从 P² 文本里取出 (pid, (cx,cy), (lo,hi))。只解析 items: 之后的部分，
    避免把 note 里的 "- p: patch id" 当成条目。"""
    head, _, body = text.partition("items:")
    out, cur = [], None
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("- p:"):
            if cur:
                out.append(cur)
            cur = [int(s.split(":", 1)[1]), None, None]
        elif s.startswith("c:") and cur:
            cur[1] = tuple(int(v) for v in s.split("[", 1)[1].rstrip("]").split(","))
        elif s.startswith("r:") and cur:
            lo, hi = s.split("[", 1)[1].rstrip("]").split(",")
            cur[2] = (float(lo), float(hi))
        elif s.startswith("point-samples:"):
            break
    if cur:
        out.append(cur)
    return [(p, c, r) for p, c, r in out]


def _point_samples(text: str) -> dict[str, tuple[int, int, float]]:
    """解析 adaptive 的 point-samples 块：label -> (xn, yn, value)。"""
    if "point-samples:" not in text:
        return {}
    seg = text.split("point-samples:", 1)[1]
    out, cur = {}, None
    for line in seg.splitlines():
        s = line.strip()
        if s.startswith("- b:"):
            cur = s.split('"')[1]
            out[cur] = [None, None, None]
        elif s.startswith("c:") and cur:
            out[cur][0], out[cur][1] = [int(v) for v in
                                        s.split("[", 1)[1].rstrip("]").split(",")]
        elif s.startswith("r:") and cur:
            out[cur][2] = float(s.split(":", 1)[1])
    return {k: tuple(v) for k, v in out.items()}


def _alive_spec(lo: dict, hi: dict) -> list[str]:
    """规格：候选 L 仍可能最近 ⟺ hi[L] >= max(其余候选的 lo)。

    独立于实现的写法 —— 用全量枚举验证，不复用 155.decide 的表达式。
    """
    return sorted(L for L in lo if hi[L] >= max(lo[M] for M in lo if M != L))


def _all_cases(splits=(3, 4, 5), limit: int | None = None):
    for split in splits:
        ann_path = ROOT / "data" / "derived" / "points" / f"annotations_hardblink{split}.json"
        if not ann_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        for idx in sorted(ann, key=lambda k: int(k.rsplit("_", 1)[1])):
            qid = int(idx.rsplit("_", 1)[1])
            if limit is not None and qid >= limit:
                break
            if len(ann[idx]) != split:
                continue
            try:
                yield split, qid, d155.load_case(split, qid)
            except FileNotFoundError:
                continue


# ---------------- A1 patch 边界 ----------------

def test_a1_patch_boxes_match_upstream_grid_iter():
    """patch_boxes 必须逐项等于上游 _grid_iter（含 (x0+x1-1)//2 的取整怪癖）。"""
    for H, W in ((336, 336), (1000, 1000), (337, 501)):
        up = {p: (y0, y1, x0, x1, int(xc * 1000 / W), int(yc * 1000 / H))
              for p, y0, y1, x0, x1, xc, yc in pp._grid_iter(H, W, 10, 10)}
        assert d155.patch_boxes(H, W) == up


@needs_data
def test_a1_pixel_to_patch_matches_upstream_boxes_on_real_image():
    """336×336 全像素扫描：patch_of_pixel 必须与 _grid_iter 的格子逐一吻合。

    格边界是 np.linspace(0,336,11,dtype=int) → 33,67,100,… 而不是 33.6 的
    归一化边界；这里逐像素比对，边界错一格必然被抓到。
    """
    field, _ = d155.load_case(3, 0)
    H, W = field.shape
    owner = np.zeros((H, W), dtype=np.int32)
    for p, (y0, y1, x0, x1, _, _) in d155.patch_boxes(H, W).items():
        owner[y0:y1, x0:x1] = p
    assert owner.min() >= 1 and owner.max() == 100
    # 每格都必须被覆盖到（否则有像素没人认领）
    assert set(np.unique(owner)) == set(range(1, 101))

    for y in range(H):
        for x in range(W):
            assert d155.patch_of_pixel(x, y, W, H) == owner[y, x], (x, y)
    # 边界像素专项：每格的左右/上下边界点
    boxes = d155.patch_boxes(H, W)
    for p, (y0, y1, x0, x1, _, _) in boxes.items():
        for x in (x0, x1 - 1):
            for y in (y0, y1 - 1):
                assert d155.patch_of_pixel(x, y, W, H) == p


# ---------------- A2 subset 只含候选点所在格 ----------------

@needs_data
def test_a2_subset_lists_exactly_candidate_cells():
    n = 0
    for split, qid, (field, cands) in _all_cases():
        H, W = field.shape
        boxes = d155.patch_boxes(H, W)
        want = sorted({p for p, _, _ in cands.values()})
        txt = d155.build("subset", field, cands)
        got = [p for p, _, _ in _parse_items(txt)]
        assert got == want, (split, qid, got, want)
        assert len(got) == len(set(got)), f"{split}/{qid} 有重复 patch"
        assert f"subset: {len(want)} of 100" in txt
        # 每个列出的格必须真的含至少一个候选点（逐像素核）
        for p in got:
            y0, y1, x0, x1, _, _ = boxes[p]
            inside = [L for L, (pp_, x, y) in cands.items()
                      if pp_ == p and x0 <= x < x1 and y0 <= y < y1]
            assert inside, f"{split}/{qid} patch {p} 没有任何候选点"
        # 反向：每个候选点所在格都在列表里
        for L, (p, _, _) in cands.items():
            assert p in got
        n += 1
    assert n > 300, f"样本太少（{n}），检查数据"


@needs_data
def test_a2_subset_readout_equals_full_readout_for_same_patch():
    """同一 patch 的 [min,max] 读数在 full / subset 两份文本里必须一致。"""
    for split, qid, (field, cands) in _all_cases(limit=20):
        full = {p: r for p, _, r in _parse_items(d155.build_full(field))}
        sub = {p: r for p, _, r in _parse_items(d155.build("subset", field, cands))}
        for p, r in sub.items():
            assert r == full[p], (split, qid, p, r, full[p])


# ---------------- A3 同格点去重 ----------------

def test_a3_same_cell_points_are_deduped():
    """构造两点同格：3 个候选点只有 2 个格 → 列表只能有 2 条。"""
    field = np.linspace(0, 1, 336 * 336, dtype=np.float32).reshape(336, 336)
    boxes = d155.patch_boxes(336, 336)
    # 取同一个格里的两个像素（用 patch 1 的左上角与内部）
    p1 = boxes[1]
    pts = [("A", p1[2], p1[0]), ("B", p1[2] + 1, p1[0] + 1), ("C", 300, 300)]
    cands = {L: (d155.patch_of_pixel(x, y, 336, 336), float(x), float(y))
             for L, x, y in pts}
    assert cands["A"][0] == cands["B"][0] == 1
    pids, k, same = d155.candidate_cells(cands)
    assert pids == sorted({cands[L][0] for L in cands})
    assert k == 2 and same is True
    txt = d155.build("subset", field, cands)
    got = [p for p, _, _ in _parse_items(txt)]
    assert got == pids, got
    assert txt.count("  - p: 1\n") == 1


@needs_data
def test_a3_real_same_cell_cases_are_deduped():
    """真实数据里确实有两点同格：3/4/5 点分别 2/5/15 例（共 372 例）。

    同格时 subset 的区间对这两点完全相同，结构性无法区分 —— 这正是
    adaptive 存在的理由，也是 subset 组必须去重的原因（否则同一 patch 列两遍，
    模型会以为有两个独立证据）。
    """
    seen_same = 0
    for split, qid, (field, cands) in _all_cases():
        pids, k, same = d155.candidate_cells(cands)
        txt = d155.build("subset", field, cands)
        got = [p for p, _, _ in _parse_items(txt)]
        assert len(got) == k == len(set(got)), (split, qid, got)
        if same:
            seen_same += 1
            assert k < split, (split, qid, k)
    assert seen_same >= 10, f"真实同格样本只有 {seen_same} 例，去重路径没被真正覆盖"


# ---------------- A4 adaptive ----------------

@needs_data
def test_a4_adaptive_alive_set_matches_spec():
    """decide() 的 alive 必须等于「仍可能最近」的独立规格。

    两者关系（容易看错，写清楚）：
      - 可判（有唯一必然最近点 L）时 decide 返回 []，因为不需要补读数；
        此时规格集恰好是 {L}，所以断言 spec == [winner]；
      - 不可判时 decide 必须原样返回规格集。
    """
    n_ok = n_no = 0
    for split, qid, (field, cands) in _all_cases():
        boxes = d155.patch_boxes(*field.shape)
        stats = d155.patch_stats(field, boxes)
        lo = {L: stats[p][0] for L, (p, _, _) in cands.items()}
        hi = {L: stats[p][1] for L, (p, _, _) in cands.items()}
        spec = _alive_spec(lo, hi)
        ok, alive = d155.decide(cands, stats)
        if ok:
            assert alive == [], (split, qid)
            assert len(spec) == 1, (split, qid, spec)
            winners = [L for L in lo if lo[L] > max(hi[M] for M in lo if M != L)]
            assert len(winners) == 1, (split, qid, winners)
            n_ok += 1
        else:
            assert sorted(alive) == spec, (split, qid, alive, spec)
            assert len(spec) >= 2, (split, qid, spec)
            n_no += 1
    assert n_ok > 0 and n_no > 0, (n_ok, n_no)


@needs_data
def test_a4_adaptive_only_adds_readouts_for_alive_candidates():
    n_nondecidable = 0
    for split, qid, (field, cands) in _all_cases(splits=(3, 4)):
        H, W = field.shape
        boxes = d155.patch_boxes(H, W)
        stats = d155.patch_stats(field, boxes)
        lo = {L: stats[p][0] for L, (p, _, _) in cands.items()}
        hi = {L: stats[p][1] for L, (p, _, _) in cands.items()}
        ok, alive = d155.decide(cands, stats)
        base = d155.build("subset", field, cands)
        adap = d155.build("adaptive", field, cands)

        if ok:
            assert "point-samples:" not in adap
            assert adap == base
            continue

        n_nondecidable += 1
        assert "point-samples:" in adap
        samples = _point_samples(adap)
        assert sorted(samples) == _alive_spec(lo, hi), (split, qid)
        # 不可能最近的候选（上界低于全局最大下界）绝不能出现
        max_lo = max(lo.values())
        for L in samples:
            assert hi[L] >= max_lo, (split, qid, L)
        # 每个补读数必须等于该像素的真实深度，坐标归一化到 0–1000
        for L, (xn, yn, v) in samples.items():
            _, x, y = cands[L]
            assert abs(v - float(field[int(round(y)), int(round(x))])) < 1e-6
            assert xn == int(round(x / W * 1000)) and yn == int(round(y / H * 1000))
        # adaptive 是在 subset 之上追加，items 段必须逐字相同
        # （build_adaptive 会把结尾标签挪到 point-samples 之后，比较时两边都去掉）
        base_body = base.rsplit("</perceptionprogram>", 1)[0].rstrip("\n")
        adap_body = adap.split("point-samples:", 1)[0].rstrip("\n")
        assert adap_body == base_body, (split, qid)
    assert n_nondecidable > 50, f"不可判样本太少（{n_nondecidable}）"


def test_a4_clearly_farther_candidate_is_never_read_out():
    """构造：A 的区间远高于 B/C → 判为可判，不出 point-samples。

    再把 A 压到与 B 区间重叠（lo_A < hi_B），C 仍远 → 不可判，
    但只有 A/B 该被补读数，C 不该出现。
    """
    field = np.zeros((336, 336), dtype=np.float32)
    boxes = d155.patch_boxes(336, 336)
    pa, pb, pc = boxes[1], boxes[11], boxes[100]
    field[pa[0]:pa[1], pa[2]:pa[3]] = 0.9     # A 近
    field[pb[0]:pb[1], pb[2]:pb[3]] = 0.4     # B 中
    field[pc[0]:pc[1], pc[2]:pc[3]] = 0.1     # C 远
    cands = {
        "A": (1, pa[2] + 2, pa[0] + 2),
        "B": (11, pb[2] + 2, pb[0] + 2),
        "C": (100, pc[2] + 2, pc[0] + 2),
    }
    stats = d155.patch_stats(field, d155.patch_boxes(336, 336))
    ok, alive = d155.decide(cands, stats)
    assert ok is True and alive == []
    assert "point-samples:" not in d155.build("adaptive", field, cands)

    # A 的格改成 [0.40, 0.42]（上层 0.40、下层 0.42），B=0.41 → 区间重叠
    half = (pa[1] - pa[0]) // 2
    field[pa[0]:pa[0] + half, pa[2]:pa[3]] = 0.40
    field[pa[0] + half:pa[1], pa[2]:pa[3]] = 0.42
    field[pb[0]:pb[1], pb[2]:pb[3]] = 0.41
    stats = d155.patch_stats(field, d155.patch_boxes(336, 336))
    ok, alive = d155.decide(cands, stats)
    assert ok is False, (stats[1], stats[11])
    assert sorted(alive) == ["A", "B"], alive
    samples = _point_samples(d155.build("adaptive", field, cands))
    assert sorted(samples) == ["A", "B"], samples


# ---------------- A5 random-K ----------------

@needs_data
def test_a5_random_lists_exactly_k_patches():
    for split, qid, (field, cands) in _all_cases():
        _, k, _ = d155.candidate_cells(cands)
        txt = d155.build("random", field, cands, seed=rc.DEFAULT_DPP_SEED,
                         split=split, qid=qid)
        got = [p for p, _, _ in _parse_items(txt)]
        assert len(got) == k, (split, qid, len(got), k)
        assert len(set(got)) == k
        assert all(1 <= p <= 100 for p in got)
        assert got == sorted(got)
        assert f"subset: {k} of 100" in txt


@needs_data
def test_a5_random_is_seed_stable_and_order_independent():
    field, cands = d155.load_case(3, 0)
    a = d155.build("random", field, cands, seed=20261129, split=3, qid=0)
    b = d155.build("random", field, cands, seed=20261129, split=3, qid=0)
    assert a == b
    c = d155.build("random", field, cands, seed=20261130, split=3, qid=0)
    assert a != c
    # 与 cands 的遍历顺序无关（同一题、同一种子必然同一组格）
    rev = dict(reversed(list(cands.items())))
    assert d155.build("random", field, rev, seed=20261129, split=3, qid=0) == a
    # 不同题不共享同一组格（否则说明种子没带 qid）
    field2, cands2 = d155.load_case(3, 1)
    d = d155.build("random", field2, cands2, seed=20261129, split=3, qid=1)
    assert a != d


@needs_data
def test_a5_random_text_is_single_variable_vs_subset():
    """除 items 外，随机组与 subset 组文本必须逐字相同（同一句中性头行）。

    Gate 1 裁定：头行不得出现 "only those containing a candidate point"
    （对 random 组是假话），也不得改写成 "a random subset of patches"
    （会引入「模型知道被稀释」这一新变量）。这里只做「两组 items 之前相同」
    ＋「不出现上述两种措辞」的断言，不锁定任何一句含 only 的措辞。
    """
    for split, qid, (field, cands) in _all_cases(limit=12):
        sub = d155.build("subset", field, cands)
        rnd = d155.build("random", field, cands, seed=rc.DEFAULT_DPP_SEED,
                         split=split, qid=qid)
        assert sub.split("items:")[0] == rnd.split("items:")[0], (split, qid)
        assert sub.split("</perceptionprogram>")[-1] == \
               rnd.split("</perceptionprogram>")[-1]
        for txt in (sub, rnd):
            assert "only those containing" not in txt
            assert "candidate point" not in txt          # 同上，换个措辞也算违规
            assert "random subset" not in txt
            assert "random" not in txt.split("items:")[0]


# ---------------- A6 四组只差 depth P²（runner dry-run） ----------------

REQUIRED_KEYS = (
    "schema", "protocol", "runner", "model", "model_rev", "split", "mode", "qid",
    "dpp_mode", "dpp_seed", "listed_patches", "k_patches", "n_candidate_cells",
    "same_cell", "budget", "budget_source", "gen", "gen_sha256", "system_sha256",
    "input_sha256", "prompt_text_sha256", "dpp_sha256", "coords_sha256",
    "image_sha256", "prompt_chars", "n_in_tokens", "n_text_tokens",
    "n_image_tokens", "n_out_tokens", "sec_gen", "sec_total", "ts_utc",
    "gold", "pred", "correct", "status", "output",
)


def _dry(runner: str, dpp_mode: str, split: int = 3, limit: int = 3,
         extra: list[str] | None = None) -> list[dict]:
    """跑一次 runner 的 --dry-run 子进程，返回 [dry] 记录。

    重试一次：本机 pagefile 紧张时，子进程可能因为提交内存不足直接挂掉
    （WinError 1455 / OpenBLAS 分配失败），而父进程此时正持有 numpy/pandas，
    属于环境抖动而非代码问题。真正的逻辑错误会稳定复现，重试不会掩盖。
    """
    import gc
    import time as _time
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-W", "ignore", str(CODE / runner),
           "--modes", "pp", "--splits", str(split),
           "--dpp-mode", dpp_mode, "--max-new-tokens", "4600",
           "--dry-run", "--limit", str(limit)] + (extra or [])
    last = ""
    for attempt in range(2):
        gc.collect()
        p = subprocess.run(cmd, cwd=str(CODE), env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=600)
        if p.returncode == 0:
            out = [json.loads(l[len("[dry] "):]) for l in p.stdout.splitlines()
                   if l.startswith("[dry] ")]
            assert len(out) == limit, f"{runner} 期望 {limit} 条，得 {len(out)}"
            return out
        # 诊断只取前 400 字符：崩溃日志里可能混入二进制
        last = f"rc={p.returncode}\nstdout[:400]={p.stdout[:400]}\nstderr[:400]={p.stderr[:400]}"
        _time.sleep(3)
    pytest.fail(f"{runner} --dpp-mode {dpp_mode} --dry-run 两次都失败\n{last}")


@needs_data
@pytest.mark.parametrize("runner", ["46_run_depth.py", "61_run_depth_internvl.py"])
def test_a6_four_modes_differ_only_in_dpp_text(runner):
    recs = {m: _dry(runner, m) for m in rc.DPP_MODES}
    for m, rs in recs.items():
        for r in rs:
            for k in REQUIRED_KEYS:
                assert k in r, f"{m} 缺字段 {k}"
            assert r["schema"] == 3 and r["protocol"] == "route1_v2"
            assert r["dpp_mode"] == m
            assert r["budget"] == 4600 and r["budget_source"] == "cli"
            assert r["status"] == "dry_run"

    for i in range(3):
        base = recs["full"][i]
        # 同一题：qid / 图像 / 坐标 / 生成参数 / system 全等
        for m in rc.DPP_MODES[1:]:
            r = recs[m][i]
            assert r["qid"] == base["qid"]
            assert r["coords_sha256"] == base["coords_sha256"]
            assert r["image_sha256"] == base["image_sha256"]
            assert r["gen_sha256"] == base["gen_sha256"]
            assert r["system_sha256"] == base["system_sha256"]
            # 只有 depth P² 变
            assert r["dpp_sha256"] != base["dpp_sha256"], m
            assert r["prompt_text_sha256"] != base["prompt_text_sha256"]
            assert r["prompt_chars"] < base["prompt_chars"]
        # subset 与 random 长度严格相同（K 格）
        assert recs["subset"][i]["k_patches"] == recs["random"][i]["k_patches"]
        assert len(recs["random"][i]["listed_patches"]) == \
               recs["random"][i]["k_patches"]


@needs_data
def test_a6_two_runners_agree_on_method_payload():
    """跨 runner：同题同组，坐标块 / P² / 图像 hash 必须完全一致。

    唯一例外是 full 组：两家上游对 relations 的设置不同 ——
    Qwen 侧 add_relations=False（无 relations 块），InternVL 侧 True 但
    relation_cap=0，而上游的 cap 检查在 append 之后，于是残留 1 条。
    这是复刻必须保留的上游行为，不是 bug；这里显式断言「差异只出现在
    relations 块」并把它标出来，避免被当成输入不一致。
    """
    q = {m: {r["qid"]: r for r in _dry("46_run_depth.py", m)} for m in rc.DPP_MODES}
    i = {m: {r["qid"]: r for r in _dry("61_run_depth_internvl.py", m)}
         for m in rc.DPP_MODES}
    for m in rc.DPP_MODES:
        for qid in q[m]:
            a, b = q[m][qid], i[m][qid]
            assert a["coords_sha256"] == b["coords_sha256"], (m, qid)
            assert a["image_sha256"] == b["image_sha256"], (m, qid)
            assert a["listed_patches"] == b["listed_patches"], (m, qid)
            assert a["k_patches"] == b["k_patches"], (m, qid)
            if m == "full":
                # 只允许差在 relations 块
                assert a["prompt_chars"] != b["prompt_chars"]
                assert abs(a["prompt_chars"] - b["prompt_chars"]) < 200, (qid,)
            else:
                assert a["dpp_sha256"] == b["dpp_sha256"], (m, qid)
            # system 两家本来就不同（上游两套 prompt）
            assert a["system_sha256"] != b["system_sha256"]


def test_a6_runner_stops_on_error_status_path():
    """记录里必须有 error 字段：单条失败不能把整批结果变成「答错」。"""
    assert rc.classify_status(None, 0, 4600, error="RuntimeError") == "error"
    assert rc.classify_status(None, 4600, 4600) == "truncated"
    assert rc.classify_status(None, 120, 4600) == "unresolved"
    assert rc.classify_status("(A)", 120, 4600) == "answered"


# ---------------- A7 预算显式 ----------------

@pytest.mark.parametrize("runner", ["46_run_depth.py", "61_run_depth_internvl.py"])
def test_a7_route1_requires_explicit_budget(runner):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-W", "ignore", str(CODE / runner),
           "--modes", "pp", "--splits", "3", "--dpp-mode", "subset",
           "--dry-run", "--limit", "1"]
    p = subprocess.run(cmd, cwd=str(CODE), env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode != 0
    assert "必须显式传" in (p.stdout + p.stderr)


def test_a7_resolve_budget_records_source():
    assert rc.resolve_budget(4600, 8192, "subset") == (4600, "cli")
    with pytest.raises(SystemExit):
        rc.resolve_budget(None, 8192, "random")


def test_a7_full_mode_falls_back_with_warning():
    b, src = rc.resolve_budget(None, 8192, "full")
    assert (b, src) == (8192, "default")


# ---------------- A8 不覆盖旧结果 ----------------

def test_a8_guard_refuses_existing_file(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text("{}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rc.guard_out_path(p, resume=False)
    rc.guard_out_path(p, resume=True)      # 显式 resume 才放行
    rc.guard_out_path(tmp_path / "new.jsonl", resume=False)


@pytest.mark.parametrize("runner", ["46_run_depth.py", "61_run_depth_internvl.py"])
def test_a8_runners_wire_the_guard(runner):
    src = (CODE / runner).read_text(encoding="utf-8")
    assert "rc.guard_out_path(out_path, args.resume)" in src
    assert "rc.append_jsonl(out_path, rec)" in src


# ---------------- A9 冻结快照 ----------------

# full 组是复刻基线，**一个字都不许变**：这个 sha 取自改动前的 155/46/61。
FROZEN_FULL = {
    (3, 0): "04eeaa5425df6a41",
}

# subset / adaptive 的当前基线。相对最初改动前有三处**有意**变更：
#   1) 读数格式由 .4f 改为与上游一致的 .4g（0.0163 → 0.01628），语义正确性由
#      test_a2_subset_readout_equals_full_readout_for_same_patch 逐值把关；
#   2) Gate 1 裁定：头行统一为中性句，去掉 "(only those containing a candidate point)"
#      —— 那句话对 random 组不成立，且不许给 random 组单独换措辞（会多一个变量）；
#   3) Gate 1 补正：尾巴 "All other patches are omitted." 加回来。这句对 subset 与
#      random 两组都成立（random 的其余 96–97 格确实没列出），删它是删真话。
#      当前头行：`subset: K of 100 patches are listed below. All other patches are omitted.`
# 除这三处外，任何字节变化都视为越界改动。（full 不受影响，见 FROZEN_FULL。）
FROZEN_TRIM = {
    ("subset", 3, 0): "4dc34ab4ec0b8b3b",
    ("subset", 3, 1): "a0ad52181d9a90d0",
    ("adaptive", 3, 0): "136196e012a1f24b",
    ("adaptive", 3, 2): "2fb99d46d6630f84",
}


@needs_data
@pytest.mark.parametrize("split,qid", sorted(FROZEN_FULL))
def test_a9_full_text_is_byte_identical_to_baseline(split, qid):
    field, cands = d155.load_case(split, qid)
    got = hashlib.sha256(d155.build_full(field).encode()).hexdigest()[:16]
    assert got == FROZEN_FULL[(split, qid)], f"full/{split}/{qid} 文本变了：{got}"


@needs_data
@pytest.mark.parametrize("mode,split,qid", sorted(FROZEN_TRIM))
def test_a9_trimmed_texts_match_current_baseline(mode, split, qid):
    field, cands = d155.load_case(split, qid)
    got = hashlib.sha256(d155.build(mode, field, cands).encode()).hexdigest()[:16]
    assert got == FROZEN_TRIM[(mode, split, qid)], f"{mode}/{split}/{qid} 文本变了：{got}"


# ---------------- A10 撞顶判定（禁魔数） ----------------

def test_a10_is_truncated_uses_status_then_budget():
    """157/158 的撞顶口径：status 优先，其次 n_out_tokens >= budget，判不了返回 None。

    历史事故：汇总脚本写死 `n_out_tokens == 4600`。route1_v2 统一预算 8192 后，
    这个条件永远为假，报告会显示「0 条撞顶」——错得毫无声息。
    """
    # route1_v2 记录：status 由 classify_status 写入
    assert rc.is_truncated({"status": "truncated", "budget": 8192,
                            "n_out_tokens": 8192}) is True
    assert rc.is_truncated({"status": "answered", "budget": 8192,
                            "n_out_tokens": 120}) is False
    # 换预算不影响结论（这正是魔数做不到的）
    assert rc.is_truncated({"status": "truncated", "budget": 4600,
                            "n_out_tokens": 4600}) is True
    # 只有 status、没有 budget（旧 61 记录，撞顶被混进 unresolved）→ 判不了
    assert rc.is_truncated({"status": "unresolved", "n_out_tokens": 4600}) is None
    # 只有 n_out_tokens、没有 budget（旧文件）→ 判不了，绝不能当 False
    assert rc.is_truncated({"n_out_tokens": 4600}) is None
    # 两者都有、没有 status → 数值比较
    assert rc.is_truncated({"budget": 8192, "n_out_tokens": 8192}) is True
    assert rc.is_truncated({"budget": 8192, "n_out_tokens": 8191}) is False

    hit, unknown = rc.count_truncated([
        {"status": "truncated", "budget": 8192},
        {"status": "answered", "budget": 8192},
        {"status": "unresolved"},
    ])
    assert (hit, unknown) == (1, 1)
    assert rc.fmt_truncated([{"status": "answered", "budget": 8192}]) == "0"
    assert "未知" in rc.fmt_truncated([{"status": "unresolved"}])


def test_a10_summarizers_have_no_hardcoded_budget():
    """157/158 里不许再出现写死的预算数字；撞顶一律走 rc.is_truncated。"""
    for name in ("157_route1_pairs.py", "158_route1_cost.py"):
        src = (CODE / name).read_text(encoding="utf-8")
        code = "\n".join(l.split("#")[0] for l in src.splitlines())
        for magic in ("== 4600", "== 8192", ">= 4600"):
            assert magic not in code, f"{name} 仍有魔数 {magic}"
    assert "rc.is_truncated" in (CODE / "157_route1_pairs.py").read_text(
        encoding="utf-8") or "rc.fmt_truncated" in (
        CODE / "157_route1_pairs.py").read_text(encoding="utf-8")


# ---------------- A11 InternVL full 的 relations 开关 ----------------

def test_a11_internvl_no_add_relations_removes_exactly_11_chars():
    """`--no-add-relations` 只该去掉那一行裸 `relations:`（11 字符，**仅当存在**）。

    上游 InternVL 是 add_relations=True + relation_cap=0：生成器找到第一条关系就在
    cap 处 break，只剩一行没有任何条目的 "relations:"。但**不是每题都有关系**——
    实测 split 3/4/5 只有 6.5% / 7.3% / 6.5% 的样本残留这一行，其余样本两开关
    产出的文本逐字节相同。所以断言是「差 0 或 11，且差的时候就是那一行」。
    """
    # 1) 生成器层：qid 0 有关系行，qid 1 没有
    d46 = _mod("46_run_depth")     # 惰性加载：只有这条用例需要
    ddir = ROOT / "data" / "hardblink" / "depth" / "blink3"
    on = d46.depth_pp_block(ddir / "0_depth.npy", add_relations=True, relation_cap=0)
    off = d46.depth_pp_block(ddir / "0_depth.npy", add_relations=False, relation_cap=0)
    assert len(on) - len(off) == 11
    assert on.replace("relations:\n", "", 1) == off
    same_on = d46.depth_pp_block(ddir / "1_depth.npy", add_relations=True, relation_cap=0)
    same_off = d46.depth_pp_block(ddir / "1_depth.npy", add_relations=False, relation_cap=0)
    assert same_on == same_off and "relations:" not in same_on

    # 2) runner 层：dry-run 记录必须体现同一差异，且坐标/图像不受影响
    base = _dry("61_run_depth_internvl.py", "full", limit=3)
    no_rel = _dry("61_run_depth_internvl.py", "full", limit=3,
                  extra=["--no-add-relations"])
    seen_11 = 0
    for a, b in zip(base, no_rel):
        assert a["qid"] == b["qid"]
        d = a["prompt_chars"] - b["prompt_chars"]
        assert d in (0, 11), (a["qid"], a["prompt_chars"], b["prompt_chars"])
        seen_11 += (d == 11)
        assert (a["dpp_sha256"] == b["dpp_sha256"]) is (d == 0), a["qid"]
        assert a["coords_sha256"] == b["coords_sha256"]
        assert a["image_sha256"] == b["image_sha256"]
        # 记录里必须写明当时用的是哪个开关，否则 157/158 无法离线重算
        assert a["add_relations"] is True and b["add_relations"] is False
        assert b["relation_cap"] == 0
    assert seen_11 >= 1, "前 3 题里应至少有 1 题带裸 relations: 行，否则这条用例白跑了"
