"""路线一（route1_v2）runner 共用件：预算解析、随机格抽样、输入指纹与记录 schema。

存在的理由只有一个：**两个 runner（46 Qwen / 61 InternVL）必须产出逐字段相同的
记录结构**，否则 Gate 2 又要靠人眼比对两份 jsonl。所有 hash / schema 逻辑集中在
这里，runner 只负责「怎么喂给模型」。

关键约定（Muse 会逐条核对）：

1. `input_sha256` 是**完整输入指纹**，覆盖 system、完整 prompt 文本、每张图像的
   字节 hash（不含模型侧的图像瓦片数，见 input_fingerprint 的说明）。
   为什么不去 hash 「渲染后的 chat template」：
   InternVL 的图像 token 是在 `batch_chat_multi_image` 内部展开的，Qwen 的
   `<|image_pad|>` 由 processor 展开，两边渲染结果不可比，而且渲染需要加载
   processor / conv template —— 那就做不到「无 GPU 无模型也能算 hash」。
   本指纹是模型无关的，两种模型对同一份输入得到同一个值，正好用来证明
   「四组只差 depth P² 文本」。
2. `system_sha256` 与 `input_sha256` 分开记。旧结果只记了 `prompt_sha`
   （其实是 system 的 sha1），无法证明问题/坐标/P² 一致 —— 这是审计里
   点名的缺陷。跨模型比「方法输入是否一致」请比对 `coords_sha256` /
   `dpp_sha256` / `image_sha256` 三项（input_sha256 含各家自己的
   图像占位/模板，模型之间本来就不同）。
3. 预算必须显式传入。dpp_mode != full 时若没显式给 `--max-new-tokens`，
   直接退出：匹配实验的预算不能靠默认值兜底。
4. 旧结果不得覆盖：目标 jsonl 已存在且没加 --resume 时直接退出。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import sys
import time
from typing import Any, Iterable, Sequence

PROTOCOL = "route1_v2"
SCHEMA = 3
DPP_MODES = ("full", "subset", "adaptive", "random")
DEFAULT_DPP_SEED = 20261129


# ---------------- hash ----------------

def sha256_hex(data: str | bytes) -> str:
    b = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj: Any) -> str:
    """稳定序列化：key 排序、无多余空白、不转义中文。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def image_sha256(cell) -> str:
    """parquet 图像单元格 → sha256。

    hardblink parquet 里 image 是 {'bytes': ...} / {'path': ...} 字典；两种 runner
    读的是同一份 parquet，所以同一张图必然得到同一个 hash，可跨模型对齐。
    """
    if isinstance(cell, dict):
        if "bytes" in cell and cell["bytes"] is not None:
            return sha256_hex(cell["bytes"])
        if "path" in cell and cell["path"]:
            return sha256_hex(pathlib.Path(cell["path"]).read_bytes())
    if isinstance(cell, (bytes, bytearray)):
        return sha256_hex(bytes(cell))
    # PIL.Image：用 mode+size+像素字节（跨进程稳定，不依赖编码器版本）
    return sha256_hex(f"{cell.mode}:{cell.size[0]}x{cell.size[1]}:".encode() + cell.tobytes())


def input_fingerprint(system: str, prompt_text: str,
                      image_shas: Sequence[str] = ()) -> str:
    """完整输入指纹 = system + 完整 prompt 文本 + 每张图像字节。

    刻意**不含**模型侧的图像瓦片数：那由各家的预处理决定，含进去会让
    同一份方法输入在不同预处理下算出不同 hash，失去可比性。反过来也要
    注意：prompt_text 本身含各家模板（如 InternVL 末尾的 `<image>`），
    所以 input_sha256 **不保证跨模型相同**；跨模型对齐用 coords/dpp/image 三个 hash。
    """
    return sha256_hex(canonical_json({
        "system": sha256_hex(system),
        "prompt_text": sha256_hex(prompt_text),
        "images": list(image_shas),
    }))


def model_fingerprint(model_dir: pathlib.Path,
                      hf_rev: str = "") -> str:
    """本地权重的可复现标识：config.json 内容 + 权重总字节数。

    不去 hash 整个 safetensors（4.4 GB，跑一次几分钟且没有额外信息量）：
    config+字节数足以发现「换了权重/改了结构」，这正是 model_rev 要防的事。
    """
    d = pathlib.Path(model_dir)
    cfg = d / "config.json"
    cfg_h = sha256_hex(cfg.read_bytes())[:16] if cfg.exists() else "nocfg"
    wbytes = 0
    for p in sorted(d.glob("*.safetensors")):
        wbytes += p.stat().st_size
    for p in sorted(d.glob("*.bin")):
        wbytes += p.stat().st_size
    return f"hf:{hf_rev or 'local'}|cfg:{cfg_h}|w:{wbytes}"


# ---------------- 预算 ----------------

def resolve_budget(explicit: int | None, default: int, dpp_mode: str,
                   flag: str = "--max-new-tokens") -> tuple[int, str]:
    """返回 (budget, source)。source ∈ {"cli", "default"}。

    dpp_mode != full 属于路线一匹配实验，必须显式给预算 —— 审计已证明历史的
    8192 / 4600 是「脚本默认值」而非实验设定，不能再让默认值混进新结果。
    """
    if explicit is not None and explicit > 0:
        return int(explicit), "cli"
    if dpp_mode != "full":
        sys.exit(f"[拒绝] dpp_mode={dpp_mode} 是路线一匹配实验，必须显式传 {flag} "
                 f"（不允许用脚本默认 {default} 兜底）。")
    print(f"[warn] 未显式传 {flag}，使用脚本默认 budget={default} "
          f"（记录里 budget_source=default，Gate 检查会被标出）", flush=True)
    return int(default), "default"


def gen_config(**kw) -> dict:
    """生成参数：只放真正传给 model.generate 的键，顺序固定便于 diff。"""
    base = {"do_sample": False, "num_beams": 1}
    base.update({k: v for k, v in kw.items() if v is not None})
    return base


# ---------------- 输出保护 ----------------

def guard_out_path(path: pathlib.Path, resume: bool, what: str = "结果文件") -> None:
    if path.exists() and not resume:
        sys.exit(f"[拒绝] {what} 已存在：{path}\n"
                 f"  旧结果不得覆盖。换 --out-suffix / --outdir，或加 --resume 续跑。")


# ---------------- random-k ----------------

def rng_for(seed: int, split: int, qid: int) -> random.Random:
    """每题独立的确定性 RNG：与跑批顺序/批大小无关，重跑必得同一组格。"""
    h = hashlib.sha256(f"{seed}:{split}:{qid}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def pick_random_patches(k: int, seed: int, split: int, qid: int,
                        total: int = 100) -> list[int]:
    """从 1..total 里无放回抽 k 个 patch id，升序返回。

    不带任何「问题相关」先验 —— 这是 Random-K 对照的全部意义。k 由调用方
    按「相关网格组的格数」传入，保证两组长度严格相同。
    """
    if k <= 0:
        raise ValueError(f"k 必须为正，得到 {k}")
    if k > total:
        raise ValueError(f"k={k} 超过总格数 {total}")
    return sorted(rng_for(seed, split, qid).sample(range(1, total + 1), k))


# ---------------- 记录 ----------------

def build_record(*, runner: str, model: str, model_rev: str,
                 split: int, mode: str, qid: int,
                 dpp_mode: str, dpp_seed: int | None,
                 listed_patches: Iterable[int] | None,
                 k_patches: int | None, n_candidate_cells: int | None,
                 same_cell: bool | None,
                 budget: int, budget_source: str, gen: dict,
                 system: str, prompt_text: str,
                 dpp_text: str | None = None, coords_text: str | None = None,
                 image_shas: Sequence[str] = (),
                 n_image_tiles: int | None = None,
                 gold: str = "", pred: str | None = None,
                 status: str = "unresolved", output: str = "",
                 n_in_tokens: int | None = None,
                 n_text_tokens: int | None = None,
                 n_image_tokens: int | None = None,
                 n_out_tokens: int | None = None,
                 sec_gen: float | None = None,
                 sec_total: float | None = None,
                 extra: dict | None = None) -> dict:
    """统一记录。字段名一旦定下就不要改 —— 汇总脚本按名字取值。"""
    rec: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol": PROTOCOL,
        "runner": runner,
        "task": "depth",
        "model": model,
        "model_rev": model_rev,

        "split": int(split),
        "mode": mode,
        "qid": int(qid),

        # —— 方法变量：只有 dpp 这一块允许随组变化 ——
        "dpp_mode": dpp_mode,
        "dpp_seed": dpp_seed if dpp_mode == "random" else None,
        "listed_patches": (sorted(int(p) for p in listed_patches)
                           if listed_patches is not None else None),
        "k_patches": k_patches,
        "n_candidate_cells": n_candidate_cells,
        "same_cell": same_cell,

        # —— 预算与生成参数 ——
        "budget": int(budget),
        "budget_source": budget_source,
        "gen": dict(gen),
        "gen_sha256": sha256_hex(canonical_json(gen)),

        # —— 输入指纹（system 与完整输入分开）——
        "system_sha256": sha256_hex(system),
        "input_sha256": input_fingerprint(system, prompt_text, image_shas),
        "prompt_text_sha256": sha256_hex(prompt_text),
        "dpp_sha256": sha256_hex(dpp_text) if dpp_text is not None else None,
        "coords_sha256": sha256_hex(coords_text) if coords_text is not None else None,
        "image_sha256": list(image_shas),
        "n_image_tiles": n_image_tiles,
        "prompt_chars": len(prompt_text),

        # —— token 账本：文本 / 图像 / 输出分开 ——
        "n_in_tokens": n_in_tokens,
        "n_text_tokens": n_text_tokens,
        "n_image_tokens": n_image_tokens,
        "n_out_tokens": n_out_tokens,

        # —— 时间 ——
        "sec_gen": None if sec_gen is None else round(float(sec_gen), 3),
        "sec_total": None if sec_total is None else round(float(sec_total), 3),
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),

        # —— 结果 ——
        "gold": gold,
        "pred": pred,
        "correct": (pred == gold) if pred else None,
        "status": status,
        "output": output,
    }
    if extra:
        for k, v in extra.items():
            if k in rec:
                raise KeyError(f"extra 不能覆盖已有字段 {k}")
            rec[k] = v
    return rec


def append_jsonl(path: pathlib.Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def classify_status(pred: str | None, n_out_tokens: int | None,
                    budget: int, error: str | None = None) -> str:
    """answered / truncated / unresolved / error。撞顶 ≠ 答错，必须分列。"""
    if error:
        return "error"
    if pred:
        return "answered"
    if n_out_tokens is not None and budget and n_out_tokens >= budget:
        return "truncated"
    return "unresolved"


# ---------------- 撞顶判定（汇总脚本专用，禁止魔数） ----------------

def is_truncated(rec: dict) -> bool | None:
    """单条记录是否撞顶：True / False / None（判不了）。

    绝不再写 `n_out_tokens == 4600`：预算是实验参数，route1_v2 统一 8192，
    硬编码的魔数在换预算后会**静默变成 0**，看上去「没有任何一条撞顶」。

    判定顺序：
      1. status == "truncated" → True（直接证据，不看 budget 在不在）
      2. 同时有 status 与 budget → 该 status 由 classify_status 写入，可信，
         非 truncated 即 False
      3. 有 n_out_tokens 与 budget → n >= budget
      4. 其余 → None

    第 4 档必须返回 None 而不是 False：老 InternVL 结果只有 status
    （answered/unresolved，把撞顶混进了 unresolved）且没有 budget / n_out_tokens，
    「不知道」和「没撞顶」在报告里必须分开列。
    """
    st = rec.get("status")
    budget = rec.get("budget")
    n = rec.get("n_out_tokens")
    if st == "truncated":
        return True
    if st and budget:
        return False
    if n is not None and budget:
        return int(n) >= int(budget)
    return None


def count_truncated(recs) -> tuple[int, int]:
    """返回 (确定撞顶条数, 判不了的条数)。"""
    hit = unknown = 0
    for r in recs:
        t = is_truncated(r)
        if t is None:
            unknown += 1
        elif t:
            hit += 1
    return hit, unknown


def fmt_truncated(recs) -> str:
    """表格单元格用：`3` / `0` / `0（+115 未知）`。"""
    hit, unknown = count_truncated(recs)
    return f"{hit}（+{unknown} 未知）" if unknown else str(hit)


def add_relations_of(rec: dict) -> bool:
    """该记录跑 full 时有没有开 relations 块（老记录无此字段 → 上游默认 True）。

    157/158 要离线重算 full 的字符/token 数，必须用**跑批时真正用的**那个开关；
    route1_v2 的 InternVL full 用 --no-add-relations，差 11 字符。
    """
    return bool(rec.get("add_relations", True))


def print_dry(rec: dict) -> None:
    """--dry-run 输出：机器可读，烟测直接解析。"""
    print("[dry] " + json.dumps(rec, ensure_ascii=False, sort_keys=True), flush=True)
