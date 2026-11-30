"""95_run_frontier.py — 闭源模型（OpenAI / Gemini）的 Standard 与 P² 评测 runner。

用途与定位（重要，写进报告时必须照抄这段口径）：
  论文正文的两个闭源行是 **GPT-5 Mini（gpt-5-mini-2025-08-07）** 与
  **Gemini 2.5 Pro（gemini-2.5-pro）**。这两个快照在我们开工时已不可用
  （Gemini 2.5 Pro 官方公告 2026-12-01 起全部路由到 gemini-3.8-flash），
  因此这里跑的是 **替代模型（substitute）**：
    - 原论文行   = 论文数字，我们不重跑
    - 替代模型行 = 同一闭源家族的最新可用快照，跑 Standard 与 P²
  替代结果**不是**原论文闭源行的复现，报告里必须单独成表、单独标题，
  不得与 GPT-5 Mini / Gemini 2.5 Pro 的数字并列成"复现 vs 论文"。

版本冻结：`--model` 必须显式给出完整快照 id（能带日期后缀就带），
结果文件里逐条记录 model / 调用时间 / SDK 版本。一旦开跑不得改。

prompt 来源（逐字复用上游，不做改写）：
  mvr      : upstream/run_gpt.py:call_gpt_vanilla / call_gpt_with_pp / call_gpt_with_raft
             upstream/run_gemini.py:call_gemini / call_gemini_with_pp / call_gemini_with_tool
  semantic : 同上（run_gemini.py 里有完整的 semantic correspondence 三模式）
  其余任务 : 上游未提供闭源脚本，用 MVR 的 vanilla / pp 两句 system 组装，
             P² 文本用根目录 generate_perception_program.py 的产物
             （data/derived/tasks/*_inputs.jsonl / jigsaw_pp.jsonl），
             这类条目在报告里标注 "prompt assembled by us"。
图像预处理与上游一致：最长边 resize 到 336（run_gpt.py / run_gemini.py 都是这么做的）。

用法：
  # 先干跑，只打印消息骨架，不发请求
  python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
      --tasks mvr --modes standard,pp --dry-run --limit 3

  # 正式跑（key 从 .frontier_env 读，或走环境变量）
  python code/95_run_frontier.py --backend openai --model gpt-6.2-sol \
      --tasks mvr,semantic,objloc,viscorr,jigsaw,depth \
      --modes standard,pp --resume
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import os
import pathlib
import re
import sys
import time
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent
UP = ROOT / "upstream"
PARQ = ROOT / "data" / "parquet"
TASKDIR = ROOT / "data" / "derived" / "tasks"
JIGDIR = ROOT / "data" / "derived" / "jigsaw"
OUTROOT = ROOT / "results" / "frontier"

# 与上游一致的图像预处理
MAX_DIM = 336
MAX_OUT = 8192          # GPT: max_completion_tokens=8192
MAX_OUT_GEMINI = 8000   # Gemini: max_output_tokens=8000

# 冻结的快照（用户确认后改这里，改完不要中途动）
DEFAULT_MODELS = {
    "openai": "gpt-6.2-sol",
    "gemini": "gemini-4-neon",
}


# ---------------------------------------------------------------- prompt 抽取
def _ast_strs(path: pathlib.Path, fn: str) -> dict[str, str]:
    """取某个函数体内的字符串常量赋值（system = \"\"\"...\"\"\" 之类）。"""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            out = {}
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)):
                    out[stmt.targets[0].id] = stmt.value.value
            if out:
                return out
    raise LookupError(f"{path.name} 的 {fn} 里没有字符串常量")


def load_systems(backend: str) -> dict[str, str]:
    """返回 {'std','pp','tool'} 三句 system。mvr 与 semantic 各取上游原文。"""
    if backend == "openai":
        base = _ast_strs(UP / "run_gpt.py", "call_gpt_vanilla")["system"]
        pp = _ast_strs(UP / "run_gpt.py", "call_gpt_with_pp")["system"]
        tool = _ast_strs(UP / "run_gpt.py", "call_gpt_with_raft")["system"]
    else:
        base = _ast_strs(UP / "run_gemini.py", "call_gemini")["system"]
        pp = _ast_strs(UP / "run_gemini.py", "call_gemini_with_pp")["system"]
        tool = _ast_strs(UP / "run_gemini.py", "call_gemini_with_tool")["system"]
    return {"std": base, "pp": pp, "tool": tool}


# ---------------------------------------------------------------- 图像与编码
def to_pil(cell):
    from PIL import Image
    if isinstance(cell, dict):
        return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    if isinstance(cell, (str, pathlib.Path)):
        return Image.open(cell).convert("RGB")
    return cell.convert("RGB")


def resize_max_dim(img, max_dim: int = MAX_DIM):
    from PIL import Image
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return img
    if w > h:
        return img.resize((max_dim, int(h * (max_dim / w))), Image.Resampling.LANCZOS)
    return img.resize((int(w * (max_dim / h)), max_dim), Image.Resampling.LANCZOS)


def img_to_data_uri(img) -> str:
    buf = io.BytesIO()
    resize_max_dim(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img_to_bytes(img) -> tuple[bytes, str]:
    buf = io.BytesIO()
    resize_max_dim(img).save(buf, format="PNG")
    return buf.getvalue(), "image/png"


# ---------------------------------------------------------------- 答案抽取
_CHOICE_PATTERNS = [
    re.compile(r"\\boxed\{\s*\(?([A-E])\)?\s*\}"),
    re.compile(r"\(\s*([A-E])\s*\)"),
    re.compile(r"\banswer\s*(?:is|:)\s*\(?([A-E])\)?\b", re.I),
    re.compile(r"^\s*([A-E])\s*$", re.M),
]


def extract_choice(text: str, valid: str = "ABCDE") -> str | None:
    """宽松抽字母：先看 boxed / 括号，再退到最后出现的独立大写字母。

    闭源模型不像本地模型那样被 prompt 掐死，但偶尔会输出解释，
    所以按"最后一次出现的强模式"取，并只接受 valid 里的字母。
    """
    if not text:
        return None
    for pat in _CHOICE_PATTERNS:
        ms = [m.group(1).upper() for m in pat.finditer(text) if m.group(1).upper() in valid]
        if ms:
            return ms[-1]
    return None


def norm_choice(x: str) -> str:
    """把 gold 归一化成裸字母：'(B)' / 'B.' / 'b' 都变 'B'。

    BLINK 的 answer 字段带括号（'(B)'），而模型输出按 prompt 要求也是 '(B)'，
    我们抽取时只留字母，所以两边都要归一化后再比。
    """
    s = (x or "").strip()
    m = re.search(r"[A-Ea-e]", s)
    return m.group(0).upper() if m else s.upper()


# ---------------------------------------------------------------- 数据装载
@dataclass
class Sample:
    idx: str
    images: list            # PIL
    question_text: str      # prompt + "\n" + question
    gold: str
    pp: str = ""
    tool_images: list = None


def load_parquet(name: str):
    import pandas as pd
    return pd.read_parquet(PARQ / f"{name}_val.parquet")


def load_mvr_pp_cache() -> dict[str, str]:
    """MVR 的 flow P² 文本缓存，避免每次重算 313MB 的 npy。"""
    p = ROOT / "data/derived/mvr_flow_pp.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["idx"]] = r["pp"]
    return out


def save_mvr_pp_cache(cache: dict[str, str]) -> None:
    p = ROOT / "data/derived/mvr_flow_pp.jsonl"
    p.write_text("\n".join(json.dumps({"idx": k, "pp": v}, ensure_ascii=False)
                           for k, v in cache.items()), encoding="utf-8")


def load_pp_map(task: str) -> dict[str, str]:
    p = JIGDIR / "jigsaw_pp.jsonl" if task == "Jigsaw" else TASKDIR / f"{task}_inputs.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["idx"]] = r.get("pp") or r.get("perception_program") or ""
    return out


TASK_PARQUET = {
    "viscorr": "Visual_Correspondence",
    "semantic": "Semantic_Correspondence",
    "objloc": "Object_Localization",
    "jigsaw": "Jigsaw",
}
NIMG = {"mvr": 2, "viscorr": 2, "semantic": 2, "objloc": 1, "jigsaw": 3}


def build_samples(task: str, limit: int = 0) -> list[Sample]:
    if task == "mvr":
        import numpy as np
        sys.path.insert(0, str(ROOT / "code"))
        import p2_generator as p2g
        df = load_parquet("Multi-view_Reasoning")
        flow_pp = load_mvr_pp_cache()
        rows = []
        for _, r in df.iterrows():
            idx = str(r["idx"])
            if idx not in flow_pp:
                flow = np.load(ROOT / "data/derived/flow" / f"{idx}.npy")
                # 与上游 run_gpt.py / run_gemini.py 的参数逐字一致
                flow_pp[idx], _ = p2g.emit_perception_program(
                    modality="flow", field=flow, seg=None, class_names=None,
                    grid=(10, 10), add_relations=False, tau=0.08, relation_cap=500)
            fi = ROOT / "data/derived/flow_img" / f"{idx}.png"
            rows.append(Sample(
                idx=idx,
                images=[to_pil(r["image_1"]), to_pil(r["image_2"])],
                question_text=(str(r["prompt"]) + "\n" + str(r["question"])).strip(),
                gold=str(r["answer"]).strip(),
                pp=flow_pp[idx],
                tool_images=[to_pil(fi)] if fi.exists() else None,
            ))
        save_mvr_pp_cache(flow_pp)
        return rows[:limit] if limit else rows

    if task == "depth":
        return load_depth(limit)

    name = TASK_PARQUET[task]
    df = load_parquet(name)
    pp_map = load_pp_map(name)
    rows = []
    for _, r in df.iterrows():
        idx = str(r["idx"])
        rows.append(Sample(
            idx=idx,
            images=[to_pil(r[f"image_{k}"]) for k in range(1, NIMG[task] + 1)],
            question_text=(str(r["prompt"]) + "\n" + str(r["question"])).strip(),
            gold=str(r["answer"]).strip(),
            pp=pp_map.get(idx, ""),
        ))
    return rows[:limit] if limit else rows


def load_depth(limit: int = 0) -> list[Sample]:
    """HardBLINK 深度：3/4/5 点各一份，P² 文本用 46_run_depth 的官方实现。

    数据只在云机上（data/hardblink）。本地缺数据时给出明确提示而不是空跑。
    """
    import pandas as pd
    hb = ROOT / "data" / "hardblink"
    if not hb.exists():
        raise SystemExit("本地缺 data/hardblink（HardBLINK 深度数据在云机）。"
                         "要么同步该目录，要么在云机上跑 depth 任务。")
    sys.path.insert(0, str(ROOT / "code"))
    import importlib
    m = importlib.import_module("46_run_depth")
    pts = ROOT / "data/derived/points"
    rows = []
    for split in (3, 4, 5):
        # 云机上标注是分 split 存的：annotations_hardblink3.json / 4 / 5
        ann = json.loads((pts / f"annotations_hardblink{split}.json").read_text())
        if isinstance(ann, dict) and "annotations" in ann:
            ann = ann["annotations"]
        df = pd.read_parquet(hb / "data" / f"blink{split}.parquet")
        for _, r in df.iterrows():
            qid = int(r["question_id"])
            key = f"val_hardblink{split}_{qid}"
            items = ann.get(key)
            if not items or len(items) != split:
                continue
            im = m.to_pil(r["image"])
            cpp = m.coords_pp_block(items, im.width, im.height)
            dpp = m.depth_pp_block(hb / "depth" / f"blink{split}" / f"{qid}_depth.npy",
                                   add_relations=False, relation_cap=0)
            rows.append(Sample(
                idx=key,
                images=[im],
                question_text=str(r["question"]).strip(),
                gold=str(r["answer"]).strip(),
                pp="\n".join([cpp, dpp]),
                tool_images=[to_pil({"bytes": (hb / "depth" / f"blink{split}" /
                                               f"{qid}_depth.png").read_bytes()})],
            ))
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------- 消息组装
def build_messages(backend: str, task: str, mode: str, s: Sample,
                   systems: dict[str, str]) -> tuple[str, list[dict]]:
    """返回 (system, user_parts)，user_parts 是统一的中间表示。

    openai 后端把 image 转 image_url；gemini 后端转 Part.from_bytes。
    """
    imgs = s.images
    tool_imgs = s.tool_images or []

    if mode == "standard":
        system = systems["std"]
        texts, order = [], []
        for k in range(len(imgs)):
            order.append(("image", k))
        order.append(("text", s.question_text))
        return system, order

    if mode == "pp":
        system = systems["pp"]
        if not s.pp:
            raise KeyError(f"{task}/{s.idx} 缺 P² 文本")
        order = [("image", k) for k in range(len(imgs))]
        # 上游 MVR 是 question_ + "\n" + flow_pp；其余任务保持同一拼法
        order.append(("text", s.question_text + "\n" + s.pp))
        return system, order

    if mode == "tool":
        system = systems["tool"]
        if task == "mvr" and tool_imgs:
            return system, [("text", "Image 1"), ("image", 0),
                            ("text", "Image 2"), ("image", 1),
                            ("text", "Optical Flow"), ("tool", 0),
                            ("text", s.question_text)]
        if tool_imgs:
            return system, [("image", k) for k in range(len(imgs))] + \
                           [("tool", k) for k in range(len(tool_imgs))] + \
                           [("text", s.question_text)]
        raise KeyError(f"{task} 没有工具图，tool 模式不可用")

    raise ValueError(f"未知模式 {mode}")


# ---------------------------------------------------------------- 后端调用
class Backend:
    def __init__(self, name: str, model: str, api_key: str, base_url: str | None):
        self.name = name
        self.model = model
        if name == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, base_url=base_url or None, timeout=300)
        else:
            from google import genai
            from google.genai import types as gtypes
            if base_url:
                # 中转站若是 Google 原生协议，用 http_options 指过去；
                # 若中转只提供 OpenAI 兼容接口，则请改用 --backend openai + gemini 的模型名。
                self.client = genai.Client(
                    api_key=api_key,
                    http_options=gtypes.HttpOptions(base_url=base_url.rstrip("/")))
            else:
                self.client = genai.Client(api_key=api_key)
        self.sdk = self._sdk_version()

    def _sdk_version(self) -> str:
        try:
            if self.name == "openai":
                import openai
                return openai.__version__
            import google.genai as g
            return getattr(g, "__version__", "unknown")
        except Exception:                                    # noqa: BLE001
            return "unknown"

    def call(self, system: str, order: list, s: Sample) -> dict:
        if self.name == "openai":
            return self._call_openai(system, order, s)
        return self._call_gemini(system, order, s)

    def _call_openai(self, system: str, order: list, s: Sample) -> dict:
        content = []
        for kind, k in order:
            if kind == "text":
                content.append({"type": "text", "text": str(k)})
            elif kind == "image":
                content.append({"type": "image_url",
                                "image_url": {"url": img_to_data_uri(s.images[k])}})
            else:
                content.append({"type": "image_url",
                                "image_url": {"url": img_to_data_uri(s.tool_images[k])}})
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": content}],
            max_completion_tokens=MAX_OUT,
        )
        txt = (r.choices[0].message.content or "").strip()
        u = getattr(r, "usage", None)
        return {
            "text": txt,
            "prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
            "finish_reason": getattr(r.choices[0], "finish_reason", None),
        }

    def _call_gemini(self, system: str, order: list, s: Sample) -> dict:
        from google.genai import types
        parts = []
        for kind, k in order:
            if kind == "text":
                parts.append(types.Part.from_text(text=str(k)))
            elif kind == "image":
                b, mime = img_to_bytes(s.images[k])
                parts.append(types.Part.from_bytes(data=b, mime_type=mime))
            else:
                b, mime = img_to_bytes(s.tool_images[k])
                parts.append(types.Part.from_bytes(data=b, mime_type=mime))
        r = self.client.models.generate_content(
            model=self.model,
            contents=types.Content(role="user", parts=parts),
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0.0,
                max_output_tokens=MAX_OUT_GEMINI),
        )
        txt = (getattr(r, "text", None) or "").strip()
        um = getattr(r, "usage_metadata", None)
        return {
            "text": txt,
            "prompt_tokens": getattr(um, "prompt_token_count", None),
            "completion_tokens": getattr(um, "candidates_token_count", None),
            "finish_reason": str(getattr(r.candidates[0], "finish_reason", "")) if getattr(r, "candidates", None) else None,
        }


# ---------------------------------------------------------------- 落盘
def out_path(backend: str, model: str, task: str, mode: str) -> pathlib.Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    d = OUTROOT / f"{backend}_{slug}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{task}_{mode}.jsonl"


def done_set(p: pathlib.Path) -> set[str]:
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                if r.get("pred"):
                    out.add(r["idx"])
            except json.JSONDecodeError:
                continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openai", "gemini"], required=True)
    ap.add_argument("--model", default="", help="冻结的快照 id，如 gpt-6.2-sol / gemini-4-neon")
    ap.add_argument("--tasks", default="mvr")
    ap.add_argument("--modes", default="standard,pp")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印消息骨架，不调 API")
    ap.add_argument("--base-url", default="", help="走中转/自建网关时指定")
    ap.add_argument("--key-env", default="",
                    help="用哪个环境变量做 key。中转站上 Gemini 也走 OpenAI 兼容接口时，"
                         "写 --backend openai --model gemini-4-argon --key-env GEMINI_API_KEY")
    ap.add_argument("--env-file", default=str(ROOT / ".frontier_env"))
    ap.add_argument("--max-consec-errors", type=int, default=8,
                    help="连续失败多少条判定通道不可用并停止（默认 8）")
    args = ap.parse_args()

    model = args.model or DEFAULT_MODELS[args.backend]
    tasks = args.tasks.split(",")
    modes = args.modes.split(",")
    systems = load_systems(args.backend)

    key = ""
    envp = pathlib.Path(args.env_file)
    if envp.exists():
        for line in envp.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    os.environ.setdefault(k.strip(), v)
    key_env = args.key_env or ("OPENAI_API_KEY" if args.backend == "openai" else "GEMINI_API_KEY")
    key = os.environ.get(key_env, "")
    base_url = args.base_url or os.environ.get(
        "OPENAI_BASE_URL" if args.backend == "openai" else "GEMINI_BASE_URL", "")

    print(f"backend={args.backend} model={model} tasks={tasks} modes={modes} "
          f"key={'SET' if key else 'MISSING'} base_url={base_url or '官方'} "
          f"dry_run={args.dry_run}", flush=True)

    be = None if args.dry_run else Backend(args.backend, model, key, base_url or None)
    if be:
        print(f"sdk={be.sdk}", flush=True)

    tot_ok = tot_n = 0
    tok_in = tok_out = 0
    for task in tasks:
        samples = build_samples(task, args.limit)
        print(f"[{task}] {len(samples)} 条", flush=True)
        for mode in modes:
            p = out_path(args.backend, model, task, mode)
            done = done_set(p) if args.resume else set()
            n = ok = 0
            consec_err = 0
            for s in samples:
                if s.idx in done:
                    continue
                try:
                    system, order = build_messages(args.backend, task, mode, s, systems)
                except KeyError as e:
                    print(f"  跳过 {e}", flush=True)
                    continue
                n += 1
                if args.dry_run:
                    txt_len = sum(len(str(k)) for kd, k in order if kd == "text")
                    nimg = sum(1 for kd, _ in order if kd in ("image", "tool"))
                    if n <= 2:
                        print(f"  [{task}/{mode}] {s.idx} sys={len(system)}c "
                              f"text={txt_len}c imgs={nimg}", flush=True)
                    continue

                rec = {"idx": s.idx, "task": task, "mode": mode,
                       "model": model, "backend": args.backend,
                       "gold": s.gold, "gold_n": norm_choice(s.gold),
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                t0 = time.time()
                last_err = None
                for attempt in range(3):
                    try:
                        res = be.call(system, order, s)
                        pred = extract_choice(res["text"])
                        rec.update(pred=pred,
                                   correct=(pred == rec["gold_n"]) if pred else None,
                                   sec=round(time.time() - t0, 2),
                                   prompt_tokens=res["prompt_tokens"],
                                   completion_tokens=res["completion_tokens"],
                                   finish_reason=res["finish_reason"],
                                   output=res["text"])
                        tok_in += res["prompt_tokens"] or 0
                        tok_out += res["completion_tokens"] or 0
                        last_err = None
                        break
                    except Exception as e:                   # noqa: BLE001
                        last_err = f"{type(e).__name__}: {str(e)[:300]}"
                        time.sleep(min(2 ** attempt * 2, 30))
                if last_err:
                    # 错误记录一律写到旁挂文件，绝不写进主文件：
                    # 否则 --resume 会把失败条目当成"已完成"永久跳过（11-21 踩过）。
                    rec.update(pred=None, correct=None, error=last_err)
                    print(f"  [{task}/{mode}] {s.idx} ERR {last_err[:120]}", flush=True)
                    err_path = p.with_suffix(".errors.jsonl")
                    with err_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    consec_err += 1
                    if consec_err >= args.max_consec_errors:
                        print(f"\n!! 连续 {consec_err} 条失败，判定通道不可用，停止。"
                              f"\n!! 最后错误：{last_err[:200]}"
                              f"\n!! 已成功的记录都在 {p}，恢复后带 --resume 续跑即可。",
                              flush=True)
                        return 2
                    continue
                consec_err = 0
                with p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec.get("pred"):
                    ok += rec["correct"] is True
                if n % 10 == 0:
                    print(f"  [{task}/{mode}] {n} 条，当前 {ok}/{n}，"
                          f"{rec.get('sec', 0)}s/条", flush=True)
            if not args.dry_run and n:
                pct = 100 * ok / n
                print(f"== {task}/{mode}: {ok}/{n} = {pct:.2f}%  "
                      f"tokens in/out={tok_in}/{tok_out}", flush=True)
                tot_ok += ok
                tot_n += n

    if not args.dry_run and tot_n:
        print(f"\nTOTAL {tot_ok}/{tot_n} = {100*tot_ok/tot_n:.2f}% "
              f"tokens in={tok_in} out={tok_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
