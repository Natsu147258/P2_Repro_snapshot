"""跑官方 Visual Sketchpad agent，为 Fig.7 采集真实 token 成本。

为什么需要它
------------
Fig.7 比的是「同一任务，P² 一次读完 vs VS 多轮画图」的总 token。P² 那侧我们已有
（code/120_fig7_tokens.py 用本地 tokenizer 精确计）。VS 那侧必须真的把官方 agent 跑起来，
拿到完整对话轨迹，再自己数 token —— 中转站返回的 usage 有「~340 / ~4700」双口径污染，
不能用。

token 口径（与论文 Fig.7 的「每样本总量」一致）
----------------------------------------------
* prompt 侧：autogen 每轮都把**全部历史**重发一次，所以第 k 轮 prompt = 前 k-1 轮所有消息。
  这里逐轮累加 = 实际计费量，和 usage_summary 的 total 同口径，但我们自己数，绕开中转。
* 文本：tiktoken o200k_base 精确计数。
* 图像：按 OpenAI 官方 tile 公式 85 + 170*ceil(w/512)*ceil(h/512)（先缩到 2048，
  短边再缩到 768）。轨迹里是裸 base64 PNG，只解前 40 字节取 IHDR 宽高，不做全图解码。

用法
----
    cd G:/P2_Repro
    set P2_LOCAL_EXPERTS=1
    set OPENAI_API_KEY=...
    set OPENAI_BASE_URL=https://...
    set P2_VS_MODEL=gpt-5-mini
    ./vs_env/Scripts/python.exe code/131_vs_run.py --task blink_depth --limit 20

产出
----
    results/fig7_vs/<task>/<sample>/output.json     官方 agent 原始轨迹
    results/fig7_vs/tokens_<task>.jsonl             每样本 token 计数 + 判对错
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]

# 中转站的别名池里会混进已停用分组的账号，命中就整条 403 "API Key 所属分组已停用"。
# 实测同一批请求里约一半会撞上，重试通常能落到健康账号，所以按瞬时错误处理。
#
# 2026-11-24 又发现第二类：部分账号 "This group only supports streaming generation
# requests"，返回 400 stream_required。官方 agent（autogen 0.2.26）走的是非流式调用，
# 没法改成流式聚合。实测各档非流式成功率：terra 6/6、6-sol 4/6、5.6-sol 2/6、
# 6.2-astra 2/6 —— 要跑 agent 就优先选 terra 档。
TRANSIENT_HINTS = ("403", "429", "500", "502", "503", "stream_required",
                   "timeout", "Connection")
REPO = ROOT / "upstream" / "VisualSketchpad-main"
AGENT = REPO / "agent"


# ------------------------------------------------------------------ token 计数
def _png_size(b64: str):
    """只解前 40 字节的 base64 拿 PNG IHDR 宽高，避免整个图解码。"""
    try:
        head = base64.b64decode(b64[:64] + "=" * (-len(b64[:64]) % 4))
        if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    except Exception:
        pass
    return None


def image_tokens(b64: str, detail: str | None = None) -> int:
    if detail == "low":
        return 85
    wh = _png_size(b64)
    if not wh:
        return 85  # 拿不到尺寸就按最小档，宁可低估
    w, h = wh
    # 第一步：长边缩到 2048
    s = min(1.0, 2048 / max(w, h))
    w, h = w * s, h * s
    # 第二步：短边缩到 768
    s = 768 / min(w, h)
    if s < 1:
        w, h = w * s, h * s
    tiles = math.ceil(w / 512) * math.ceil(h / 512)
    return 85 + 170 * tiles


def msg_tokens(m, enc):
    """返回 (文本 token, 图像 token)。"""
    c = m.get("content")
    if isinstance(c, str):
        return len(enc.encode(c)), 0
    t = i = 0
    for part in c or []:
        if not isinstance(part, dict):
            t += len(enc.encode(str(part)))
            continue
        if part.get("type") == "text":
            t += len(enc.encode(part.get("text") or ""))
        elif part.get("type") == "image_url":
            u = part.get("image_url")
            detail = None
            if isinstance(u, dict):
                detail = u.get("detail")
                u = u.get("url") or ""
            if isinstance(u, str) and u.startswith("data:"):
                u = u.split(",", 1)[-1]
            i += image_tokens(u or "", detail)
    return t, i


def count_trace(trace, enc):
    """按「每轮重发全部历史」的计费口径累计。"""
    prompt_t = prompt_i = completion = 0
    hist_t = hist_i = 0
    n_calls = 0
    for m in trace:
        if not isinstance(m, dict):
            continue
        t, i = msg_tokens(m, enc)
        if m.get("role") == "assistant":
            prompt_t += hist_t
            prompt_i += hist_i
            completion += t
            n_calls += 1
        hist_t += t
        hist_i += i
    return {
        "n_turns": n_calls,
        "prompt_text": prompt_t,
        "prompt_image": prompt_i,
        "prompt_total": prompt_t + prompt_i,
        "completion": completion,
        "total": prompt_t + prompt_i + completion,
    }


# ------------------------------------------------------------------ 判分
# 解析统一放在 choice_parse.py（记录了两次判分 bug 的成因），这里只做导入。
# 注意：正在运行的批次用的是旧逻辑，跑完后用 145_rescore_vs.py 统一重算。
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from choice_parse import extract_choice, gold_choice, last_assistant_text  # noqa: E402


# ------------------------------------------------------------------ 重试包装
def run_agent_retry(run_agent, td: pathlib.Path, out_parent: pathlib.Path, retries: int = 5):
    """跑一条样本，瞬时错误（403/429/5xx）自动重试。

    为什么要它：2026-11-24 中转站别名池里混入了已停用分组的账号，
    同一批 15 条里有 7 条直接 403，而紧接着重试往往成功。
    重试前清掉半成品目录，避免读到上一次写下的 {'error': ...}。
    """
    last = None
    for i in range(retries):
        try:
            run_agent(str(td) + "/", str(out_parent), task_type="vision")
            trace = json.load(open(out_parent / td.name / "output.json", encoding="utf-8"))
            if isinstance(trace, dict):          # 报错时官方写的是 {'error': ...}
                raise RuntimeError(f"agent 报错: {trace}")
            return trace
        except Exception as e:
            last = e
            msg = str(e)
            if i + 1 < retries and any(h in msg for h in TRANSIENT_HINTS):
                print("    瞬时错误，重试 %d/%d：%s" % (i + 1, retries - 1, msg[:70]), flush=True)
                # 刻意不清理旧产物：官方 main.py 用 open(..., "w") 覆盖写 output.json，
                # 不需要预删；而任何删除都会累计进本轮的安全删除计数（scope=turn，
                # 阈值 50），累计到阈值就抛异常把进程打挂。
                time.sleep(3 * (i + 1))
                continue
            raise
    raise last  # pragma: no cover


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="blink_depth")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "fig7_vs"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("!! 没有 OPENAI_API_KEY，无法调用 LLM", flush=True)
        return 2

    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")

    os.chdir(AGENT)
    sys.path.insert(0, str(AGENT))
    sys.path.insert(0, str(REPO))
    from main import run_agent                       # noqa: E402

    task_dirs = sorted((REPO / "tasks" / args.task / "processed").iterdir())
    task_dirs = task_dirs[args.offset: args.offset + args.limit] if args.limit else task_dirs[args.offset:]
    out_root = pathlib.Path(args.out)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()   # 锚到工程根，不吃 chdir 的影响
    tok_path = out_root / f"tokens_{args.task}.jsonl"
    out_root.mkdir(parents=True, exist_ok=True)

    print("[vs] task=%s n=%d model=%s base=%s" % (
        args.task, len(task_dirs), os.environ.get("P2_VS_MODEL"),
        os.environ.get("OPENAI_BASE_URL") or "(官方)"), flush=True)

    done = set()
    if args.resume and tok_path.exists():
        for line in tok_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            # 只把成功样本算作已完成：失败记录（403 用尽重试等）必须重跑，
            # 否则 resume 会把它们当成"已做过"永久跳过。
            if rec.get("ok"):
                done.add(rec["sample"])

    for k, td in enumerate(task_dirs, 1):
        name = td.name
        if name in done:
            print("[%d/%d] %s 跳过（已有）" % (k, len(task_dirs), name), flush=True)
            continue
        t0 = time.time()
        rec = {"sample": name, "task": args.task, "ok": False}
        try:
            trace = run_agent_retry(run_agent, td, out_root / args.task)
            cnt = count_trace(trace, enc)
            req = json.load(open(td / "request.json", encoding="utf-8"))
            pred = extract_choice(last_assistant_text(trace))
            rec.update(cnt)
            # 中转自己报的用量（只用于盯花费，不进 Fig.7 的数——它有双口径污染）
            try:
                us = json.load(open(out_root / args.task / name / "usage_summary.json",
                                    encoding="utf-8"))
                tot = us.get("total") or {}
                rec["api_tokens"] = sum(v.get("total_tokens", 0) for v in tot.values()
                                        if isinstance(v, dict))
            except Exception:
                rec["api_tokens"] = None
            rec["pred"] = pred
            rec["gold"] = gold_choice(req.get("answer"))
            rec["correct"] = bool(pred and rec["gold"] and pred == rec["gold"])
            rec["ok"] = True
            print("[%d/%d] %s turns=%d total=%d (txt=%d img=%d out=%d) pred=%s gold=%s %.0fs" % (
                k, len(task_dirs), name, cnt["n_turns"], cnt["total"],
                cnt["prompt_text"], cnt["prompt_image"], cnt["completion"],
                pred, rec["gold"], time.time() - t0), flush=True)
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("[%d/%d] %s 失败 %s" % (k, len(task_dirs), name, rec["error"]), flush=True)
            traceback.print_exc()
        rec["sec"] = round(time.time() - t0, 1)
        rec["model"] = os.environ.get("P2_VS_MODEL")
        with open(tok_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 汇总
    rows = [json.loads(l) for l in tok_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    good = [r for r in rows if r.get("ok")]
    if good:
        import statistics as st
        print("\n=== %s 汇总（n=%d 成功 / %d 总）===" % (args.task, len(good), len(rows)))
        print("每样本 total token: 中位 %d  均值 %d" % (
            st.median([r["total"] for r in good]), st.mean([r["total"] for r in good])))
        print("  其中图像侧 中位 %d，文本侧 中位 %d，输出 中位 %d" % (
            st.median([r["prompt_image"] for r in good]),
            st.median([r["prompt_text"] for r in good]),
            st.median([r["completion"] for r in good])))
        print("轮数 中位 %.0f；准确率 %.1f%%" % (
            st.median([r["n_turns"] for r in good]),
            100.0 * sum(r["correct"] for r in good) / len(good)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
