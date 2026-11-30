"""闭源模型 MVR 三模式（OpenAI 兼容接口），严格对齐 upstream/run_gpt.py。

与开源模型的差异（都是上游本身就这么写的，不是我们改的）：
  · 图片统一 resize 到最长边 336（LANCZOS）再 base64
  · 三模式都只给 system + 图文，**没有 ICL 示例**
  · tool 模式把光流图当第三张图，并插入 "Image 1"/"Image 2"/"Optical Flow" 文本标签
  · 判定为 prediction == answer 的严格字符串相等（不做 extract_choice）
  · max_completion_tokens = 8192

key 从环境变量读，绝不写进文件：
    export API_KEY=sk-xxx
    python 50_run_mvr_api.py --base-url https://xxx.com/v1 --model gpt-5-mini-2025-08-07
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

import p2_generator as pp
from blink_data import images, load_subset

ROOT = pathlib.Path(__file__).resolve().parent.parent
FLOW_DIR = ROOT / "data" / "derived" / "flow"
FLOW_IMG_DIR = ROOT / "data" / "derived" / "flow_img"
RESULT_DIR = ROOT / "results"

MAX_DIM = 336  # 上游 resize_image_max_dim 默认值

SYS_STD = (
    "You are an oracle answering multiple-choice questions about images. "
    "In your answer, only output the letter enclosed by parenthesis---i.e. (A)---without any prose."
)
SYS_PP = (
    "You are an oracle answering multiple-choice questions about images. You will receive extra "
    "visual information or instructions in textual format to assist you in answering. They will be "
    "enclosed in <perceptionprogram></perceptionprogram> tags. Use this information as much as "
    "possible to get more precise answers. When answering, only output the letter enclosed by "
    "parenthesis---i.e. (A)---without any prose."
)
SYS_TOOL = (
    "You are an oracle answering multiple-choice questions about images. You will be provided two "
    "images (image 1 and image 2) and their corresponding optical flow, you should use both to "
    "answer. In the optical flow, purple, pink, red, yellow, orange hues indicate rightward motion, "
    "while blue, turquoise, green, cyan indicate leftward motion. In your answer, only output the "
    "letter enclosed by parenthesis---i.e. (A)---without any prose."
)


def to_data_uri(img: Image.Image) -> str:
    """缩到最长边 336 后转 data URI（对齐上游 _to_data_uri → resize_image_max_dim）。"""
    w, h = img.size
    if w > MAX_DIM or h > MAX_DIM:
        if w > h:
            img = img.resize((MAX_DIM, int(h * MAX_DIM / w)), Image.Resampling.LANCZOS)
        else:
            img = img.resize((int(w * MAX_DIM / h), MAX_DIM), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_pp_block(idx: str, grid: int) -> str:
    flow = np.load(FLOW_DIR / f"{idx}.npy")
    text, _ = pp.emit_perception_program(
        modality="flow", field=flow, grid=(grid, grid),
        add_relations=False, tau=0.08, relation_cap=500)
    return text


class Client:
    """统一封装 OpenAI 兼容 / Gemini 原生两种协议。

    Gemini 侧参数对齐 upstream/run_gemini.py：temperature=0.0、max_output_tokens=8000。
    注意上游 run_gemini.py 的 MVR pp 段落用的是 semantic+coords（从其它任务复制残留，
    flow 任务用不上），此处按与 GPT/Qwen 一致的 flow P² 处理，属必要偏离，已记录台账。
    """

    def __init__(self, base_url: str, key: str, model: str,
                 provider: str = "openai", timeout: int = 300):
        self.provider = provider
        self.key = key
        self.model = model
        self.timeout = timeout
        if provider == "gemini":
            self.base = base_url.rstrip("/")
            self.url = f"{self.base}/models/{model}:generateContent?key={key}"
        else:
            self.url = base_url.rstrip("/") + "/chat/completions"
        # 支持走本地代理；不走代理时置空
        proxy = os.environ.get("API_PROXY", "http://127.0.0.1:7892")
        handler = urllib.request.ProxyHandler(
            {"http": proxy, "https": proxy}) if proxy else urllib.request.ProxyHandler({})
        self.opener = urllib.request.build_opener(handler)

    def _gemini_payload(self, messages: list[dict], max_tokens: int) -> dict:
        system_parts, contents = [], []
        for m in messages:
            if m["role"] == "system":
                system_parts.append({"text": m["content"]})
                continue
            parts = []
            for c in m["content"]:
                if c["type"] == "text":
                    parts.append({"text": c["text"]})
                else:
                    uri = c["image_url"]["url"]
                    # data:image/png;base64,xxxx
                    header, b64 = uri.split(",", 1)
                    mime = header.split(";")[0].split(":")[1]
                    parts.append({"inline_data": {"mime_type": mime, "data": b64}})
            contents.append({"role": "user", "parts": parts})
        return {
            "system_instruction": {"parts": system_parts},
            "contents": contents,
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
        }

    def chat(self, messages: list[dict], max_tokens: int = 8192) -> tuple[str, dict]:
        if self.provider == "gemini":
            payload = json.dumps(self._gemini_payload(messages, min(max_tokens, 8000))).encode()
            req = urllib.request.Request(
                self.url, data=payload, headers={"Content-Type": "application/json"})
            with self.opener.open(req, timeout=self.timeout) as r:
                d = json.loads(r.read())
            cand = (d.get("candidates") or [{}])[0]
            # 跳过 thinking 片段，只取正式回答
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])
                           if not p.get("thought"))
            return text.strip(), d.get("usageMetadata", {})

        payload = json.dumps({
            "model": self.model, "messages": messages,
            "max_completion_tokens": max_tokens,
        }).encode()
        req = urllib.request.Request(
            self.url, data=payload,
            headers={"Authorization": f"Bearer {self.key}",
                     "Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        content = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return content.strip(), d.get("usage", {})


def build_messages(mode: str, s, idx: str, grid: int) -> list[dict]:
    imgs = images(s)[:2]
    q = (s["prompt"] + "\n" + s["question"]).strip()

    if mode == "standard":
        return [
            {"role": "system", "content": SYS_STD},
            {"role": "user", "content":
                [{"type": "image_url", "image_url": {"url": to_data_uri(im)}} for im in imgs]
                + [{"type": "text", "text": q}]},
        ]

    if mode == "pp":
        text = q + "\n" + build_pp_block(idx, grid)
        return [
            {"role": "system", "content": SYS_PP},
            {"role": "user", "content":
                [{"type": "image_url", "image_url": {"url": to_data_uri(im)}} for im in imgs]
                + [{"type": "text", "text": text}]},
        ]

    # tool：三张图，带文本标签（上游顺序：Image 1 → Image 2 → Optical Flow → 问题）
    flow_img = Image.open(FLOW_IMG_DIR / f"{idx}.png").convert("RGB")
    return [
        {"role": "system", "content": SYS_TOOL},
        {"role": "user", "content": [
            {"type": "text", "text": "Image 1"},
            {"type": "image_url", "image_url": {"url": to_data_uri(imgs[0])}},
            {"type": "text", "text": "Image 2"},
            {"type": "image_url", "image_url": {"url": to_data_uri(imgs[1])}},
            {"type": "text", "text": "Optical Flow"},
            {"type": "image_url", "image_url": {"url": to_data_uri(flow_img)}},
            {"type": "text", "text": q},
        ]},
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "gemini"])
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--model", default="gpt-5-mini-2025-08-07")
    ap.add_argument("--tag", default="gpt-5-mini", help="结果文件名里用的短名")
    ap.add_argument("--modes", nargs="+", default=["standard", "tool", "pp"],
                    choices=["standard", "tool", "pp"])
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.0, help="每次调用后的间隔秒数（绕 RPM 限制）")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    key = (os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
           or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if not key:
        print("缺少环境变量 API_KEY / OPENAI_API_KEY / GEMINI_API_KEY", file=sys.stderr)
        return 2

    client = Client(args.base_url, key, args.model, provider=args.provider)
    df = load_subset("Multi-view_Reasoning")
    n = len(df) if args.limit <= 0 else min(args.limit, len(df))
    RESULT_DIR.mkdir(exist_ok=True)

    for mode in args.modes:
        out_path = RESULT_DIR / f"mvr_{args.tag}_{mode}.jsonl"
        rows, done = [], set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows.append(r)
                    done.add(r["idx"])
            print(f"[{mode}] 续跑：已完成 {len(done)} 条", flush=True)

        fout = open(out_path, "a", encoding="utf-8")
        for i in range(n):
            s = df.iloc[i]
            idx = str(s["idx"])
            if idx in done:
                continue
            msgs = build_messages(mode, s, idx, args.grid)
            gold = str(s["answer"]).strip()
            rec, err = None, None
            for attempt in range(args.retries):
                t0 = time.time()
                try:
                    out, usage = client.chat(msgs)
                    rec = {"idx": idx, "mode": mode, "gold": gold, "pred": out,
                           "correct": out == gold, "sec": round(time.time() - t0, 2),
                           "usage": usage, "question": s["question"], "output": out}
                    break
                except urllib.error.HTTPError as e:
                    err = f"HTTP {e.code} {e.read()[:200].decode('utf-8', 'replace')}"
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                print(f"  [{mode}] {idx} 第 {attempt + 1} 次失败：{err}", flush=True)
                time.sleep(min(2 ** attempt * 2, 20))

            if rec is None:
                rec = {"idx": idx, "mode": mode, "gold": gold, "pred": None,
                       "correct": False, "sec": 0, "usage": {}, "question": s["question"],
                       "output": "", "error": err}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            rows.append(rec)
            done.add(idx)
            print(f"[{mode}] {len(done)}/{n} {'OK ' if rec['correct'] else 'x  '} "
                  f"gold={gold} pred={rec['pred']!r} {rec['sec']}s", flush=True)
            if args.sleep:
                time.sleep(args.sleep)
        fout.close()

        ok = sum(1 for r in rows if r["correct"])
        tot = sum(r.get("usage", {}).get("total_tokens", 0) for r in rows)
        print(f"\n== {mode}: acc={ok / max(len(rows), 1):.2%} ({ok}/{len(rows)}) "
              f"tokens={tot}\n", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
