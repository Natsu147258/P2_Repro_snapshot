"""用真实 chat/completions 调用验证 key 归属（/v1/models 可能是公开端点，不代表有权限）。"""
import json
import os
import urllib.error
import urllib.request

PROXY = {"http": "http://127.0.0.1:7892", "https": "http://127.0.0.1:7892"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler(PROXY))
GPT_KEY = os.environ.get("OPENAI_KEY", "")
GEM_KEY = os.environ.get("GEMINI_KEY", "")


def chat(tag: str, url: str, key: str, model: str) -> None:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_tokens": 8,
    }).encode()
    req = urllib.request.Request(
        url, data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=60) as r:
            d = json.loads(r.read())
            txt = d.get("choices", [{}])[0].get("message", {}).get("content", "")
            print(f"[{tag}] 200 OK  model={d.get('model')}  reply={txt!r}")
            return True
    except urllib.error.HTTPError as e:
        print(f"[{tag}] HTTP {e.code}  {e.read()[:200].decode('utf-8','replace')}")
    except Exception as e:  # noqa: BLE001
        print(f"[{tag}] ERR {type(e).__name__} {str(e)[:160]}")
    return False


CASES = [
    ("gpt@aihubmix", "https://aihubmix.com/v1/chat/completions", GPT_KEY, "gpt-5-mini"),
    ("gpt@openrouter", "https://openrouter.ai/api/v1/chat/completions", GPT_KEY, "openai/gpt-5-mini"),
    ("gem@aihubmix", "https://aihubmix.com/v1/chat/completions", GEM_KEY, "gemini-2.5-pro"),
    ("gem@openrouter", "https://openrouter.ai/api/v1/chat/completions", GEM_KEY, "google/gemini-2.5-pro"),
]
for tag, url, key, model in CASES:
    if key:
        chat(tag, url, key, model)
