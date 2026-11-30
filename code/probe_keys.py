"""探测 API key 属于哪家网关、可用哪些模型。

key 一律从环境变量读，不写进文件。
用法：
    OPENAI_KEY=sk-xxx GEMINI_KEY=sk-yyy python probe_keys.py
"""
import json
import os
import urllib.error
import urllib.request

PROXY = {"http": "http://127.0.0.1:7892", "https": "http://127.0.0.1:7892"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler(PROXY))

GPT_KEY = os.environ.get("OPENAI_KEY", "")
GEM_KEY = os.environ.get("GEMINI_KEY", "")


def probe(name: str, url: str, headers: dict) -> None:
    req = urllib.request.Request(url, headers=headers)
    try:
        with OPENER.open(req, timeout=30) as r:
            body = r.read()[:4000].decode("utf-8", "replace")
            print(f"[{name}] HTTP 200")
            try:
                data = json.loads(body)
                items = data.get("data") or data.get("models") or []
                ids = []
                for m in items:
                    mid = m.get("id") or m.get("name") or ""
                    if mid:
                        ids.append(mid)
                print(f"  模型数={len(ids)}")
                hit = [i for i in ids if any(t in i.lower() for t in ("gpt-5", "gemini", "o4", "o3"))]
                print(f"  关键模型: {hit[:20]}")
            except Exception:
                print(f"  body: {body[:300]}")
    except urllib.error.HTTPError as e:
        detail = e.read()[:300].decode("utf-8", "replace")
        print(f"[{name}] HTTP {e.code}  {detail}")
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] ERR {type(e).__name__} {str(e)[:160]}")


# 1) 官方端点
probe("openai-official", "https://api.openai.com/v1/models",
      {"Authorization": f"Bearer {GPT_KEY}"})
probe("google-official",
      f"https://generativelanguage.googleapis.com/v1beta/models?key={GEM_KEY}", {})

# 2) 常见聚合网关（OpenAI 兼容，都是 /v1/models）
GATEWAYS = [
    ("aihubmix", "https://aihubmix.com/v1/models"),
    ("openrouter", "https://openrouter.ai/api/v1/models"),
    ("gptsapi", "https://api.gptsapi.net/v1/models"),
    ("chatanywhere", "https://api.chatanywhere.tech/v1/models"),
    ("closeai", "https://api.closeai-proxy.xyz/v1/models"),
    ("302ai", "https://api.302.ai/v1/models"),
    ("siliconflow", "https://api.siliconflow.cn/v1/models"),
    ("deepbricks", "https://api.deepbricks.ai/v1/models"),
]
for name, url in GATEWAYS:
    probe(f"gw:{name}", url, {"Authorization": f"Bearer {GPT_KEY}"})
