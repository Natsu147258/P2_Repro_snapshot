"""验证 qiuquoken 中转站的 key 与可用模型。"""
import json
import os
import urllib.error
import urllib.request

BASE = "https://api.qiuquoken.net/v1"
GPT_KEY = os.environ.get("OPENAI_KEY", "")
GEM_KEY = os.environ.get("GEMINI_KEY", "")

# 先试直连；失败再退到本地代理
OPENERS = {
    "direct": urllib.request.build_opener(urllib.request.ProxyHandler({})),
    "proxy": urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": "http://127.0.0.1:7892",
                                     "https": "http://127.0.0.1:7892"})),
}


def get(url: str, key: str):
    for name, op in OPENERS.items():
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
        try:
            with op.open(req, timeout=40) as r:
                return name, r.status, r.read()
        except urllib.error.HTTPError as e:
            return name, e.code, e.read()
        except Exception as e:  # noqa: BLE001
            last = f"{name} ERR {type(e).__name__} {str(e)[:120]}"
    return last, 0, b""


for tag, key in (("GPT", GPT_KEY), ("GEMINI", GEM_KEY)):
    if not key:
        continue
    how, code, body = get(f"{BASE}/models", key)
    print(f"=== {tag} key ({how}) HTTP {code}")
    text = body.decode("utf-8", "replace")
    if code == 200:
        try:
            items = json.loads(text).get("data", [])
            ids = [m.get("id", "") for m in items]
            print(f"  模型数={len(ids)}")
            key_hits = [i for i in ids if any(t in i.lower() for t in
                                              ("gpt-5", "gemini", "mini", "pro"))]
            print(f"  相关模型: {key_hits[:40]}")
        except Exception:
            print("  body:", text[:300])
    else:
        print("  body:", text[:300])
