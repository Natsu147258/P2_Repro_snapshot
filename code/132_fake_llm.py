"""假 LLM：本地起一个 OpenAI 兼容端点，用于在没有 key 时把整条链路跑通。

它只做一件事：按 ReACT 格式吐出「先用一次 depth 工具，再给答案」的固定剧本，
目的是验证 —— 轨迹写盘、工具执行、图像回传、token 计数、判分，全部能走通。
真跑请直接换 OPENAI_BASE_URL 指向中转站，这个文件不需要。

用法：
    ./vs_env/Scripts/python.exe code/132_fake_llm.py --port 8123
    # 另开一个终端
    set OPENAI_BASE_URL=http://127.0.0.1:8123/v1
    set OPENAI_API_KEY=stub
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TURN1 = """THOUGHT 0: I need to know which point is closer to the camera. I will run a depth estimator on the image and look at the two circled locations.
```python
out = depth(image_1)
display(out)
```"""

TURN2 = """THOUGHT 1: The depth map is available and the comparison is done.
ANSWER: (B)
TERMINATE"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):        # 静音
        pass

    def _send(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n) or b"{}")
        msgs = req.get("messages") or []
        n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
        content = TURN1 if n_asst == 0 else TURN2
        print("[fake-llm] msgs=%d assistant=%d -> %s" % (
            len(msgs), n_asst, "code" if n_asst == 0 else "answer"), flush=True)
        self._send(200, {
            "id": "chatcmpl-stub",
            "object": "chat.completion",
            "created": 0,
            "model": req.get("model", "stub"),
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "stub"}]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8123)
    a = ap.parse_args()
    print(f"[fake-llm] listening on http://127.0.0.1:{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
