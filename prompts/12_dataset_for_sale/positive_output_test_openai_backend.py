import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from joyprobe.llm import OpenAIBackend

SEEN = []


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        msg = "<think>plan</think>Hello " + body["messages"][-1]["content"]
        out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": msg}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_openai_backend_roundtrip():
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = OpenAIBackend(model="Qwen/Qwen3-8B", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                      temperature=0.7, max_new_tokens=50, enable_thinking=False)
    out = asyncio.run(b.chat_many([[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]]))
    srv.shutdown()
    assert sorted(out) == ["Hello a", "Hello b"]  # think block stripped
    assert SEEN[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert SEEN[0]["max_tokens"] == 50 and SEEN[0]["temperature"] == 0.7
