"""A local stand-in for the Mistral API, for the real Vibe: model catalogue and streamed chat completions.

It also plays the HTTP proxy of the run: every other host Vibe tries to reach shows up in ``seen`` and is
refused, so a contract run never leaves the machine and needs no key."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "zai-glm-5-3"
LEVELS = ["off", "low", "medium", "high", "max"]


def text(content, **extra):
    return {"role": "assistant", "content": content, **extra}


def thinking(content):
    return {"role": "assistant", "content": [{"type": "thinking", "thinking": [{"type": "text", "text": content}]}]}


def calls(*items):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"index": i, "id": f"call{i:05d}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(arguments)}} for i, (name, arguments) in enumerate(items)]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def refuse(self):
        self.server.seen.append(f"{self.command} {self.path.split('?')[0]}")
        self.close_connection = True
        self.reply(403, {"detail": "refused by the contract test"})

    do_CONNECT = do_PUT = do_DELETE = do_PATCH = do_HEAD = refuse

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/v1/model-catalog":
            return self.reply(200, {"models": [
                {"id": MODEL, "label": MODEL, "max_context_length": 1_000_000, "parameters": {"reasoning": LEVELS},
                 "capabilities": {"completion_chat": True, "function_calling": True}}]})
        self.server.seen.append(f"GET {path}")
        self.reply(404, {"detail": "not found"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.split("?")[0] != "/v1/chat/completions":
            return self.refuse()
        body = json.loads(body)
        self.server.completions.append(body)
        deltas, delay = self.server.script(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        called = False
        try:
            for delta in deltas:
                called = called or "tool_calls" in delta
                self.event({"delta": delta, "finish_reason": None})
                time.sleep(delay)
            self.event({"delta": {"content": ""}, "finish_reason": "tool_calls" if called else "stop"},
                       usage={"prompt_tokens": 50, "completion_tokens": 7, "total_tokens": 57})
            self.wfile.write(b"data: [DONE]\n\n")
            self.server.finished += 1
        except OSError:  # Vibe closed the stream (Stop)
            self.server.cut += 1

    def event(self, choice, **extra):
        chunk = {"id": "cmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                 "choices": [{"index": 0, **choice}], **extra}
        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.flush()


class FakeMistral(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.seen: list[str] = []  # every request that is not a catalogue read or a completion
        self.completions: list[dict] = []
        self.finished = self.cut = 0
        self.script = lambda body: ([text("OK")], 0.0)  # body -> (deltas, seconds between them)
        self.url = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, *_):  # a client that went away
        pass

    def close(self):
        self.shutdown()
        self.server_close()

    def vibe_env(self):
        """Vibe's credentials (as ``vibe_credentials`` gives them), all on this server."""
        return {"MISTRAL_API_KEY": "contract-test-key", "VIBE_PROVIDERS": json.dumps([{
            "name": "mistral", "api_base": f"{self.url}/v1", "api_key_env_var": "MISTRAL_API_KEY",
            "browser_auth_base_url": self.url, "browser_auth_api_base_url": f"{self.url}/api",
            "backend": "mistral"}])}

    def proxy_env(self):
        return {"HTTPS_PROXY": self.url, "HTTP_PROXY": self.url, "NO_PROXY": "127.0.0.1,localhost"}
