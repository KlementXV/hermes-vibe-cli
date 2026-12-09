"""Fake ``vibe-app-server --cli-plugins --multiplex``: the documented multiplexed protocol the plugin uses.

Frames ``{"channelId", "message", "open"?}`` on stdin/stdout; a ``null`` message closes a channel and is
echoed once the channel is done; end of input stops every turn and exits. Per channel: ``initialize``,
``initialized``, ``session/start``, ``session/ready/wait``, ``config/effective/read``, ``turn/start``,
``turn/interrupt``, ``runtime/read``, ``session/stop``. A turn does what Vibe 3.2.1 does on the agent
socket (handshake, the two audited sandbox requests, the managed hooks with ``cwd`` = the workspace,
``tools/call`` of the first call) and publishes its reasoning and answer as ``history`` entries with
``append`` patches, as the real app-server does.

Behaviour: ``<state dir>/fake-behaviour.json`` (read at each turn). Records: ``as-calls.jsonl`` (one
line per turn) and ``as-server.jsonl`` (one line per process start: argv, env, pid).
"""

import base64
import json
import os
import queue
import shlex
import socket
import subprocess
import sys
import threading
import time
import tomllib
import uuid
import zlib
from pathlib import Path

HOME = Path(os.environ["VIBE_HOME"])
STATE = HOME.parent
BOOTSTRAP = (Path(__file__).with_name("vibe_helper_bootstrap.txt")).read_text()
PROJECT_SCAN = 'for source in .vibe/*; do if [ -e "$source" ]; then echo "$source"; fi; done'
STORE = Path(os.environ.get("VIBE_SESSION_LOGGING__SAVE_DIR") or "/nonexistent")
out_lock, state_lock = threading.Lock(), threading.Lock()
channels: dict[str, "Channel"] = {}
live = {"now": 0, "peak": 0}


def behaviour() -> dict:
    try:
        return json.loads((STATE / "fake-behaviour.json").read_text())
    except FileNotFoundError:
        return {}


with (STATE / "as-server.jsonl").open("a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ), "pid": os.getpid(), "cwd": os.getcwd()}) + "\n")


def write(frame) -> None:
    with out_lock:
        try:
            sys.stdout.write(json.dumps(frame) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):
            pass


def rpc(path, method, params, timeout=70):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    s.connect(path)
    f = s.makefile("rw")
    f.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
    f.flush()
    line = f.readline()
    s.close()
    return json.loads(line)


def hooks(kind, payload, sid, record):
    cfg = tomllib.loads((HOME / "hooks.toml").read_text())
    for hook in cfg.get("hooks", []):
        if hook["type"] != kind:
            continue
        body = {"session_id": sid, "parent_session_id": None, "transcript_path": str(STORE / "unified" / sid),
                "hook_event_name": kind, **payload}
        p = subprocess.run(hook["command"], shell=True, input=json.dumps(body), capture_output=True, text=True,
                           env=dict(os.environ))
        record.setdefault("hooks", []).append({"kind": kind, "rc": p.returncode})
        if p.returncode != 0 or (p.stdout.strip() and json.loads(p.stdout).get("decision") == "deny"):
            return "deny"
    return "allow"


class Channel:
    def __init__(self, cid, options):
        self.cid, self.options = cid, options or {}
        self.inbox: queue.Queue = queue.Queue()
        self.sid = None
        self.agent = None
        self.turn = None  # {"id", "stop": Event, "thread"}
        self.thread = threading.Thread(target=self.serve, daemon=True)
        live["now"] += 1  # under state_lock (main)
        live["peak"] = max(live["peak"], live["now"])

    def send(self, message) -> None:
        write({"channelId": self.cid, "message": message})

    def notify(self, method, params) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def serve(self) -> None:
        try:
            while (msg := self.inbox.get()) is not None:
                self.handle(msg)
        finally:
            if self.turn is not None:
                self.turn["stop"].set()
                self.turn["thread"].join(10)
            with state_lock:
                live["now"] -= 1
                channels.pop(self.cid, None)
            write({"channelId": self.cid, "message": None})  # the close, echoed once done

    def handle(self, msg) -> None:
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if mid is not None and method is None:
            return  # an answer to a server request
        B = behaviour()

        def reply(result=None, error=None):
            if mid is not None:
                self.send({"jsonrpc": "2.0", "id": mid, **({"error": error} if error else {"result": result or {}})})

        if method == "initialize":
            if B.get("wedge_initialize"):
                return
            reply({"serverInfo": {"name": B.get("server_name", "vibe-app-server"),
                                  "version": B.get("server_version", "3.2.1")}, "processId": os.getpid()})
        elif method == "initialized":
            pass
        elif method == "session/start":
            if B.get("die_on_session_start"):
                os._exit(3)
            self.sid = str(uuid.uuid4())
            self.agent = params.get("agentConfig") or {}
            (STORE / "unified" / self.sid / "journal").mkdir(parents=True, exist_ok=True)
            (STORE / "plugins" / "data" / self.sid / "vibe").mkdir(parents=True, exist_ok=True)
            reply({"state": {"session": {"id": self.sid}}})
        elif method == "session/ready/wait":
            reply({})
        elif method == "config/effective/read":
            models = {m["alias"]: {"thinking": B.get("applied_thinking", m.get("thinking")),
                                   "thinking_levels": B.get("levels", ["low", "high", "max"])}
                      for m in (self.options.get("config") or {}).get("models") or [] if isinstance(m, dict)}
            reply({"config": {"models": models}})
        elif method == "turn/start":
            tid = "turn-" + uuid.uuid4().hex[:8]
            text = "".join(p.get("text", "") for p in params.get("message") or [] if isinstance(p, dict))
            self.turn = {"id": tid, "stop": threading.Event()}
            self.turn["thread"] = threading.Thread(target=self.run_turn, args=(tid, text, B), daemon=True)
            reply({"turn": {"id": tid}})
            self.turn["thread"].start()
        elif method == "turn/interrupt":
            if self.turn is not None and params.get("expectedTurnId") == self.turn["id"]:
                self.turn["interrupt_at"] = time.time()
                self.turn["stop"].set()
            reply({})
        elif method == "runtime/read":
            reply({"runtime": {"stats": {"sessionPromptTokens": 5800, "sessionCompletionTokens": 120,
                                         "sessionCachedTokens": 5400}}, "ready": True})
        elif method == "session/stop":
            reply({})
        else:
            reply(error={"code": -32601, "message": f"no {method}"})

    # one turn -------------------------------------------------------------------------------------
    def run_turn(self, tid, prompt, B) -> None:
        stop = self.turn["stop"]
        record = {"channel": self.cid, "pid": os.getpid(), "sid": self.sid, "turn": tid, "prompt": prompt,
                  "agentConfig": self.agent, "config": self.options.get("config"), "runId": self.options.get("runId"),
                  "home": str(HOME), "shown": {"reasoning": "", "text": ""}}
        status, error, ids = "completed", None, iter(range(1, 1000))

        def pause(seconds) -> bool:
            """Sleep unless interrupted; True if interrupted."""
            return stop.wait(seconds)

        def entry(kind, eid, **fields):
            self.notify("history/entryAdded", {"sessionId": self.sid, "entry": {"id": eid, "type": kind, **fields}})

        def append(eid, path, value):
            self.notify("history/entryUpdated", {"sessionId": self.sid, "entryId": eid, "patch": [
                {"op": "append", "path": path, "value": value},
                {"op": "replace", "path": "/updatedAt", "value": time.time()}]})

        def end():
            if stop.is_set() and status == "completed":
                outcome_status = "interrupted"
            else:
                outcome_status = status
            record.update(status=outcome_status, interrupted=stop.is_set())
            with (STATE / "as-calls.jsonl").open("a") as fh:
                fh.write(json.dumps(record) + "\n")
            self.notify("turn/completed", {"sessionId": self.sid, "turn": {
                "id": tid, "status": outcome_status, "stopReason": B.get("stop_reason"), "error": error,
                "budgetStopReason": B.get("budget")}})

        sock = self.options["agentSocket"]
        try:
            init = rpc(sock, "agent/initialize", {"protocolVersion": 2, "vibeVersion": "3.2.1"})
        except (OSError, ValueError) as exc:
            status, error = "failed", {"code": None, "message": f"handshake failed: {exc}"}
            return end()
        if "error" in init:
            self.notify("agentSocket/aborted", {"sessionId": self.sid, "message": init["error"].get("message")})
            status, error = "failed", {"code": None, "message": "handshake refused"}
            return end()
        res = init.get("result") or {}
        ws, py = res.get("workspace"), res.get("python")
        record["tools"] = res.get("tools")
        def aborted(reply):  # documented: -32002 from any request ends the run as aborted
            message = (reply.get("error") or {}).get("code") == -32002 and reply["error"]["message"]
            if message:
                self.notify("agentSocket/aborted", {"sessionId": self.sid, "message": message})
            return message

        rpc(sock, "sandbox/execute", {"command": PROJECT_SCAN, "cwd": ws, "timeout": 10.0})
        req = base64.urlsafe_b64encode(zlib.compress(json.dumps({"digests": ["ab" * 32], "roots": [ws]}).encode())).decode()
        cmd = shlex.join([py, "-I", "-c", B.get("bootstrap", BOOTSTRAP), "c4" * 32, "skills-scan", "--request-base64", req])
        if aborted(rpc(sock, "sandbox/execute", {"command": cmd, "cwd": "/", "timeout": 60.0})):
            return end()
        for extra in B.get("extra_sandbox", []):
            if aborted(rpc(sock, extra["method"], extra["params"])):
                return end()
        agent = tomllib.loads((HOME / "agents" / f"{self.agent.get('agent')}.toml").read_text())
        record["system"] = (HOME / "prompts" / f"{agent['system_prompt_id']}.md").read_text()
        models = {m["alias"]: m for m in (self.options.get("config") or {}).get("models") or [] if isinstance(m, dict)}
        model = (self.options.get("config") or {}).get("active_model")
        record["thinking"] = (models.get(model) or {}).get("thinking")
        if pause(B.get("sleep_before_llm", 0)):
            return end()
        if hooks("pre_llm", {"agent_name": "default", "turn_id": tid, "model": B.get("actual_model", model),
                             "cwd": ws}, self.sid, record) == "deny":
            return end()  # as the fake run-server: the turn ends without a model call
        if B.get("die_after_pre_llm"):
            os._exit(3)
        calls = [{"tool_name": c["name"], "tool_call_id": c.get("id", f"chatcmpl-tool-{i}"), "tool_input": c.get("input", {})}
                 for i, c in enumerate(B.get("tool_calls", []))]
        reply = B.get("reply", "" if calls else f"OK {prompt[-60:]!r}")
        gap = B.get("gap", 0.0)
        # The reasoning, then the answer, as Vibe publishes them.
        reasoning = B.get("reasoning", ["Je ", "réfléchis ", "à la question."])
        if reasoning:
            rid = f"r{next(ids)}"
            entry("reasoning", rid, text="", summary=None, outcome=None)
            for fragment in reasoning:
                if pause(gap):
                    return end()
                append(rid, "/text", fragment)
                record["shown"]["reasoning"] += fragment
            if B.get("discard_reasoning"):
                self.notify("history/entryUpdated", {"sessionId": self.sid, "entryId": rid, "patch": [
                    {"op": "replace", "path": "/outcome", "value": {"type": "discarded", "cause": "retry"}}]})
        if B.get("error_after_reasoning"):
            status, error = "failed", {"code": "upstream_error", "message": "provider went away"}
            return end()
        streamed = B.get("streamed", reply)
        if streamed:
            mid = f"m{next(ids)}"
            parts = B.get("text_parts") or [streamed[i:i + 8] for i in range(0, len(streamed), 8)]
            entry("message", mid, role="assistant", content=[{"type": "text", "text": ""}])
            for n, fragment in enumerate(parts):
                if pause(gap):
                    return end()
                append(mid, "/content/0/text", fragment)
                record["shown"]["text"] += fragment
                if n == 0 and B.get("die_after_fragment"):
                    if B.get("orphan_keeps_output"):  # a child that outlives the server, holding its output
                        subprocess.Popen(["sleep", "60"], stdout=sys.stdout.fileno(), stdin=subprocess.DEVNULL)
                    os._exit(3)
                if n == 0 and B.get("error_after_fragment"):
                    status, error = "failed", {"code": "upstream_error", "message": "provider went away"}
                    return end()
        if B.get("second_answer"):
            entry("message", f"m{next(ids)}", role="assistant", content=[{"type": "text", "text": "encore"}])
            if pause(2):
                return end()
        if pause(B.get("sleep_after_text", 0)):
            return end()
        usage = {"input_tokens": 5800, "output_tokens": 120, "cached_input_tokens": 5400, "total_tokens": 5920}
        hooks("post_llm", {"agent_name": "default", "turn_id": tid, "response_text": reply, "tool_calls": calls,
                           "finish_reason": "tool_call" if calls else "stop", "usage": usage, "cwd": ws},
              self.sid, record)
        if calls:
            replies = [rpc(sock, "tools/call", {"callbackId": "cb", "name": f"hermes.{c['tool_name']}",
                                                "input": c["tool_input"], "toolCallId": c["tool_call_id"]})
                       for c in calls[:1]]
            record["tools_called"] = len(replies)
            aborts = [r["error"]["message"] for r in replies if (r.get("error") or {}).get("code") == -32002]
            if aborts:
                self.notify("agentSocket/aborted", {"sessionId": self.sid, "message": aborts[0]})
        return end()


def main() -> None:
    for line in sys.stdin:
        frame = json.loads(line)
        cid, message = frame["channelId"], frame.get("message")
        with state_lock:
            channel = channels.get(cid)
            if channel is None and message is not None:
                channel = channels[cid] = Channel(cid, frame.get("open"))
                with (STATE / "as-peak.json").open("w") as fh:
                    fh.write(json.dumps({"peak": live["peak"]}))
                start = True
            else:
                start = False
        if channel is None:
            write({"channelId": cid, "message": None})
            continue
        if start:
            channel.thread.start()
        channel.inbox.put(message)
    with state_lock:  # end of input: every channel ends, its turn stopped
        open_channels = list(channels.values())
    for channel in open_channels:
        channel.inbox.put(None)
    for channel in open_channels:
        channel.thread.join(10)
    sys.exit(0)


main()
