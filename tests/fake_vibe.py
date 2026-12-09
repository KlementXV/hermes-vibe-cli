"""Fake ``vibe -p --agent-socket``: follows the documented protocol the plugin relies on.

It parses the argv, does the agent-socket handshake, runs the managed hooks from
``$VIBE_HOME/hooks.toml`` with the documented payloads, plays one model response, calls
``tools/call`` on the socket like Vibe does for a declared tool, and writes ``export.json``.
Behaviour: ``<state dir>/fake-behaviour.json`` (state dir = $VIBE_HOME/..). Every launch is logged
to ``<state dir>/calls.jsonl`` (argv, env, cwd, prompt files, socket replies).
"""

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path

HOME = Path(os.environ["VIBE_HOME"])
STATE = HOME.parent
try:
    B = json.loads((STATE / "fake-behaviour.json").read_text())
except FileNotFoundError:
    B = {}

ap = argparse.ArgumentParser()
ap.add_argument("-p", action="store_true")
for flag in ("--prompt-file", "--system-prompt-file", "--agent-socket", "--enabled-tools", "--approval-policy",
             "--model", "--thinking", "--max-turns", "--max-tokens", "--time-limit", "--output", "--output-dir"):
    ap.add_argument(flag)
a = ap.parse_args()
prompt = Path(a.prompt_file).read_text()
system = Path(a.system_prompt_file).read_text()
log = {"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(), "prompt": prompt, "system": system}
stopped = {"sig": False}
# Like Vibe 3.2.1 with session logging on: one session per run in the store named by
# VIBE_SESSION_LOGGING__SAVE_DIR (journal with the conversation, per-session plugin data, shared packages).
SID = B.get("session_id", str(uuid.uuid4()))
STORE = Path(os.environ.get("VIBE_SESSION_LOGGING__SAVE_DIR") or (Path(os.environ["TMPDIR"]) / "throwaway"))
if B.get("write_session", True):
    (STORE / "unified" / SID / "journal").mkdir(parents=True, exist_ok=True)
    (STORE / "unified" / SID / "journal" / "0001.jsonl").write_text(json.dumps({"prompt": prompt}))
    (STORE / "plugins" / "data" / SID / "vibe").mkdir(parents=True, exist_ok=True)
    (STORE / "plugins" / "packages" / "d3").mkdir(parents=True, exist_ok=True)
log["plugin_path"] = str(STORE / "plugins" / "packages" / "d3")
# The run's lock reaches Vibe as an inherited descriptor (still held by the gateway: not lockable).
RUN = Path(os.environ["TMPDIR"]).parent
log["lock_inherited"] = any(os.path.realpath(f"/proc/self/fd/{fd}") == str(RUN / ".lock")
                            for fd in os.listdir("/proc/self/fd"))
with open(RUN / ".lock") as probe:
    try:
        fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        log["lock_free"] = True
    except BlockingIOError:
        log["lock_free"] = False
signal.signal(signal.SIGTERM, lambda *_: stopped.update(sig=True))
if B.get("app_server"):
    # Like Vibe: an app-server in its own process group, in the same session; it outlives a killpg.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], process_group=0,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with (STATE / "app-server.pids").open("a") as fh:
        fh.write(f"{child.pid}\n")
if B.get("crash"):
    os._exit(9)


def rpc(method, params):
    s = socket.socket(socket.AF_UNIX)
    s.connect(a.agent_socket)
    f = s.makefile("rw")
    f.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
    f.flush()
    reply = json.loads(f.readline())
    s.close()
    return reply


def hooks(kind, payload):
    """Run the managed hooks of ``kind`` like Vibe: JSON on stdin; strict = failure denies."""
    cfg = tomllib.loads((HOME / "hooks.toml").read_text())
    for hook in cfg.get("hooks", []):
        if hook["type"] != kind:
            continue
        body = {"session_id": SID, "parent_session_id": None, "transcript_path": str(STORE / "unified" / SID),
                "cwd": os.getcwd(),
                "hook_event_name": kind, **payload}
        p = subprocess.run(hook["command"], shell=True, input=json.dumps(body), capture_output=True, text=True,
                           env=dict(os.environ))
        if p.returncode != 0:
            return "deny"
        if p.stdout.strip() and json.loads(p.stdout).get("decision") == "deny":
            return "deny"
    return "allow"


def finish(outcome, steps, error=None, usage=None):
    if B.get("write_session", True) and not (STORE / "unified" / SID / "journal" / "0001.jsonl").exists():
        outcome, error = "infrastructure_failure", "session deleted during the run"
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    thinking = B.get("report_thinking", a.thinking)
    export = {"outcome": outcome, "steps": steps, "error": {"message": error, "code": None} if error else None,
              "usage": usage or {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "total_tokens": 0},
              "config": {"models": {a.model: {"thinking": thinking, "thinking_levels": B.get("levels", ["low", "high", "max"])}}},
              "vibe_version": "3.2.1", "session_id": SID}
    if B.get("export_without_session_id"):
        del export["session_id"]
    if not B.get("no_export"):
        (out / "export.json").write_text(json.dumps(export))
    with (STATE / "calls.jsonl").open("a") as fh:
        fh.write(json.dumps(log) + "\n")
    sys.exit({"finished": 0, "aborted": 4}.get(outcome, 3 if outcome in ("turn_limit", "length", "refusal") else 2))


if B.get("garbage_socket"):
    s = socket.socket(socket.AF_UNIX)
    s.connect(a.agent_socket)
    s.sendall(b"not json\n")
    s.close()
init = rpc("agent/initialize", {"protocolVersion": 2, "vibeVersion": "3.2.1"})
log["tools"] = init.get("result", {}).get("tools")
if B.get("sandbox_request"):
    log["sandbox_reply"] = rpc("sandbox/execute", {"command": "id", "cwd": "/", "timeout": 5})
    finish("infrastructure_failure", 0, "sandbox failed")
if B.get("sleep"):
    end = time.monotonic() + B["sleep"]
    while time.monotonic() < end and not stopped["sig"]:
        time.sleep(0.05)
    if stopped["sig"]:
        finish("terminated", 0, "SIGTERM")
    if a.time_limit and B["sleep"] > float(a.time_limit):
        finish("deadline", 0)
if B.get("outcome"):
    finish(B["outcome"], B.get("steps", 1), B.get("error"))

if B.get("pause"):
    time.sleep(B["pause"])
model = B.get("actual_model", a.model)
if hooks("pre_llm", {"agent_name": "default", "turn_id": "t1", "model": model}) == "deny":
    finish("finished", 0)
usage = {"input_tokens": 5800, "output_tokens": 120, "cached_input_tokens": 5400, "total_tokens": 5920}
calls = [{"tool_name": c["name"], "tool_call_id": c.get("id", f"chatcmpl-tool-{i}"), "tool_input": c.get("input", {})}
         for i, c in enumerate(B.get("tool_calls", []))]
text = B.get("reply", "" if calls else f"OK {a.thinking} {prompt[-60:]!r}")
hooks("post_llm", {"agent_name": "default", "turn_id": "t1", "response_text": text, "tool_calls": calls,
                   "finish_reason": "tool_call" if calls else "stop", "usage": usage})
if B.get("extra_step"):
    finish("finished", 2, usage=usage)
if not calls:
    finish(B.get("final_outcome", "finished"), 1, usage=usage)
replies = []
for call in calls:
    if hooks("pre_tool", {"tool_name": f"hermes.{call['tool_name']}", "tool_call_id": call["tool_call_id"],
                          "tool_input": call["tool_input"]}) == "deny":
        continue
    if B.get("skip_tools_call"):
        continue
    replies.append(rpc("tools/call", {"callbackId": "cb", "name": f"hermes.{call['tool_name']}",
                                      "input": call["tool_input"], "toolCallId": call["tool_call_id"]}))
log["tool_replies"] = replies
aborts = [r["error"]["message"] for r in replies if (r.get("error") or {}).get("code") == -32002]
if aborts:
    finish("aborted", 1, aborts[0], usage)
finish("turn_limit", 1, usage=usage)
