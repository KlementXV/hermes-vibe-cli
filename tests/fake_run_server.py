"""Fake ``vibe run-server``: follows the documented protocol the plugin relies on.

JSON-RPC on stdin/stdout (initialize, run/start, run/stop, ping; ``run/ended`` notifications). Each
run does what a sandboxed ``vibe -p --agent-socket`` run does in Vibe 3.2.1: handshake, the two
sandbox requests audited on the real Vibe (project probe, skills scan with the real helper bootstrap),
the managed hooks with ``cwd`` = the sandbox workspace, one model response, ``tools/call``, export,
session files in the store. App-servers: a run joins the one with the most runs that has room
(16), a new one starts cold (``cold_s``), one exits when its last run has gone.

Behaviour: ``<state dir>/fake-behaviour.json``, read at each run. Records: ``rs-calls.jsonl`` (one
line per run, pins included) and ``rs-server.jsonl`` (one line per server start: argv, env).
"""

import base64
import json
import os
import shlex
import signal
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
apps: list[dict] = []  # {"id", "runs": set()}
runs: dict[str, dict] = {}
threads: list[threading.Thread] = []
next_app = [1]


def behaviour() -> dict:
    try:
        return json.loads((STATE / "fake-behaviour.json").read_text())
    except FileNotFoundError:
        return {}


B0 = behaviour()
with (STATE / "rs-server.jsonl").open("a") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "env": dict(os.environ), "pid": os.getpid(), "cwd": os.getcwd()}) + "\n")


def send(obj) -> None:
    with out_lock:
        try:
            sys.stdout.write(json.dumps(obj) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, ValueError):  # the client went away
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
        record.setdefault("hooks", []).append({"kind": kind, "rc": p.returncode, "out": p.stdout[-300:]})
        if p.returncode != 0 or (p.stdout.strip() and json.loads(p.stdout).get("decision") == "deny"):
            return "deny"
    return "allow"


def join_app(rid, B) -> tuple[dict, bool]:
    with state_lock:
        room = [a for a in apps if len(a["runs"]) < B.get("runs_per_app", 16)]
        if room:
            app = max(room, key=lambda a: len(a["runs"]))
            app["runs"].add(rid)
            cold = not app["ready"].is_set()
        else:
            app = {"id": next_app[0], "runs": {rid}, "ready": threading.Event()}
            next_app[0] += 1
            apps.append(app)
            threading.Timer(B.get("cold_s", 0.8), app["ready"].set).start()
            cold = True
    app["ready"].wait()  # a run on a booting app-server waits for its boot
    return app, cold


def leave_app(app, rid) -> None:
    with state_lock:
        app["runs"].discard(rid)
        if not app["runs"] and app in apps:
            apps.remove(app)


def run(rid: str, p: dict) -> None:
    B = behaviour()
    record = {"runId": rid, "agent": p.get("agent"), "prompt": p.get("prompt"), "config": p.get("config"),
              "maxTokens": p.get("maxTokens"), "maxTurns": p.get("maxTurns"), "timeLimit": p.get("timeLimit"),
              "enabledTools": p.get("enabledTools")}
    state = runs[rid]
    app, cold = join_app(rid, B)
    sid = str(uuid.uuid4())
    record.update(app=app["id"], cold=cold, sid=sid)
    sock, out = p["agentSocket"], Path(p["outputDir"])
    models = {m["alias"]: m for m in (p.get("config") or {}).get("models") or [] if isinstance(m, dict)}
    model = (p.get("config") or {}).get("active_model")
    steps, usage, error = 0, None, None

    def end(outcome, code, err=None):
        export = {"outcome": outcome, "steps": steps, "usage": usage, "session_id": sid,
                  "error": {"message": err, "code": None} if err else None, "vibe_version": "3.2.1",
                  "config": {"models": {a: {"thinking": m.get("thinking"),
                                            "thinking_levels": B.get("levels", ["low", "high", "max"])}
                                        for a, m in models.items()}}}
        out.mkdir(parents=True, exist_ok=True)
        if not B.get("no_export"):
            (out / "export.json").write_text(json.dumps(export))
        record.update(outcome=outcome, steps=steps, usage=usage)
        with (STATE / "rs-calls.jsonl").open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        leave_app(app, rid)
        if B.get("app_exit_after_run") and not record.get("pin"):
            with state_lock:  # the app-server goes: its other runs are lost as infrastructure failures
                for other in list(app["runs"]):
                    runs.get(other, {})["kill"] = True
        with state_lock:
            runs.pop(rid, None)
        send({"jsonrpc": "2.0", "method": "run/ended", "params": {
            "runId": rid, "outcome": outcome, "exitCode": code, "sessionId": sid,
            "error": {"message": err, "code": None} if err else None,
            "exportPath": str(out / "export.json"), "exportError": None, "exportErrorCode": None, "warnings": []}})

    if B.get("die_before_handshake"):
        os._exit(3)
    # Like Vibe: the session's files exist from the start (store named by the environment).
    (STORE / "unified" / sid / "journal").mkdir(parents=True, exist_ok=True)
    (STORE / "unified" / sid / "journal" / "0001.jsonl").write_text(json.dumps({"prompt": p.get("prompt")}))
    (STORE / "plugins" / "data" / sid / "vibe").mkdir(parents=True, exist_ok=True)
    (STORE / "plugins" / "packages" / "d3").mkdir(parents=True, exist_ok=True)
    if B.get("pin_lost") and "keepalive" in (p.get("prompt") or ""):
        record["pin"] = True
        return end("infrastructure_failure", 2, "app-server lost the run")
    try:
        init = rpc(sock, "agent/initialize", {"protocolVersion": 2, "vibeVersion": "3.2.1"})
    except (OSError, ValueError) as exc:
        return end("infrastructure_failure", 2, f"handshake failed: {exc}")
    record["pin"] = "error" in init
    if "error" in init:
        if B.get("pin_reaches_pre_llm"):  # a broken Vibe that goes on: the hook must still refuse it
            ws = str(Path(sock).parent / "work")
            record["pin_hook"] = hooks("pre_llm", {"agent_name": "default", "turn_id": "t1", "model": "x", "cwd": ws},
                                       sid, record)
            steps, usage = 1, {"input_tokens": 10, "output_tokens": 1, "cached_input_tokens": 0, "total_tokens": 11}
            return end("finished", 0)
        if init["error"].get("code") == -32002:
            return end("aborted", 4, init["error"]["message"])
        return end("infrastructure_failure", 2, "handshake refused")
    res = init.get("result") or {}
    ws, py = res.get("workspace"), res.get("python")
    record["tools"] = res.get("tools")
    if not ws or not py:
        return end("infrastructure_failure", 2, "no sandbox")
    def aborted(reply):  # documented: -32002 from any request ends the run as aborted
        return (reply.get("error") or {}).get("code") == -32002 and reply["error"]["message"]

    # Audited Vibe 3.2.1 sandbox requests.
    record["project_scan"] = rpc(sock, "sandbox/execute", {"command": PROJECT_SCAN, "cwd": ws, "timeout": 10.0})
    req = base64.urlsafe_b64encode(zlib.compress(json.dumps({"digests": ["ab" * 32], "roots": [ws]}).encode())).decode()
    cmd = shlex.join([py, "-I", "-c", B.get("bootstrap", BOOTSTRAP), "c4" * 32, "skills-scan", "--request-base64", req])
    if B.get("helper_suffix"):
        cmd += B["helper_suffix"]
    scan = rpc(sock, "sandbox/execute", {"command": cmd, "cwd": "/", "timeout": 60.0})
    record["skills_scan"] = scan
    if aborted(scan):
        return end("aborted", 4, aborted(scan))
    for extra in B.get("extra_sandbox", []):
        reply = rpc(sock, extra["method"], extra["params"])
        record.setdefault("extra", []).append(reply)
        if aborted(reply):
            return end("aborted", 4, aborted(reply))
    result = scan.get("result") or {}
    try:
        ok = result.get("exitCode") == 0 and json.loads(result.get("stdout") or "null").get("ok") is False
    except (ValueError, AttributeError):
        ok = False
    if not ok:
        return end("infrastructure_failure", 2, "sandbox failed: skills scan")
    agent = tomllib.loads((HOME / "agents" / f"{p['agent']}.toml").read_text())
    record["system"] = (HOME / "prompts" / f"{agent['system_prompt_id']}.md").read_text()
    if B.get("sleep"):
        until = time.monotonic() + B["sleep"]
        while time.monotonic() < until and not state.get("stop") and not state.get("kill"):
            time.sleep(0.05)
    if state.get("kill"):
        return end("infrastructure_failure", 2, "app-server exited")
    if state.get("stop"):
        return end("terminated", 4, "stopped")
    if hooks("pre_llm", {"agent_name": "default", "turn_id": "t1", "model": B.get("actual_model", model), "cwd": ws},
             sid, record) == "deny":
        return end("finished", 0)
    if B.get("die_after_pre_llm"):
        os._exit(3)
    steps, usage = 1, {"input_tokens": 5800, "output_tokens": 120, "cached_input_tokens": 5400, "total_tokens": 5920}
    calls = [{"tool_name": c["name"], "tool_call_id": c.get("id", f"chatcmpl-tool-{i}"), "tool_input": c.get("input", {})}
             for i, c in enumerate(B.get("tool_calls", []))]
    text = B.get("reply", "" if calls else f"OK {p.get('prompt', '')[-60:]!r}")
    hooks("post_llm", {"agent_name": "default", "turn_id": "t1", "response_text": text, "tool_calls": calls,
                       "finish_reason": "tool_call" if calls else "stop", "usage": usage, "cwd": ws}, sid, record)
    if not calls:
        return end("finished", 0)
    replies = [rpc(sock, "tools/call", {"callbackId": "cb", "name": f"hermes.{c['tool_name']}",
                                        "input": c["tool_input"], "toolCallId": c["tool_call_id"]}) for c in calls[:1]]
    aborts = [r["error"]["message"] for r in replies if (r.get("error") or {}).get("code") == -32002]
    if aborts:
        return end("aborted", 4, aborts[0])
    return end("turn_limit", 3)


def main() -> None:
    initialized = False
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    for line in sys.stdin:
        msg = json.loads(line)
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if method == "ping":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "initialize":
            initialized = True
            B = behaviour()
            if B.get("wedge_initialize"):
                continue
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "maxRuns": None, "serverInfo": {
                "name": "vibe-run-server", "version": B.get("server_version", "3.2.1")}}})
        elif not initialized:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": "not_initialized", "message": "no"}})
        elif method == "run/start":
            rid = params.get("runId")
            if behaviour().get("refuse_runs"):
                send({"jsonrpc": "2.0", "id": mid, "error": {"code": "conflict", "message": "full",
                                                             "data": {"reason": "at_capacity", "maxRuns": 1}}})
                continue
            with state_lock:
                if rid in runs:
                    send({"jsonrpc": "2.0", "id": mid, "error": {"code": "conflict", "message": "dup"}})
                    continue
                runs[rid] = {}
            t = threading.Thread(target=run, args=(rid, params), daemon=True)
            threads.append(t)
            t.start()
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "run/stop":
            with state_lock:
                state = runs.get(params.get("runId"))
                if state is not None:
                    state["stop"] = True
            send({"jsonrpc": "2.0", "id": mid, **({"result": {}} if state is not None else
                                                   {"error": {"code": "not_found", "message": "no"}})})
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": "method_not_found", "message": "no"}})
    with state_lock:  # end of input: every live run ends as terminated
        for state in runs.values():
            state["stop"] = True
    for t in threads:
        t.join(timeout=5)
    sys.exit(0)


main()
