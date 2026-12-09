"""Vibe hook of the Hermes ``vibe-cli`` provider in run-server mode (``strict`` in the managed hooks.toml
of the profile's ``home-rs``).

The runs of one ``vibe run-server`` share its environment, so the run is found from the payload's
``cwd``: the sandbox workspace the provider gave the run, ``<server dir>/<run id>/work``, where the
server directory is ``$HERMES_VIBE_RS_DIR``. Anything else is refused: a ``cwd`` outside that
directory, a run without ``model.txt``, a keepalive run (``pin`` marker: it must never reach a model).

Every payload is written to ``<run>/captures`` (one file per call, created exclusively). Decisions,
as in ``vibe_hook.py``:

* ``pre_llm``: deny when the model is not the one in ``<run>/model.txt``, or for a keepalive run.
* ``pre_tool``: deny every tool that is not one Hermes declared (``hermes.*``).
* ``post_llm``: accept (the payload carries the response the provider returns to Hermes).

Standard library only; any failure exits non-zero, which ``strict`` turns into a denial.
"""

import json
import os
import re
import sys
import time

RUN_NAME = re.compile(r"[0-9a-f]{12}")


def main() -> int:
    server = os.path.realpath(os.environ.get("HERMES_VIBE_RS_DIR", "") or "/nonexistent")
    payload = json.loads(sys.stdin.read())
    work = os.path.realpath(str(payload.get("cwd") or "/nonexistent"))
    run = os.path.dirname(work)
    if (os.path.basename(work) != "work" or os.path.dirname(run) != server
            or not RUN_NAME.fullmatch(os.path.basename(run)) or not os.path.isdir(server)):
        print("hook: cwd is not the workspace of a Hermes run", file=sys.stderr)
        return 1
    if os.path.lexists(os.path.join(run, "pin")):
        print("hook: keepalive runs never reach a model", file=sys.stderr)
        return 1
    with open(os.path.join(run, "model.txt"), encoding="utf-8") as fh:
        expected = fh.read().strip()
    event = "".join(c for c in str(payload.get("hook_event_name")) if c.isalnum() or c == "_")[:32]
    name = f"{time.monotonic_ns():020d}-{os.getpid()}-{event}.json"
    fd = os.open(os.path.join(run, "captures", name), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False))
    event = payload.get("hook_event_name")
    if event == "pre_llm":
        if not expected or payload.get("model") != expected:
            print(json.dumps({"decision": "deny",
                              "reason": f"Hermes asked for model {expected!r}, not {payload.get('model')!r}."}))
    elif event == "pre_tool":
        if not str(payload.get("tool_name") or "").startswith("hermes."):
            print(json.dumps({"decision": "deny", "reason": "Only the Hermes tools are available."}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
