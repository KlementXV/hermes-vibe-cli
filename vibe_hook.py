"""Vibe hook run by the Hermes ``vibe-cli`` provider (declared ``strict`` in the managed hooks.toml).

Every payload is written to its own file in ``$HERMES_VIBE_CAPTURE``, a directory of the
request's own run directory. Decisions:

* ``pre_llm``: deny when the model Vibe is about to call is not ``$HERMES_VIBE_MODEL``.
* ``pre_tool``: deny every tool that is not one Hermes declared over the agent socket
  (``hermes.*``). Vibe's own tools are also ``permission = "never"``; this is a second guard,
  not a sandbox.
* ``post_llm``: accept. The payload carries the complete list of the response's tool calls,
  which is what the provider returns to Hermes. A deny here would make the model answer again,
  so this hook never denies.

Standard library only; any failure exits non-zero, which ``strict`` turns into a denial.
"""

import json
import os
import sys
import time


def main() -> int:
    capture = os.environ.get("HERMES_VIBE_CAPTURE", "")
    if not capture:
        print("HERMES_VIBE_CAPTURE is not set", file=sys.stderr)
        return 1
    payload = json.loads(sys.stdin.read())
    # One file per hook call, created exclusively: concurrent hooks never interleave.
    event = "".join(c for c in str(payload.get("hook_event_name")) if c.isalnum() or c == "_")[:32]
    name = f"{time.monotonic_ns():020d}-{os.getpid()}-{event}.json"
    fd = os.open(os.path.join(capture, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False))
    event = payload.get("hook_event_name")
    if event == "pre_llm":
        expected = os.environ.get("HERMES_VIBE_MODEL", "")
        if not expected or payload.get("model") != expected:
            print(json.dumps({"decision": "deny",
                              "reason": f"Hermes asked for model {expected!r}, not {payload.get('model')!r}."}))
    elif event == "pre_tool":
        if not str(payload.get("tool_name") or "").startswith("hermes."):
            print(json.dumps({"decision": "deny", "reason": "Only the Hermes tools are available."}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
