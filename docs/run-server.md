# Run-server engine (kept for rollback)

Superseded by the [app-server engine](app-server.md), which streams. The run-server engine stays
available with `"engine": "run-server"` in `run-server.json` (or a file without an `engine` key). Code:
`vibe_rs.py`. Slot and eviction rules are shared with the app-server engine
([app-server.md](app-server.md#shared-warm-engines)).

Same run as `vibe -p` (one model call, `maxTurns` 1, same hooks, same `interpret_run` checks, same
session store and cleanup); only the process changes: one `vibe run-server` per profile and per
Hermes process, started on the first request, in the warm home `home-rs`.

- **Keeping the engine warm:** Vibe stops an app-server as soon as its last run is gone, even between
  two close requests. A "pin" run keeps it alive: its socket holds the handshake (at most 50 s, under
  Vibe's 60 s), then refuses it with the documented abort (`-32002`). The next pin starts at 35 s;
  the previous one is released as soon as the new one is attached. Pins only run within
  `warm_seconds` of the last request.
- **A pin never reaches the model:** without a successful handshake no session starts; the hook also
  refuses any run marked as a pin; `maxTokens` 1. The end of every pin is checked (no step, no token,
  no hook, no other request); otherwise run-server mode is switched off for the profile until the
  plugin reloads (`SWITCHED OFF`, logged as `ERROR`). At most 3 live pins (out of 16 slots per
  app-server); 3 failed rotations in a row stop the pins (cold engine, requests still served).
- **Fallback** to `vibe -p` only when the run certainly did not reach the model: run ended (`run/ended`,
  or server and all its processes killed) and no `pre_llm` hook. Otherwise `rs_lost`, never replayed.
- **Processes:** Vibe puts each app-server in its own process group; a forced stop kills the server's
  whole session before reaping it, so the pid cannot be reused in between. Processes of another
  profile or of the gateway live in other sessions and are never targeted (tested).
- **Crashes:** the server folder (`runs/<id>`, lock shared with run-server) holds one folder per run;
  the `vibe -p` sweep treats it as a dead run, sessions included. Per-run system prompts
  (`home-rs/prompts`, `home-rs/agents`) are deleted at the end of the run, and those of a vanished
  server when the next one starts.
- **Log:** `run-server start|stats|stop` every 5 min and at stop (runs, reuses, cold starts, pins,
  failures, fallbacks, CPU and memory of the server session, warm engines), copied to
  `<profile>/vibe-cli/run-server-metrics.json`.

Measured (2026-12-05, real Vibe): one app-server for every run up to 45 s apart; `boot` 0–2 ms
instead of ~2.1 s, `setup` ~190 ms instead of ~1 s; 10 concurrent requests served correctly by the
same app-server; server killed during the model call → `rs_lost`; gateway killed (`-9`), with or
without the server → everything cleaned up on the next request. On a real workload: an 11-call task
went from 69.5 s to 50.9 s, parallel tool calls from 29.6 s to 17.0 s, 3 concurrent conversations from
47.5 s to 24.3 s, with 99.2–99.5 % cache hits when warm. Endurance (58 min, 42 calls): stop after
10 min idle, no pin failure, 166–296 MiB.
