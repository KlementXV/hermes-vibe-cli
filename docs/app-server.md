# App-server engine

The default engine: one warm `vibe-app-server` per profile, with real streaming of the reasoning and
the answer. Code: `vibe_as.py` (app-server client) and `vibe_engine.py` (shared base of the warm
engines: settings, slots, eviction, pauses, sandbox).

Enabled per profile by `<profile>/vibe-cli/run-server.json` (the name predates this engine):

```json
{"enabled": true, "engine": "app-server", "warm_seconds": 600}
```

Without an `engine` key, the file keeps its older meaning (`run-server`).

## Why not `vibe run-server`

`vibe run-server` is only a pool of `vibe-app-server --cli-plugins --multiplex` processes driven by a
Rust client that runs in `OutputFormat::Silent`: no event reaches the caller before `run/ended`. And
`vibe -p --output streaming` only emits an entry once its generation is complete. The plugin
therefore plays the Rust client itself, without the pool, so that it receives history events as they
happen. Only documented interfaces are used (`docs/reference/app-server-protocol.md`,
`docs/programmatic-mode.md` in Vibe); Vibe is not patched.

## How a request runs

- **One app-server per profile and per Hermes process**, in the warm home `home-rs` (same managed
  `config.toml`, the profile's credentials, hook `vibe_hook_rs.py`), with the filtered environment of
  `vibe -p`. It stays warm because its input stays open: no keep-alive request ever reaches the model.
- **One request = one multiplexed channel**, opened with the run id, the request's agent socket
  (Hermes tools, a sandbox that runs nothing) and the model config. Then the Rust client's exact
  sequence: `initialize`, `session/start` (`maxTurns` 1, headless, every Vibe tool off),
  `session/ready/wait`, `config/effective/read`, `turn/start`, `turn/completed`, `runtime/read`,
  `session/stop`.
- **Same checks as `vibe -p`:** one model call (hooks), model and reasoning level verified, tool calls
  taken from the `post_llm` capture (ids kept), abort at the first `tools/call`, the same
  `interpret_run`. A second assistant message stops the turn (`turn_limit`).
- **At most `max_channels_per_engine` concurrent requests** per engine (8 by default); beyond that,
  `vibe -p`.

## Streaming

- **Reasoning:** history entries of type `reasoning` (`history/entryAdded`, then `append /text`
  patches) are forwarded as `reasoning_content` deltas, separate from `content`. Hermes applies
  `show_reasoning`. Reasoning text is never logged.
- **Answer:** `message` entries (`append /content/0/text` patches) are forwarded as `content` deltas.
- **End of turn:** the reference answer (`post_llm`) must extend the text already sent; only the rest
  is emitted. Nothing is duplicated.
- The provider declares `supports_streaming = True` with `base_url: vibe://vibe-cli`: Hermes never
  streams an `acp://` route (`_should_stream` in `agent/turn_api_call.py`). With `vibe -p` and
  run-server, a streamed call gets the answer as a single block.

## Errors after partial output

Once a fragment has been shown, nothing is ever generated again or replayed through `vibe -p`.

- A discarded generation, a second assistant message, a mismatch with `post_llm`, or any error after
  the first fragment fails the call as `stream_*` (`stream_invalidated`, `stream_mismatch`, …):
  not retried, no provider fallback.
- **Answer text already shown:** the plugin ends the answer with a warning instead of raising.
  Otherwise Hermes would turn the error into `finish_reason="length"` and ask the model to "continue"
  up to 4 times. Consequence: the turn counts as a success (cron `last_status=ok`, sub-agent
  `completed`). A fix is proposed for Hermes (`ends_turn_after_partial` hint), not merged.
- **Only reasoning shown:** the error is raised; Hermes fails the turn in a single call.
- A stream counts as shown unless Hermes aggregates it itself (context compression, MoA references):
  the plugin reads `agent.auxiliary_client._aux_progress_active()`, read-only. If that read is not
  available, it falls back to "Hermes tools are declared".

## Fallback to `vibe -p`

Only when **nothing was shown** and the request **certainly never reached the model** (no `pre_llm`
hook ran): no free slot, saturated engine, engine start or protocol failure. Otherwise the call fails
as `as_lost` and is never replayed. An engine death counts as one failure, however many requests it
took down; 3 failures in a row switch the profile to `vibe -p` for 10 minutes.

## Shared warm engines

The rules are shared with the run-server engine (`vibe_engine.py`):

- each warm engine holds a pod-wide slot: a lock file held with `flock` by the engine, under
  `<Hermes root>/vibe-cli/warm-slots/`, with its state next to it (profile, last use, requests in
  flight);
- a profile always reuses its own engine; otherwise it takes a free slot; with none free, it asks the
  least recently used idle engine of another profile to stop, waits at most 8 s for its slot, then
  runs in `vibe -p` (`fallback=no_warm_slot` or `evict_timeout`);
- the engine that is asked decides, under its own lock: it never stops with a request in flight or
  reserved, nor if it served a request less than `evict_after_idle_seconds` ago (60 s, so a
  conversation running its tools between two calls keeps its engine);
- an engine stops `warm_seconds` after its last request, and an engine older than 4 h is replaced at
  its next idle moment;
- after a plugin update, a process's old module keeps its engine; engines of the same profile owned by
  another pool can therefore be evicted, under the same rules.

## Metrics

- The `run status=…` log line with `mode=as`, plus `first_reasoning_ms=` and `first_text_ms=`.
- A summary per profile, per process and per loaded copy of the plugin:
  `<profile>/vibe-cli/vibe-cli-metrics.<pid>.<tag>.json` (latencies, first tokens, statuses,
  fallbacks, tokens). Files of dead processes are cleaned up.

## Measurements (2026-12-06, GLM-5.3, max reasoning, warm engine)

| | Direct API | app-server | run-server |
|---|---|---|---|
| First reasoning | | 0.8–1.3 s | — |
| First text, long answer | 10.5 s | 2.9 s | 37 s |
| Text throughput | 1,317 chars/s | 1,365 chars/s | one block |
| Stop | | turn ended in 0.15–0.3 s | |

Benchmark: 72/72 runs, plus 18 Stop runs and their follow-up turn, no duplication; 89/89 runs on a
warm engine with 97 % cache hits. Validated interfaces: Desktop (streaming, Stop, tools), cron,
sub-agents.
