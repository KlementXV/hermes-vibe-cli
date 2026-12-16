# Operations

Logs, error classes, settings, updates, rollback, tests and Vibe upgrades.

Paths below use the Hermes layout: `<profile>` is the profile's home (`$HERMES_HOME` for the default
profile, `$HERMES_HOME/profiles/<name>` for the others), and the Hermes root is the default profile's
home (`/opt/data` in the official container).

## Log line

Each call writes one line to the profile's log (`INFO` when it succeeds, `WARNING` otherwise), whatever
the outcome, errors, cancellations and timeouts included:

```
Mistral Vibe CLI run status=ok|error|fallback reason=<code> model=… thinking=… outcome=… exit=… steps=… ms=…
  phases=prep:…,spawn:…,boot:…,setup:…,llm:…,abort:…,exit:…,read:… slow=0|1 run_id=… time_limit=…
  input=… cached=… output=… tools_declared=… tool_calls=… prompt_chars=…
  mode=p|as|rs engine=warm|cold|- srv=… fallback=<reason>|- sandbox=… [stderr="…"]
  [first_reasoning_ms=… first_text_ms=…]
```

- `mode=as`: app-server engine, streamed. `first_reasoning_ms` and `first_text_ms` give the delay
  before the first reasoning and answer fragments.
- `mode=rs`: run-server engine (`engine=warm` when the handshake came in under 0.5 s, i.e. on an
  app-server that was already running; `cold` otherwise).
- `mode=p`: `vibe -p`. `fallback=<reason>` says why a warm engine was not used.
- `status=fallback`: a warm engine failed before any model call; the request was re-run at once with
  `vibe -p`, on a second line.
- `outcome=aborted` with `status=ok` is normal: the model asked for tools, and the Vibe turn was
  stopped to hand control back to Hermes.
- `sandbox` lists the sandbox requests received (`project-scan`, `skills-scan`).
- Tokens (`input`, `cached`, `output`) come from Vibe's own accounting.

`phases` gives the duration of each step in ms, from the previous mark:

| Phase | From → to | What it measures |
|---|---|---|
| `prep` | start → files ready | profile, home, run folder, socket |
| `spawn` | → process started | `fork`/`exec` |
| `boot` | → socket handshake | Vibe startup (Rust launcher + Python app-server) |
| `setup` | → `pre_llm` hook | configuration, model catalogue, built-in plugins |
| `llm` | → `post_llm` hook | the model call: upstream wait, stream, Vibe's internal retries |
| `abort` | → `tools/call` on the socket | stopping the run after a tool call |
| `exit` | → process end | export written, Vibe stopped |
| `read` | → response ready | export and captures read |

A run longer than 120 s (`SLOW_RUN_S`) is logged as `WARNING` with `slow=1`. Errors are `WARNING`
too, and the line then carries the tail of Vibe's stderr (redacted; warnings only, never the
conversation). `run_id` is the name of the run folder.

## Error classes

| `reason` | Meaning | What Hermes does |
|---|---|---|
| `config` | missing or invalid key or endpoint, managed files, profile, token budget | no retry, switch to `fallback_providers` |
| `socket`, `no_export`, `protocol`, `model_mismatch`, `thinking_mismatch` | Vibe broke the contract | no retry, switch to `fallback_providers` |
| `cancelled` | the user cancelled | no retry, no switch |
| `as_lost`, `rs_lost` | warm engine died or hung after the `pre_llm` hook: the request may have reached the model | no retry, no switch (no double generation) |
| `stream_*` | error after a first fragment was shown (app-server); if answer text was shown, it ends with a warning instead | no retry, no switch, never replayed |
| `native_tool`, `extra_call`, `upstream` (API error), `timeout`, `budget`, `refusal`, `outcome` | model or API behaviour | Hermes' normal path: up to 3 attempts, then switch |

A switch to the fallback provider shows in the logs (`API call failed … error_type=VibeCLIError …`,
then `Fallback to <provider>/<model>`) and in Hermes' `state.db` (`sessions.billing_provider`,
`session_model_usage`).

## Settings

| Setting | Default | Role |
|---|---|---|
| `model.provider` | `vibe-cli` | In the profile's `config.yaml`, with `base_url: vibe://vibe-cli` and `plugins.enabled: [vibe-cli]`. |
| `model.default` | (required) | Vibe alias (`zai-glm-5-3`, `mistral-large-4-0`, …). Vibe's own default model is never used. |
| `reasoning_effort` | `high` | `none`→`off`, `low`, `medium`, `high`, `xhigh`, `max`/`ultra`→`max`; the closest level at or below among the model's levels (read from each run and kept in `<profile>/vibe-cli/thinking-levels.json`). |
| Hermes timeout | 900 s | Becomes Vibe's time limit (capped at 1 h); SIGTERM at limit + 45 s, SIGKILL by + 75 s. |
| `MISTRAL_VIBE_API_KEY` | (required) | The Mistral key Vibe uses, read with `get_secret` and passed to Vibe as `MISTRAL_API_KEY`. |
| `MISTRAL_VIBE_API_BASE` | absent | Mistral endpoint, `https://<host>.mistral.ai/v1` only (for the EU: `https://api.eu.mistral.ai/v1`); passed to Vibe as `VIBE_PROVIDERS`. |
| `HERMES_VIBE_CLI_MAX_TOKENS` | 1,200,000 | Token cap of one run (positive integer). |
| `HERMES_VIBE_CLI_COMMAND` | `/opt/vibe/bin/vibe` | Vibe binary; `vibe-app-server` is looked up next to it. |
| `<profile>/vibe-cli/run-server.json` | absent (`vibe -p`) | `{"enabled": true, "engine": "app-server", "warm_seconds": 600}`. `engine`: `app-server` or `run-server` (the default when the key is missing). `warm_seconds`: 60 to 3600. Read again every 10 s: removing it stops the engine. An invalid file means `vibe -p`, with a warning. |
| `<Hermes root>/vibe-cli/warm-engines.json` | `max_warm_engines` 3, `evict_after_idle_seconds` 60, `max_channels_per_engine` 8 | For every profile and process sharing the Hermes root: maximum warm engines (0 to 32), idle time before an engine can be evicted for another profile (0 to 3600 s), concurrent requests per app-server (1 to 16). For the default profile, `<Hermes root>/vibe-cli/run-server.json` is its own activation file, not this one. |

## Upgrading from 0.4

0.5.0 reads the Vibe key through Hermes instead of `<profile>/vibe-cli/credentials.env`:

1. Put the key in the profile's Hermes secrets as `MISTRAL_VIBE_API_KEY` (`hermes plugins config
   vibe-cli`, or the profile's `.env`). If `credentials.env` held a `VIBE_PROVIDERS` line for the EU
   endpoint, set `MISTRAL_VIBE_API_BASE=https://api.eu.mistral.ai/v1` instead.
2. Update the plugin files. On its first request, the plugin removes the `.env` links that 0.4 created
   in the Vibe homes; warm engines started by 0.4 keep running until they stop.
3. Check a request (`status=ok` in the log), then delete `<profile>/vibe-cli/credentials.env` and the
   `*vibe-cli/credentials.env*` deny pattern if you had added one.

## Updating the plugin

Hermes reloads provider plugins when their files change. Replace the files one by one (copy to
`<file>.new`, then `mv`), and keep a copy of the previous folder. Agents already cached keep the old
version until they are evicted; this is safe, because the managed files do not change between
versions.

If a new version changes the managed content (`render_managed_config`, `render_managed_hooks`,
`vibe_hook.py`, `vibe_hook_rs.py`), delete the managed files of the profile's Vibe homes
(`<profile>/vibe-cli/home*/config.toml`, `hooks.toml`, `hermes_hook.py`): the plugin writes them again
on the next request. Otherwise every request is refused with `reason=config`.

## Rollback

From lightest to most complete:

1. **One profile back to `vibe -p`:** delete `<profile>/vibe-cli/run-server.json`. It is read again
   within 10 s; the engine stops once it has no request left.
2. **Every profile, without touching code:** `{"max_warm_engines": 0}` in
   `<Hermes root>/vibe-cli/warm-engines.json` (no new warm engine), then delete the
   `run-server.json` files.
3. **Back to the run-server engine:** `"engine": "run-server"` in `run-server.json`.
4. **Code:** put the previous plugin folder back.

## Tests

The tests import Hermes modules: run them with the Python environment of a Hermes install, on a copy
of the plugin, and **always** with a throw-away `HERMES_HOME`. Without it, a test that starts threads
would fall back to the real Hermes home and write into its state.

```sh
HERMES_HOME=$(mktemp -d) PYTHONPATH=/path/to/hermes-agent \
  /path/to/hermes-agent/.venv/bin/python -m unittest discover -s tests
```

The CI workflow does exactly this against upstream Hermes v0.23.6 and v1.0.0, pinned by commit.

## Releasing

1. Bump `version` in `plugin.yaml` and merge to `main`.
2. Tag that commit and push the tag:

   ```sh
   git tag -a v0.6.0 -m "vibe-cli 0.6.0" && git push origin v0.6.0
   ```

The [`release`](../.github/workflows/release.yml) workflow then runs the tests on the tagged commit,
checks that the tag matches `plugin.yaml` and is on `main`, and publishes a GitHub release with
generated notes and the `sha` / `version` pair to use in the Hermes plugin catalog entry. A tag with a
suffix (`v0.6.0-rc.1`) is published as a prerelease. An existing tag can be released from the
Actions tab (**release → Run workflow**).

## Upgrading Vibe

The plugin runs Vibe 3.2.1 and later 3.x releases. Beyond that number, what it relies on is checked on every
run and fails closed (protocol versions, the sandbox helper's fingerprint, strict hooks, no native tool).
An accepted version missing from `TESTED_VIBE` (`vibe_cli.py`) logs one warning per process. Versions
before 3.2.1, 4.x, pre-releases and the ones listed in `BROKEN_VIBE` are refused before the model is
called (`reason=config`).

**Contract tests** (`tests/contract`) run the plugin with a real Vibe against a local fake Mistral API: text,
tool calls, streaming, Stop, warm engine, native tools that must never run (also with the `never` list
emptied, as a tool added by a new release would be), nothing left on disk, no unknown request. They
need no key:

```sh
V=3.2.4; UV_TOOL_DIR=/tmp/vibe-$V/tools UV_TOOL_BIN_DIR=/tmp/vibe-$V/bin uv tool install mistral-vibe==$V
VIBE_CONTRACT_BIN=/tmp/vibe-$V/bin/vibe HERMES_HOME=$(mktemp -d) PYTHONPATH=/path/to/hermes-agent \
  /path/to/hermes-agent/.venv/bin/python -m unittest discover -s tests/contract -v
```

The [`vibe-compat`](../.github/workflows/vibe-compat.yml) workflow runs them on the latest Vibe release,
on every pull request and on demand, and opens an issue when a run started on demand fails. An external cron
starts it every night, as GitHub's own `schedule` can run hours late. When they pass, install that version when you want to, and
add it to `TESTED_VIBE` with the next plugin release.

They do not cover the real API (model catalogue, billing, prompt cache, latency): after changing the
installed Vibe, send one real request with a tool.

When the contract tests fail:

1. **Read Vibe's changes** on what the plugin relies on:
   - `docs/programmatic-mode.md`: `-p`, `--agent-socket` (experimental) and its protocol
     (`protocolVersion` 2, `-32002`), the `export.json` content, outcomes and exit codes;
   - `docs/reference/app-server-protocol.md`: the multiplexed channel and the session/turn methods;
   - the hooks (`pre_llm`, `post_llm`, `pre_tool`, `strict`);
   - the keys of the managed `config.toml`, and `VIBE_SESSION_LOGGING__*`.
2. **Run both test suites**, then fix the plugin, or list the version in `BROKEN_VIBE`.
3. **Audit the sandbox helper**: record every sandbox request of a real warm run (with a sandbox that
   runs nothing), then update `HELPER_BOOTSTRAP_SHA256` and `PROJECT_SCAN`. With a
   different helper, the skills scan is refused and every request falls back to `vibe -p`
   (`fallback=socket`).
4. **Real checks** with a profile that has credentials:
   - plain text; one Hermes tool; two tools in parallel; a long history;
   - streaming and Stop on the app-server;
   - the native tools probe (`never` permissions alone, then the `ask` policy alone: no side effect
     expected);
   - the list of native tools: any new internal tool must be covered by a `never` permission and
     named in `VIBE_TOOLS` and `TOOL_POLICY`.
5. **If the managed content changed**, reset the managed files as described above.
6. **Roll out**, then watch for `status=error` lines and fallback switches. To roll back, go back to
   the previous Vibe version: the plugin and the profiles' state do not depend on it.
