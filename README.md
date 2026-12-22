# hermes-vibe-cli

[![tests](https://github.com/KlementXV/hermes-vibe-cli/actions/workflows/tests.yml/badge.svg)](https://github.com/KlementXV/hermes-vibe-cli/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A model provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that sends a
profile's model calls through **Mistral Vibe** (3.2.1 or a later 3.x), with **real streaming** of the reasoning and
the answer.

Hermes keeps control of everything: the agent loop, tools and approvals. Vibe makes exactly **one
model call** per request. Its native tools are blocked, and the plugin fails closed as soon as Vibe
steps outside that contract.

- Hermes ≥ 0.23.6 (tested on 0.23.6 and 1.0.0), Linux.
- Only documented Vibe interfaces: the app-server protocol, programmatic mode, hooks, `config.toml`
  and `VIBE_<KEY>` variables. No patch, no import of Vibe internals.
- Can use the global Mistral API or the **EU endpoint** `api.eu.mistral.ai` ([EU endpoint](#eu-endpoint)).

> [!NOTE]
> Depending on the key, calls are billed to the Vibe subscription or to the API. The plugin cannot
> guarantee which: check it in the Mistral console.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [EU endpoint](#eu-endpoint)
- [Recommended profile configuration](#recommended-profile-configuration)
- [Security](#security)
- [Disclosure](#disclosure)
- [Settings](#settings)
- [Observability](#observability)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)

## How it works

```mermaid
flowchart TD
    H["<b>Hermes Agent</b><br/>agent loop · tools · approvals"]
    P["<b>vibe-cli provider</b><br/>streaming · Hermes tools declared · isolation · fail closed"]
    AS["<b>vibe-app-server</b><br/>warm, one per profile<br/>shared pool, LRU eviction"]
    VP["<b>vibe -p</b><br/>cold fallback<br/>one process per call"]
    API["<b>Mistral API</b><br/>api.eu.mistral.ai (EU) or api.mistral.ai (global)"]
    O["Other providers<br/>not through Vibe"]

    H -- "model call" --> P
    P -- "default" --> AS
    P -. "no warm engine, pool full<br/>or failure before the model call" .-> VP
    AS --> API
    VP --> API
    P -- "text and tool calls<br/>(run by Hermes)" --> H
    H -. "fallback_providers, vision,<br/>titles (profile config)" .-> O
```

One Hermes model call is one Vibe turn with a single model call:

```
Hermes ── chat.completions.create(model, messages, tools, reasoning_effort, stream)
   │
   ▼
VibeCLIClient
   1. checks the profile, the Vibe home and the managed files (byte for byte)
   2. creates a private run folder (700) and an agent socket (600) that declares the Hermes tools
   3. picks the engine:
        app-server  multiplexed channel on the profile's warm vibe-app-server   ← default
        run-server  warm vibe run-server (no streaming, kept for rollback)
        vibe -p     one process per call (no warm engine, or fallback)
   4. Vibe makes ONE model call
        pre_llm    → checks the model and the reasoning level
        app-server → reasoning and text streamed as they come (reasoning_content / content)
        post_llm   → reference capture: text, tool calls (ids), finish reason
        pre_tool   → refuses any tool outside hermes.*
        tools/call → the socket answers -32002: turn stopped, nothing is run
   5. fail-closed checks, then an OpenAI-style response (content, tool_calls, usage)
   6. cleanup of the run and of Vibe's session log
```

The full history is sent on every call as a tagged transcript (`<message>`, `<tool_call>`,
`<tool_result>`, escaped). It stays in Mistral's prompt cache, at about 99 % on a warm engine. The
Hermes system prompt replaces Vibe's, preceded by a fixed instruction about tools.

### Engines

| Engine | Streaming | First text (long answer) | Details |
|---|---|---|---|
| **app-server** | reasoning + answer | ~2.9 s (direct API: 10.5 s) | [docs/app-server.md](docs/app-server.md) |
| run-server | one final block | ~37 s | [docs/run-server.md](docs/run-server.md) |
| `vibe -p` | one final block | + ~2.5 s of startup per call | [docs/operations.md](docs/operations.md) |

Measured with GLM-5.3 at max reasoning. The fallback to `vibe -p` only happens when nothing was
shown yet and the request certainly did not reach the model. An error after a streamed fragment is
never replayed.

## Installation

### 1. Install Vibe

Install Vibe in its own environment, next to Hermes: 3.2.1 or a later 3.x (tested up to 3.2.4). The
warm engines check for `vibe-app-server` (3.2.1 or a later 3.x) and fall back to `vibe -p` otherwise. For example, in
a Hermes image:

```dockerfile
ARG MISTRAL_VIBE=3.2.4
RUN UV_TOOL_DIR=/opt/vibe/tools UV_TOOL_BIN_DIR=/opt/vibe/bin UV_PYTHON_DOWNLOADS=never \
    uv tool install --no-cache --compile-bytecode --python /usr/bin/python3.13 "mistral-vibe==${MISTRAL_VIBE}" \
 && chmod -R a+rX,go-w /opt/vibe
```

This provides `/opt/vibe/bin/vibe` and `/opt/vibe/bin/vibe-app-server`. For another path, set
`HERMES_VIBE_CLI_COMMAND` (`vibe-app-server` is looked up next to it).

### 2. Install the plugin in the profile

Copy the plugin files into the profile's `plugins/vibe-cli/` folder. `<profile>` is the profile's
home: `$HERMES_HOME` for the default profile, `$HERMES_HOME/profiles/<name>` for the others.

```sh
P=<profile>
mkdir -p "$P/plugins/vibe-cli"
cp __init__.py plugin.yaml vibe_catalog.py vibe_usage.py vibe_cli.py vibe_engine.py vibe_as.py vibe_rs.py vibe_hook.py vibe_hook_rs.py \
   "$P/plugins/vibe-cli/"
```

Hermes reloads the plugin when its files change. To update, replace the files one by one (copy to
`.new`, then `mv`) and keep a copy of the previous folder.

### 3. The Mistral key

The plugin reads its key from Hermes, as `MISTRAL_VIBE_API_KEY` (declared in `requires_env`). Set it
like any other Hermes secret, for example:

```sh
hermes plugins config vibe-cli      # or: Desktop → Settings → Plugins → vibe-cli
```

Hermes stores it in the profile's `.env` (or a configured secret source) and the plugin reads it with
`agent.secret_scope.get_secret`, which honours the active profile. The plugin hands it to Vibe as
`MISTRAL_API_KEY`, in the environment of the Vibe process only, and never writes it to disk. Hermes'
own `MISTRAL_API_KEY`, if any, is never passed to Vibe.

A Vibe subscription key and a Mistral API key both work. A new key applies to the next request: warm
engines started with the old one finish their requests and are replaced.

### 4. Profile configuration

```yaml
model:
  provider: vibe-cli
  base_url: vibe://vibe-cli   # not acp://: Hermes never streams an acp:// route
  default: zai-glm-5-3        # a Vibe model alias, required
  show_reasoning: true        # show the streamed reasoning (optional)
plugins:
  enabled: [vibe-cli]
```

The model picker is filled from Mistral's model catalogue for your key (`GET /v1/model-catalog`, the list
Vibe itself reads), so new models appear without a plugin update; `hermes model --refresh` or
`/model --refresh` reloads it at once.

`model.default` is an alias from the Vibe catalogue, for example `zai-glm-5-3`, `zai-glm-5-3-flash`,
`mistral-large-4-0` or `deepseek-v4-1-flash-1017`. Vibe's own default model is never used.

### 5. Enable the warm engine

Without this file, each call starts `vibe -p`: about 2.5 s of startup and no streaming. To enable the
app-server, create `<profile>/vibe-cli/run-server.json`:

```json
{"enabled": true, "engine": "app-server", "warm_seconds": 600}
```

The file is read again every 10 s; removing it stops the engine. `warm_seconds` (60 to 3600) is how
long the engine stays warm after the last request.

The number of warm engines is capped across all profiles sharing the Hermes root, in
`$HERMES_HOME/vibe-cli/warm-engines.json` (optional):

```json
{"max_warm_engines": 3, "evict_after_idle_seconds": 60, "max_channels_per_engine": 8}
```

When no engine is available, the call goes through `vibe -p`. Raise `max_warm_engines` if more
profiles are active at the same time and memory allows (about 200 to 600 MiB per engine).

### 6. Check

Send a message to the profile, then read its log (`<profile>/logs/agent.log`):

```
Mistral Vibe CLI run status=ok reason=- model=zai-glm-5-3 … mode=as engine=warm … first_text_ms=…
```

- `status=ok` and `mode=as`: the call went through the app-server.
- `first_text_ms`: the delay before the first streamed text.
- `mode=p`: the call went through `vibe -p`; `fallback=<reason>` gives the cause.

## EU endpoint

By default Vibe calls `https://api.mistral.ai/v1`, the global endpoint, which does not guarantee that
data stays in the EU. Mistral also offers the European endpoint `https://api.eu.mistral.ai/v1`,
which Vibe knows.

Set `MISTRAL_VIBE_API_BASE` in the profile's `.env`:

```sh
MISTRAL_VIBE_API_BASE=https://api.eu.mistral.ai/v1
```

The plugin passes it to Vibe as a `VIBE_PROVIDERS` override of the `mistral` provider (Vibe merges
that list by name), without changing Vibe. Only `https://<host>.mistral.ai/v1` is accepted.

- It applies to `vibe -p` and to the warm engines. Warm engines started with the old endpoint are
  replaced at the next request.
- To go back to the global endpoint, remove the line. The same key works on both endpoints.

To check which endpoint is used, look at Vibe's catalogue cache after a call; it is keyed by the API
URL (`home-rs` is the warm engines' home, `home` the one of `vibe -p`):

```sh
grep -o 'https://api[a-z.]*mistral.ai/v1' "$P/vibe-cli/home-rs/model_catalog_cache.json" | sort -u
# expected: https://api.eu.mistral.ai/v1
```

`MISTRAL_VIBE_API_BASE` only applies to calls that go through Vibe. The profile's other calls (fallback
provider, vision, titles…) use their own `base_url`.

## Recommended profile configuration

```yaml
model:
  provider: vibe-cli
  base_url: vibe://vibe-cli
  default: zai-glm-5-3-flash
  reasoning_effort: high            # ultra = max reasoning, much slower

fallback_providers:                 # when Vibe fails: the Mistral API directly, without Vibe
  - provider: custom
    model: deepseek-v4-1-flash-1017
    base_url: https://api.eu.mistral.ai/v1
    key_env: MISTRAL_API_KEY        # read from the Hermes profile .env

auxiliary:
  vision:                           # the plugin sends no images
    provider: custom
    model: zai-glm-5-3-flash
    base_url: https://api.eu.mistral.ai/v1
    api_key: ${MISTRAL_API_KEY}
  title_generation:                 # a small model outside Vibe
    provider: custom
    model: <small model>
    base_url: <OpenAI-compatible endpoint>
    api_key: ${TITLE_API_KEY}
  # other auxiliary tasks: provider vibe-cli
```

Why:

- **Vision outside Vibe:** the plugin replaces images with `[image omitted: …]`.
- **Titles outside Vibe:** small models without reasoning sometimes call Vibe's internal tools
  (`search_tool_functions`). The plugin blocks the call and the title fails.
- **`fallback_providers`:** the error classes decide when Hermes switches
  ([Observability](#observability)).
- **Keys:** `${VAR}` and `key_env` are read from the Hermes profile `.env`. Here the fallback and
  vision use a Mistral API key (`MISTRAL_API_KEY`), separate from the Vibe key
  (`MISTRAL_VIBE_API_KEY`).

## Security

- **Vibe's native tools are blocked by several independent layers:** `permission = "never"`, an
  `ask` policy without auto-approval, tools disabled in the session config, a strict `pre_tool`
  hook, a single model call, and fail closed (`native_tool`). Each layer was tested on its own.
- **A sandbox that runs nothing** for warm engines: only Vibe's skills scan, recognised by its exact
  shape (helper fingerprint), gets a fixed answer.
- **Process isolation:** an environment without Hermes secrets (only the Vibe key and endpoint),
  folders `700`, socket `600`, a dedicated process session, stop by SIGTERM then SIGKILL. One warm
  engine per profile: two profiles never share an engine or credentials.
- **Conversations on disk:** Vibe's session log is deleted after each run. Abandoned runs are swept
  using one `flock` lock per run. Deletions never follow links.
- **Residual risk:** Vibe runs under the same uid as Hermes. If every layer failed, a native tool
  would have the rights that the Hermes `terminal` tools already have.

Threat model and audit: [docs/security.md](docs/security.md).

## Disclosure

What the plugin does on your machine, before you install it:

- **Unofficial.** Not affiliated with or endorsed by Mistral AI. Whether calls are billed to a Vibe
  subscription or as pay-as-you-go API usage is decided by Mistral, not by the plugin.
- **Runs a separately installed program.** It starts the Mistral Vibe CLI (`vibe -p`) and, when
  enabled, keeps `vibe-app-server` processes running in the background: at most one per profile and
  Hermes process, at most `max_warm_engines` (3 by default) in total, each stopped after
  `warm_seconds` (10 min by default) without requests.
- **Network.** Vibe sends the conversation, the declared Hermes tool schemas and the tool results to
  the Mistral API (`api.mistral.ai`, or `api.eu.mistral.ai` with `MISTRAL_VIBE_API_BASE`). The plugin
  itself only reads the model catalogue and the plan usage from that same API, when Hermes asks for it ([Plan usage](#plan-usage)).
- **Credentials.** It reads one secret, `MISTRAL_VIBE_API_KEY`, through Hermes (`get_secret`), and
  passes it to the Vibe process and, for the model catalogue and plan usage, to the Mistral API only. It reads no credential file.
- **Files.** It writes under `<profile>/vibe-cli/` only: two Vibe homes with managed configuration
  files, per-request run folders and Vibe session logs (deleted after each request), small state files
  (reasoning levels, metrics) and, for warm engines, lock files under `$HERMES_HOME/vibe-cli/`.
- **No telemetry, no self-update.** It runs nothing but Vibe, never runs a tool itself, and never
  approves anything on Hermes' behalf.

## Settings

| Setting | Default | Role |
|---|---|---|
| `reasoning_effort` | `high` | Mapped to a Vibe reasoning level: `none`→`off`, `low`, `medium`, `high`, `xhigh`, `max`/`ultra`→`max`, the closest level the model offers. |
| Hermes timeout | 900 s | Time limit of a run (capped at 1 h). |
| `HERMES_VIBE_CLI_MAX_TOKENS` | 1,200,000 | Token cap of a run. |
| `HERMES_VIBE_CLI_COMMAND` | `/opt/vibe/bin/vibe` | Vibe binary. |
| `<profile>/vibe-cli/run-server.json` | absent (`vibe -p`) | Warm engine of the profile. |
| `$HERMES_HOME/vibe-cli/warm-engines.json` | `max_warm_engines` 3, `evict_after_idle_seconds` 60, `max_channels_per_engine` 8 | Shared warm-engine pool. |
| `MISTRAL_VIBE_API_KEY` | (required) | The Mistral key Vibe uses, read through Hermes. |
| `MISTRAL_VIBE_API_BASE` | absent (global endpoint) | Mistral API endpoint ([EU endpoint](#eu-endpoint)). |

Full reference, updates, rollback and Vibe upgrades: [docs/operations.md](docs/operations.md).

## Plan usage

`/usage` shows the monthly Vibe Code allowance of the profile's key:

```
Mistral Vibe plan
Provider: vibe-cli (Pro)
Vibe Code (monthly): 76% remaining (24% used) • resets in 18d 7h (…)
Spent: 61.82 of 255.00 EUR
Pay-as-you-go: off (Vibe Code pauses at 100%)
```

The plugin reads `billing/budget` and `billing/subscription` on the configured Mistral endpoint, like
Vibe's own usage gauge. It makes no model call and does not start Vibe.

- The allowance is the **organization's**: profiles whose keys belong to the same one show the same numbers.
- `/usage` gives the reason when there is nothing to show: a key without a Vibe plan, a member who may
  not see the organization's usage (403), or an endpoint without billing. `api.eu.mistral.ai` is one
  (404 on 2026-12-13); the plugin does not query the global endpoint in its place.

## Observability

Each call writes one log line, whatever the outcome:

```
Mistral Vibe CLI run status=ok|error|fallback reason=<code> model=… thinking=… outcome=… ms=…
  phases=… slow=0|1 input=… cached=… output=… tool_calls=… mode=as|rs|p engine=warm|cold|- …
  first_reasoning_ms=… first_text_ms=…
```

- `outcome=aborted` with `status=ok` is normal: the model asked for tools, and the Vibe turn was
  stopped to hand control back to Hermes.
- `slow=1` only means the call took more than 120 s, which logs it as `WARNING`.

The plugin also keeps a summary per profile and per process in
`<profile>/vibe-cli/vibe-cli-metrics.<pid>.<tag>.json`.

How errors are classified for Hermes:

| Error type | Codes | Effect |
|---|---|---|
| Contract or configuration | `config`, `socket`, `protocol`, `model_mismatch`, … | Direct switch to `fallback_providers` |
| Model or API | `native_tool`, `upstream`, `timeout`, … | Up to 3 attempts, then switch |
| Cancellation, lost engine, error after display | `cancelled`, `as_lost`, `rs_lost`, `stream_*` | No retry, no switch |

Full table: [docs/operations.md](docs/operations.md#error-classes).

## Tests

173 tests (100 in `test_vibe_cli.py`, 64 in `test_app_server.py`, 9 in `test_usage.py`) run without network, against a fake
`vibe`, a fake run-server and a fake app-server that follow the documented protocols. They import
Hermes modules, so they run with the Python environment of a Hermes checkout:

```sh
HERMES_HOME=$(mktemp -d) PYTHONPATH=/path/to/hermes-agent \
  /path/to/hermes-agent/.venv/bin/python -m unittest discover -s tests
```

Always set a throw-away `HERMES_HOME`: without it, a test that starts threads would write into the
real Hermes state.

The [`tests`](.github/workflows/tests.yml) workflow runs the suite on every push and pull request,
against upstream Hermes v0.23.6 and v1.0.0 (pinned by commit), with the dependencies of their `uv.lock`.

## Repository layout

| File | Role |
|---|---|
| `__init__.py` | Provider profile (`ProviderProfile`, `supports_streaming`) and registration. |
| `vibe_cli.py` | Client: OpenAI facade, history rendering, agent socket, `vibe -p`, engine choice, checks, error classes, cleanup, logs. |
| `vibe_as.py` | App-server engine: multiplexed protocol client, streaming, fallback. |
| `vibe_engine.py` | Warm-engine base: settings, shared slots, LRU eviction, pauses, sandbox. |
| `vibe_rs.py` | Run-server engine (rollback only). |
| `vibe_usage.py` | Plan usage for `/usage`. |
| `vibe_catalog.py` | Live model discovery: ids, context windows, reasoning levels. |
| `vibe_hook.py`, `vibe_hook_rs.py` | Vibe hooks (standard library only), for the `vibe -p` home and the warm home. |
| `plugin.yaml` | Hermes manifest. |
| `tests/` | Tests, fake Vibe, fake run-server, fake app-server, reference copy of the Vibe helper bootstrap. |
| `docs/` | [app-server](docs/app-server.md), [security](docs/security.md), [operations](docs/operations.md), [run-server](docs/run-server.md). |

## Known limitations

- **Error after answer text was shown:** the plugin ends the answer with a warning; otherwise Hermes
  would "continue" the answer up to 4 times. The turn then counts as a success for a cron job or a
  sub-agent. Fixing this needs a change in Hermes (a hint that ends the turn after partial output).
- **One Hermes internal is read:** `agent.auxiliary_client._aux_progress_active()`, to tell whether a
  stream is shown to the user.
- **Invented native tools:** small models sometimes call an internal Vibe tool (`file_system.bash`,
  `search_tool_functions`). The plugin blocks it (`native_tool`) and runs nothing, but the request
  fails and Hermes retries.
- **Text only:** images are replaced by a note; route vision to another provider.
- **Vibe 3.2.1 and later 3.x only:** other versions are refused. Contract tests check each release
  ([docs/operations.md](docs/operations.md#upgrading-vibe)); if the sandbox helper changes, warm engines
  fall back to `vibe -p`.

## License

[MIT](LICENSE).
