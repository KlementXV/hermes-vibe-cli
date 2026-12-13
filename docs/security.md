# Security

Threat model, isolation and audit results (Vibe 3.2.1, audited 2026-12-04, warm engines 2026-12-05).

The plugin runs a third-party agent (Vibe) whose engine always offers its own tools to the model.
The goal is that Vibe never runs anything: Hermes alone runs tools, under its own approvals.

## Vibe's native tools: independent layers, each tested alone

Vibe's built-in tools (`file_system.*`, `process.*`, `skill.*`, `agents.*`, `self.*`,
`search_tool_functions`) are always shown to the model: no documented option removes them. They are
blocked by several layers, any two of which are enough on their own:

1. **`permission = "never"`** for every tool in the managed `config.toml`. Tested alone, even with
   `--auto-approve` forced: bash, `write_file` and `read_file` refused, no side effect.
2. **`ask` approval policy and `enable_auto_approve = false`.** In programmatic mode, any call that
   needs approval is refused. Tested alone, without the `never` permissions: refused as well,
   including read-only calls such as `cat` and `read_file`.
3. **Tools disabled in the session config** (app-server engine: `session/start` with every Vibe tool
   off).
4. **`pre_tool` hook (`strict`).** It refuses everything outside `hermes.*`. If the hook itself fails,
   the call is refused.
5. **One model call per turn.** Even a tool that did run could not send its result back to the model.
6. **Fail closed.** A response that contains a native tool raises `reason=native_tool`; Hermes then
   retries or falls back.
7. **A fixed instruction at the top of the system prompt.** It lowers how often the model tries:
   without it, the model picked a native tool 5 times out of 6; with it, 0 out of 10. A confusion
   between `tool_search` (Hermes) and `search_tool_functions` (Vibe) was fixed by naming the latter
   explicitly. With no Hermes tools declared, a text-only instruction is used instead.

## A sandbox that runs nothing (warm engines)

The app-server and run-server engines require a sandbox. The plugin's sandbox never executes:

- `sandbox/readFile` always answers "no file", without touching the disk;
- Vibe's `.vibe/*` project probe gets exit code 126;
- any unknown command gets the documented abort (`-32002`): the run stops there, before the model;
- only the skills scan, recognised by its exact shape, gets a fixed "no skills" answer: declared
  interpreter, SHA-256 of the Vibe 3.2.1 helper bootstrap (`b8bd1a47…`, reference copy in
  `tests/vibe_helper_bootstrap.txt`), operation `skills-scan`, a bounded decompressed base64 request
  whose roots are the run's workspace, canonical command line.

A different helper (new Vibe version) is refused, and every request falls back to `vibe -p`.

## Process isolation

- **In place:**
  - allow-listed environment, with no Hermes secret: only the Vibe key (and endpoint) reach Vibe;
  - an empty, private working directory per run;
  - Vibe homes and run folders `700`, sockets `600`;
  - a dedicated process session; stop by SIGTERM, then SIGKILL of the whole session;
  - one warm engine per profile: two profiles never share an engine or credentials.
- **Not possible in a hardened container:** Vibe runs under the same uid as Hermes. With seccomp
  `RuntimeDefault`, no capabilities and a read-only root, user namespaces are refused (no
  bwrap/unshare sandbox). **Landlock** ABI 1 (kernel 5.15) blocks reads outside an allow-list
  correctly, but ABI 1 forbids any rename across directories, which Vibe does internally (plugin
  store, sessions, MCP cache). Working around that would mean depending on Vibe internals; not done.
- **Residual risk:** if every configuration layer failed (a Vibe bug), a native tool would act with
  the rights of the Hermes process. Those are exactly the rights the Hermes `terminal` and file tools
  already have: no escalation over the existing setup.
- **Going further:** a node kernel ≥ 5.19 (Landlock ABI 2, `REFER` right) would allow a small
  Landlock launcher (about 60 lines, prototyped, not shipped); or Vibe in a sidecar container with
  only its own volume.

## Unix sockets

- The socket is created inside the run folder (`700`) before `chmod 600`. The process `umask` is
  never touched: it is process-wide, and changing it caused a real concurrency bug (fixed).
- One connection carries one JSON-RPC line of at most 64 MiB, with a 30 s I/O timeout. A malformed or
  unexpected request fails the run (`reason=socket`).
- The socket declares the Hermes tools, then aborts the run at the first `tools/call`.
- A `600` socket can still be reached by processes of the same uid, such as the bots' `terminal`
  commands. The worst they can do is abort or corrupt a running request, which fails closed.

## Files and credentials

- **The Vibe key** is read through Hermes (`agent.secret_scope.get_secret("MISTRAL_VIBE_API_KEY")`,
  which honours the active profile and fails closed on a multiplexing gateway without a profile
  scope), in the request's own context, and passed to Vibe as `MISTRAL_API_KEY` in its environment.
  It is never written to disk by the plugin, and Hermes' file tools refuse to read `.env` files. A
  `.env` file in a Vibe home is refused (Vibe would load it); the link left by versions before 0.5.0
  (`.env` → `../credentials.env`) is removed.
- **Plan usage (`/usage`):** the plugin itself sends the key in two `GET` requests, to the endpoint Vibe
  uses (`https://<host>.mistral.ai/v1` only). Redirects are not followed, and neither the key nor the
  API's error text is shown or logged.
- **Key or endpoint change:** each warm engine remembers a hash of the credentials it started with
  (in memory only). A request with other credentials retires it: it finishes its requests, takes no
  new one and stops, and a new engine starts with the current credentials.
- **Managed files of the Vibe homes** (`config.toml`, `hooks.toml`, `hermes_hook.py`) are compared byte
  for byte before every launch; any difference is refused (`reason=config`). The hook is copied into
  the home because Hermes loads the plugin from a temporary copy whose path changes on every start.
- **What Vibe writes during a run:** temporary files (`TMPDIR`) live in the run folder, deleted at the
  end even on error. The session goes to the profile's store (`<profile>/vibe-cli/sessions`, `700`),
  enabled through the documented overrides `VIBE_SESSION_LOGGING__ENABLED=true` and
  `VIBE_SESSION_LOGGING__SAVE_DIR`, which take precedence over `config.toml` (verified). After every
  run, even on error, the plugin deletes `unified/<session>` (the log that holds the conversation) and
  `plugins/data/<session>`. The session id comes from `export.json` or from the hook captures, and is
  only accepted if it looks like a UUID.
- **Why a stable session store:** Vibe's system prompt ends with the path of its built-in plugins,
  which sits inside the session store. With a store per run (or session logging off, which creates a
  random temporary folder), that path changed on every call and the prompt cache stopped before the
  conversation (about 23k cached tokens, the whole history uncached). With a stable store, the
  history is cached (measured: 48,320 of 48,336 tokens).
- **Upgrades without migration:** the managed files are identical from one version to the next, so an
  older copy of the plugin still loaded (for example by a cached agent) keeps working during the
  switch. Rolling back means putting the old plugin folder back.
- **Abandoned runs and sessions** (gateway killed, pod restarted) hold the conversation. Each run
  folder carries an exclusive `flock` (`.lock`) taken before the folder gets its name (prepared as
  `.<random>`, then renamed). The descriptor is passed to Vibe, so the lock lives as long as the
  gateway **or** Vibe lives. On every request of the profile, a run whose lock nobody holds is deleted
  at once, with the sessions named by its captures or export. A locked run is never touched, even if
  old (`still locked` warning).
- **Orphan sessions** (Vibe killed before its first hook) and folders without a lock are deleted after
  2 h (`STALE_RUN_S`). A run cannot exceed 1 h 01 min 15 s (time limit capped at 1 h, plus at most
  75 s before the plugin kills Vibe), so anything older than 2 h belongs to no live run.
- **Deletion never follows links:** folders are opened level by level with `O_NOFOLLOW`, then removed
  with `shutil.rmtree(dir_fd=…)`. A symbolic link is never followed; it stays in place, with a
  warning. Vibe stores its plugin packages read-only: if a first pass fails, each directory is made
  writable through its own descriptor (`os.fwalk`, links not followed), then removed.
- **Left in the home:** Vibe's caches (model catalogue, trusted folders) and `logs/vibe.log`
  (`vibe-rs.log` for warm engines), which only holds warnings (verified: no prompt, no key).
- **Bounded logs:** Vibe 3.2.1 opens `vibe.log` with `RotatingFileHandler(maxBytes=…, backupCount=0)`,
  which never rotates. At most once a minute per profile, the plugin copies the tail of any `*.log`
  above 4 MiB to `<name>.1` (`0600`) and truncates it in place. At most 8 MiB per log. Links are not
  followed.
- **Dead app-server records:** Vibe registers each app-server in `active/app-servers` (`<id>.lock`
  held by `flock` while alive, `<id>.json` with pid, port and token). The plugin removes them only
  when the lock is free (it takes it during removal) and the pid is no longer a live Vibe process.
- **Concurrency:** writes are atomic (temporary file, then `os.replace`); each hook writes its capture
  to its own file (`O_EXCL`).
- **Error messages:** the tail of Vibe's stderr goes through Hermes' secret redaction
  (`agent.redact`).
