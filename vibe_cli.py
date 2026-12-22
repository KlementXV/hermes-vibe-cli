"""Hermes model provider ``vibe-cli``: Mistral Vibe (3.x, from 3.2.1) in programmatic mode (``vibe -p``).

Documented Vibe interfaces only (docs/programmatic-mode.md, hooks); Vibe is not patched. Per request:

1. one ``vibe -p`` process, ``--max-turns 1``: exactly one model call, Hermes runs the agent loop;
2. Hermes' tools are declared over the experimental ``--agent-socket`` (no sandbox), named
   ``hermes_<name>`` in namespace ``hermes`` with ``modelAccess: direct``, so the model calls them
   as native function tools;
3. the managed ``post_llm`` hook records the response: text, the complete list of tool calls (ids,
   names, JSON input), finish reason. That record is what Hermes gets back;
4. if the model called a Hermes tool, the socket answers the first ``tools/call`` with the
   documented abort (-32002), so no tool runs inside Vibe and no second model call starts;
5. ``export.json`` gives the outcome, the steps and the token usage.

Fail closed: a model other than the requested one (``pre_llm`` hook), a thinking level Vibe did not
apply, a Vibe tool in the response, more than one model call, an unexpected outcome, a changed
managed file, missing or exposed credentials, an unbound multiplexed request. No fallback inside
this plugin: Hermes' ``fallback_providers`` decide what happens next.

Isolation: one Vibe home per Hermes profile (``--model``/``--thinking`` are not saved, so
mistral-vibe#1704 does not apply) and one private run directory per request (prompt, socket,
hook capture, export), deleted afterwards. The child environment is an allowlist: no Hermes or
provider secret reaches Vibe (``MISTRAL_API_KEY`` would override the Vibe key, mistral-vibe#1055).

Prompt cache: Vibe's system prompt ends with the path of its built-in plugins, which lives in the
session store. The store is therefore one stable directory per profile (``sessions``), with session
logging on (environment overrides; ``config.toml`` is unchanged); otherwise the path changes at every
run and the cache stops before the conversation.
What Vibe stores for a run's session (journal, plugin data) is deleted when the request ends.

Cleanup after a crash: each run directory holds a lock (``flock``) taken before the directory gets
its name and shared with the Vibe child. The next request of the profile removes the directory of a
run nobody holds any more (killed gateway, restarted pod) and the sessions it names; sessions no run
names are removed only after ``STALE_RUN_S``, longer than any run. Removal never follows a symlink.

App-server mode (opt-in per profile, ``vibe_as.py``, shared warm-engine base ``vibe_engine.py``): the
same request on a warm ``vibe-app-server``, with the reasoning and the answer streamed as Vibe publishes
them; same checks, same store, same cleanup. Run-server mode (``vibe_rs.py``) is kept for rollback only.
``vibe -p`` stays the mode of every other profile, and the fallback when a warm-engine request certainly
never reached the model and nothing was shown.
"""

from __future__ import annotations

import contextlib
import fcntl
import atexit
import hashlib
import html
import importlib.util
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

logger = logging.getLogger(__name__)

PROVIDER_NAME = "vibe-cli"
LABEL = "Mistral Vibe CLI"
DEFAULT_COMMAND = "/opt/vibe/bin/vibe"
COMMAND_ENV_VAR = "HERMES_VIBE_CLI_COMMAND"
MAX_TOKENS_ENV_VAR = "HERMES_VIBE_CLI_MAX_TOKENS"
STATE_DIR_NAME = "vibe-cli"
# The Vibe key, read through Hermes (``agent.secret_scope.get_secret``: the profile's ``.env`` or another
# secret source) and passed to Vibe as ``MISTRAL_API_KEY`` in its environment, never written to disk.
API_KEY_ENV_VAR = "MISTRAL_VIBE_API_KEY"
# Optional Mistral endpoint (``https://api.eu.mistral.ai/v1`` for the EU), passed as ``VIBE_PROVIDERS``.
API_BASE_ENV_VAR = "MISTRAL_VIBE_API_BASE"
API_BASE_RE = re.compile(r"https://[a-z0-9-]+(?:\.[a-z0-9-]+)*\.mistral\.ai/v1\Z")
# Before 0.5.0 the key lived in ``<state>/credentials.env``, linked as each Vibe home's ``.env``.
LEGACY_CREDENTIALS_LINK = "../credentials.env"
LEVELS_FILE = "thinking-levels.json"
HOOK_SCRIPT = Path(__file__).with_name("vibe_hook.py")

# Vibe versions this plugin runs: the same major version, from MIN_VIBE. The number only rules out what cannot
# work; what the plugin relies on is checked on every run (protocol versions, the helper's fingerprint, strict
# hooks, no native tool) and fails closed. tests/contract runs these checks against each real Vibe release.
MIN_VIBE = (3, 2, 1)
TESTED_VIBE = ("3.2.1", "3.2.2", "3.2.3", "3.2.4")  # passed tests/contract; another accepted version logs one warning
BROKEN_VIBE: dict[str, str] = {}  # version: why it is refused
_VIBE_VERSION = re.compile(r"(\d{1,6})\.(\d{1,6})\.(\d{1,6})")
_noted_versions: set[str] = set()

TOOL_NAMESPACE = "hermes"
TOOL_PREFIX = "hermes_"
MAX_TOOL_NAME = 64
ABORT_CODE = -32002
ABORT_MESSAGE = "hermes-vibe-cli: tool calls captured for Hermes"
NO_VIBE_TOOLS = "__hermes_vibe_cli_no_tools__"
DEFAULT_TIMEOUT_S = 900.0
# Cumulative prompt+completion budget of one run (one model call). Guard rail, not a quota.
DEFAULT_MAX_TOKENS = 1_200_000
UNIX_SOCKET_MAX = 100  # Linux allows 108 bytes; keep a margin
# Longest time limit given to Vibe. The plugin stops a run at most 75 s after it (SIGTERM at +45 s,
# SIGKILL at +65 s), and Vibe stops itself at the limit when the gateway died first.
MAX_TIME_LIMIT_S = 3600
# Age after which a run directory without a lock, or a session no run claims, belongs to no live run:
# longer than any run can last, so the sweeps never remove the files of a run still in progress.
STALE_RUN_S = 2 * 3600
assert STALE_RUN_S > MAX_TIME_LIMIT_S + 75 + 600
RUN_LOCK = ".lock"  # flock held by the gateway and the Vibe child for the whole run
RUN_NAME_RE = re.compile(r"[0-9a-f]{12}")
SLOW_RUN_S = 120.0  # slower runs are logged as warnings, with the tail of Vibe's stderr
SESSIONS_DIR_NAME = "sessions"  # Vibe's session store, one per profile (see the module docstring)
SESSION_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
SESSION_SUBDIRS = (("unified",), ("plugins", "data"))  # per-session entries, named by session id
SOCKET_LINE_MAX = 64 * 1024 * 1024  # one JSON-RPC line from Vibe (tool input included)
SOCKET_IO_TIMEOUT_S = 30.0

PASSTHROUGH_ENV = (
    "LANG", "LC_ALL", "LC_CTYPE", "TZ",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
)

# Vibe 3.2.1's built-in tools, each forced to permission "never".
VIBE_TOOLS = (
    "bash", "read_file", "write_file", "edit", "run_typescript", "skill", "wait",
    "search_tool_functions", "list_dir", "web_fetch", "web_search",
)


def render_managed_config() -> str:
    """The managed ``config.toml``. Session logging stays off here; each run turns it on with the
    documented ``VIBE_SESSION_LOGGING__*`` overrides (``build_child_env``), so this file is the same
    for every version of the plugin and an update never rewrites it."""
    lines = [
        "# Managed by the Hermes vibe-cli plugin; compared before every launch. Do not edit.",
        "enable_mcp = false",
        "enable_connectors = false",
        "enable_telemetry = false",
        "enable_otel = false",
        "enable_update_checks = false",
        "enable_auto_update = false",
        "enable_subagents = false",
        "enable_background_processes = false",
        "enable_auto_approve = false",
        'default_approval_policy = "ask"',
        "include_project_context = false",
        'outside_workdir = "deny"',
        f'enabled_tools = ["{NO_VIBE_TOOLS}"]',
        "",
        "[session_logging]",
        "enabled = false",
        "generate_titles = false",
    ]
    for tool in VIBE_TOOLS:
        lines += ["", f"[tools.{tool}]", 'permission = "never"']
    return "\n".join(lines) + "\n"


HOOK_FILE = "hermes_hook.py"


def render_managed_hooks(home: Path) -> str:
    # The hook script is a managed copy inside the Vibe home: the gateway loads the plugin from a
    # temporary copy whose path changes at every start. ``python3`` is resolved through the child's
    # allowlisted PATH; the hook is standard-library only and runs isolated (-I).
    command = json.dumps(f"python3 -I {home / HOOK_FILE}")
    lines = ["# Managed by the Hermes vibe-cli plugin; compared before every launch. Do not edit."]
    for name, kind in (("hermes-model-guard", "pre_llm"), ("hermes-capture", "post_llm"),
                       ("hermes-tool-guard", "pre_tool")):
        lines += ["", "[[hooks]]", f'name = "{name}"', f'type = "{kind}"', f"command = {command}",
                  "timeout = 30", "strict = true"]
    return "\n".join(lines) + "\n"


class VibeCLIError(RuntimeError):
    """A request this provider refuses or cannot complete. Never silently degraded.

    ``reason`` is a stable code for logs and metrics (``vibe-cli reason=<code>``)."""

    def __init__(self, message: str, reason: str = "protocol"):
        super().__init__(message)
        self.reason = reason


class VibeCLIConfigError(VibeCLIError):
    """Local setup problem (credentials, managed files, profile scope): no retry fixes it."""

    def __init__(self, message: str, reason: str = "config"):
        super().__init__(message, reason)


# ── Reasoning effort → Vibe thinking level ───────────────────────────────────────────────────────

_EFFORT_TO_THINKING = {
    "none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "medium",
    "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max",
}
_THINKING_ORDER = ("off", "low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "high"
# Levels seen for this account on 2026-12-04; refreshed from every export.json.
SEED_LEVELS = {
    "zai-glm-5-3": ["low", "high", "max"],
    "mistral-large-4-0": ["low", "medium", "high"],
}


def requested_effort(reasoning_effort: Any = None, extra_body: Any = None) -> str | None:
    if isinstance(reasoning_effort, str) and reasoning_effort.strip():
        return reasoning_effort.strip().lower()
    if isinstance(extra_body, dict):
        if isinstance(extra_body.get("reasoning_effort"), str) and extra_body["reasoning_effort"].strip():
            return extra_body["reasoning_effort"].strip().lower()
        reasoning = extra_body.get("reasoning")
        if isinstance(reasoning, dict):
            if reasoning.get("enabled") is False:
                return "none"
            if isinstance(reasoning.get("effort"), str) and reasoning["effort"].strip():
                return reasoning["effort"].strip().lower()
    return None


def map_thinking(effort: str | None, offered: list[str] | None) -> str:
    """Vibe level for ``effort``: the standard level when the model's levels are unknown, else the
    exact level, else the nearest weaker offered one, else the weakest offered one."""
    key = (effort or DEFAULT_EFFORT).strip().lower()
    target = _EFFORT_TO_THINKING.get(key, _EFFORT_TO_THINKING[DEFAULT_EFFORT])
    levels = [level for level in offered or [] if isinstance(level, str) and level]
    if not levels or target in levels:
        return target
    rank = {name: index for index, name in enumerate(_THINKING_ORDER)}
    known = sorted((level for level in levels if level in rank), key=rank.__getitem__)
    weaker = [level for level in known if rank[level] < rank[target]]
    if weaker:
        return weaker[-1]
    return known[0] if known else levels[0]


# ── Profile scope, Vibe home, run directory ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class ProfileContext:
    home: Path

    @property
    def state_dir(self) -> Path:
        return self.home / STATE_DIR_NAME


def resolve_profile_context() -> ProfileContext:
    """The Hermes profile of this request. Refuses hosted scopes and unbound multiplexed requests."""
    from hermes_constants import get_hermes_home

    try:
        from hermes_scope import current_scope
    except ImportError:
        current_scope = lambda: None  # noqa: E731
    try:
        from agent.secret_scope import is_multiplex_active
    except ImportError:
        is_multiplex_active = lambda: False  # noqa: E731
    scope = current_scope()
    if scope is not None and not getattr(scope, "is_local", True):
        raise VibeCLIConfigError(f"{LABEL} refuses hosted (non-local) scopes.")
    if scope is None and is_multiplex_active():
        raise VibeCLIConfigError(f"{LABEL} refuses a multiplexed request with no bound profile scope.")
    return ProfileContext(home=Path(get_hermes_home()).expanduser().resolve())


def _write_atomic(path: Path, text: str, mode: int = 0o600) -> None:
    staged = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}")
    staged.write_text(text, encoding="utf-8")
    os.chmod(staged, mode)
    os.replace(staged, path)


def _ensure_managed(path: Path, expected: str) -> None:
    """Create ``path`` with ``expected`` on first use; refuse a launch when it was changed."""
    if not path.exists():
        _write_atomic(path, expected)
    if path.read_text(encoding="utf-8") != expected:
        raise VibeCLIConfigError(f"{LABEL}: managed file {path} was changed. Delete it to let the plugin "
                                 "recreate it.")


def vibe_version_error(version: Any) -> str | None:
    """Why this Vibe version cannot be used, or None. An accepted version that was never tested is logged
    once per process."""
    match = _VIBE_VERSION.fullmatch(version) if isinstance(version, str) else None
    minimum = ".".join(map(str, MIN_VIBE))
    if match is None:
        return f"unknown Vibe version {str(version)[:40]!r} (expected {minimum} or a later {MIN_VIBE[0]}.x release)"
    number = tuple(map(int, match.groups()))
    if number < MIN_VIBE or number[0] != MIN_VIBE[0]:
        return f"Vibe {version} is not supported (expected {minimum} or a later {MIN_VIBE[0]}.x release)"
    if version in BROKEN_VIBE:
        return f"Vibe {version} does not work with this plugin: {BROKEN_VIBE[version]}"
    if version not in TESTED_VIBE and version not in _noted_versions:
        _noted_versions.add(version)
        logger.warning("%s: Vibe %s was not tested with this version of the plugin (tested: %s).", LABEL, version,
                       ", ".join(TESTED_VIBE))
    return None


def vibe_credentials() -> dict[str, str]:
    """Vibe's credentials for the current request, from Hermes (``get_secret``, which honours the active
    profile): ``MISTRAL_API_KEY`` and, when an endpoint is set, ``VIBE_PROVIDERS``. Read in the request's
    own context, never in a background thread (a multiplexing gateway has no profile scope there)."""
    try:
        from agent.secret_scope import get_secret
    except ImportError:  # outside Hermes (never in production): the process environment
        get_secret = os.environ.get  # noqa: N806
    try:
        key = (get_secret(API_KEY_ENV_VAR) or "").strip()
        base = (get_secret(API_BASE_ENV_VAR) or "").strip()
    except Exception as exc:  # UnscopedSecretError: a request without a profile scope
        raise VibeCLIConfigError(f"{LABEL}: cannot read {API_KEY_ENV_VAR} for this profile ({exc}).") from None
    if not key:
        raise VibeCLIConfigError(f"{LABEL}: {API_KEY_ENV_VAR} is not set for this profile "
                                 f"(hermes plugins config {PROVIDER_NAME}).")
    if any(ch in key for ch in "\r\n\0"):
        raise VibeCLIConfigError(f"{LABEL}: {API_KEY_ENV_VAR} holds a line break.")
    env = {"MISTRAL_API_KEY": key}
    if base:
        if not API_BASE_RE.match(base):
            raise VibeCLIConfigError(f"{LABEL}: {API_BASE_ENV_VAR}={base!r} must look like "
                                     "https://api.eu.mistral.ai/v1.")
        env["VIBE_PROVIDERS"] = json.dumps([{
            "name": "mistral", "api_base": base, "api_key_env_var": "MISTRAL_API_KEY",
            "browser_auth_base_url": "https://console.mistral.ai",
            "browser_auth_api_base_url": "https://console.mistral.ai/api", "backend": "mistral"}],
            separators=(",", ":"))
    return env


def credentials_fingerprint(credentials: dict[str, str]) -> str:
    """Identifies a set of credentials in memory (a warm engine started with other ones is retired)."""
    return hashlib.sha256(json.dumps(credentials, sort_keys=True).encode()).hexdigest()


def ensure_vibe_home(ctx: ProfileContext, name: str = "home", hook: Path = HOOK_SCRIPT) -> Path:
    """Create (first use) and check one of the profile's Vibe homes: ``home`` (``vibe -p``) or
    ``home-rs`` (warm engines, with their own hook). Both use the profile's session store."""
    home = ctx.state_dir / name
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(home, 0o700)
    env_file = home / ".env"
    if env_file.is_symlink() and os.readlink(env_file) == LEGACY_CREDENTIALS_LINK:
        with contextlib.suppress(FileNotFoundError):  # a sibling request may have removed it first
            env_file.unlink()
    if os.path.lexists(env_file):  # Vibe would load it: credentials come from Hermes only
        raise VibeCLIConfigError(f"{LABEL}: remove {env_file}; the Vibe key is read from {API_KEY_ENV_VAR}.")
    _ensure_managed(home / "config.toml", render_managed_config())
    sessions = ctx.state_dir / SESSIONS_DIR_NAME
    sessions.mkdir(exist_ok=True, mode=0o700)
    if sessions.is_symlink() or not sessions.is_dir():
        raise VibeCLIConfigError(f"{LABEL}: {sessions} must be a directory.")
    os.chmod(sessions, 0o700)
    _ensure_managed(home / HOOK_FILE, hook.read_text(encoding="utf-8"))
    _ensure_managed(home / "hooks.toml", render_managed_hooks(home))
    return home


def new_run_dir(ctx: ProfileContext) -> tuple[Path, int]:
    """A private directory for one request: prompt, socket, hook captures, Vibe's temporary files,
    export, and the empty working directory. Removed when the request ends.

    Returns the directory and the descriptor of its lock (``.lock``, exclusive ``flock``). The
    directory is prepared under a hidden name and renamed once locked, so a sweep never sees a run
    directory without its lock; the Vibe child inherits the descriptor, so the lock lasts as long as
    the gateway or Vibe is alive."""
    runs = ctx.state_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(runs, 0o700)
    sessions = ctx.state_dir / SESSIONS_DIR_NAME
    sweep_stale_sessions(sessions, keep=sweep_runs(runs, sessions))
    name = secrets.token_hex(6)
    run, staging = runs / name, runs / f".{name}"
    if len(str(run / "s")) > UNIX_SOCKET_MAX:
        raise VibeCLIConfigError(f"{LABEL}: socket path under {runs} is too long for a Unix socket.")
    staging.mkdir(mode=0o700)
    lock = -1
    try:
        os.chmod(staging, 0o700)  # umask/fsGroup independent
        lock = os.open(staging / RUN_LOCK, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        for sub in ("captures", "tmp", "work"):
            (staging / sub).mkdir(mode=0o700)
        os.rename(staging, run)
    except BaseException:
        if lock >= 0:
            os.close(lock)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return run, lock


# Removal never follows a symbolic link: directories are opened with O_NOFOLLOW one level at a time
# and deleted with ``shutil.rmtree(dir_fd=...)``, which does not follow links either.
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@contextlib.contextmanager
def _open_dir(base: Path, *parts: str):
    """A descriptor of ``base/parts...``, each a real directory (a symlink raises OSError)."""
    fd = os.open(base, _DIR_FLAGS)
    try:
        for part in parts:
            child = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _rmtree(name: str, dir_fd: int, failed: Any) -> None:
    """``shutil.rmtree`` through ``dir_fd``, every error passed to ``failed(function, path, exc)``. Python
    3.12 renamed the callback (``onexc``, the exception); 3.11 only has ``onerror`` (an exc_info tuple)."""
    if sys.version_info >= (3, 12):
        shutil.rmtree(name, dir_fd=dir_fd, onexc=failed)
    else:
        shutil.rmtree(name, dir_fd=dir_fd, onerror=lambda function, path, info: failed(function, path, info[1]))


def _remove_entry(dir_fd: int, name: str, where: Path) -> None:
    """Delete the directory ``name`` of ``dir_fd``. Anything else (a symlink, a file) stays.
    Vibe stores its plugin packages read-only: when a first pass fails, every directory of the tree
    is made writable through its own descriptor (``os.fwalk``, links not followed), then removed."""
    try:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        logger.warning("%s: %s is not a directory, left in place.", LABEL, where / name)
        return
    errors: list[BaseException] = []

    def failed(_function: Any, _path: Any, exc: BaseException) -> None:
        if not isinstance(exc, FileNotFoundError):  # a concurrent sweep may remove the same entry
            errors.append(exc)

    try:
        _rmtree(name, dir_fd, failed)
    except Exception as exc:  # cleanup is best effort: the sweep of the next request retries
        errors.append(exc)
    if not errors:
        return
    errors.clear()
    with contextlib.suppress(OSError):
        for _top, _dirs, _files, fd in os.fwalk(name, dir_fd=dir_fd, follow_symlinks=False):
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o700)
    try:
        _rmtree(name, dir_fd, failed)
    except Exception as exc:
        errors.append(exc)
    if errors:
        logger.warning("%s: could not remove all of %s: %s", LABEL, where / name, type(errors[0]).__name__)


def _run_is_live(run: Path) -> bool | None:
    """Whether something (the gateway or its Vibe child) holds the run's lock. ``None`` for a
    directory without a lock: left by an older version of the plugin, only its age counts."""
    try:
        fd = os.open(run / RUN_LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    except OSError:
        return True  # unreadable: never treated as dead
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # releases the probe's own lock
    return False


def sweep_runs(runs: Path, sessions: Path, now: float | None = None) -> set[str]:
    """Remove what runs that never reached their own cleanup left behind (killed gateway, pod
    restart): the run directory and the Vibe sessions it names. A locked run is never touched; a
    directory without a lock only once older than ``STALE_RUN_S``. Returns the session ids of the
    runs kept, which ``sweep_stale_sessions`` must not remove."""
    limit = (now or time.time()) - STALE_RUN_S
    kept: set[str] = set()
    try:
        names = os.listdir(runs)
    except OSError:
        return kept
    for name in names:
        path = runs / name
        try:
            info = path.lstat()
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            continue
        live = _run_is_live(path) if RUN_NAME_RE.fullmatch(name) else None
        if live or (live is None and info.st_mtime >= limit):
            kept |= run_session_ids(path, None)
            if live and info.st_mtime < limit:
                logger.warning("%s: run %s is still locked after %ss; kept.", LABEL, name, STALE_RUN_S)
            continue
        remove_sessions(sessions, run_session_ids(path, None))
        with contextlib.suppress(OSError), _open_dir(runs) as fd:
            _remove_entry(fd, name, runs)
    return kept


def sweep_stale_sessions(sessions: Path, now: float | None = None, keep: set[str] = frozenset()) -> None:
    """Remove sessions no run claims (Vibe killed before its first hook): only those older than
    ``STALE_RUN_S``, longer than any run lasts, and never one a kept run names (``keep``)."""
    limit = (now or time.time()) - STALE_RUN_S
    for parts in SESSION_SUBDIRS:
        with contextlib.suppress(OSError), _open_dir(sessions, *parts) as fd:
            for name in os.listdir(fd):
                if not SESSION_ID_RE.fullmatch(name) or name in keep:
                    continue
                with contextlib.suppress(OSError):
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode) and info.st_mtime < limit:
                        _remove_entry(fd, name, sessions.joinpath(*parts))


def run_session_ids(run: Path, export: Any) -> set[str]:
    """The Vibe session ids of one run: from its export (read from the run directory when not
    given), and from the hook captures. Only UUID-shaped ids: they are used as file names."""
    if export is None:
        with contextlib.suppress(OSError, ValueError):
            export = json.loads((run / "out" / "export.json").read_text(encoding="utf-8"))
    found = {export.get("session_id")} if isinstance(export, dict) else set()
    with contextlib.suppress(OSError):
        for path in (run / "captures").iterdir():
            with contextlib.suppress(OSError, ValueError, AttributeError):
                found.add(json.loads(path.read_text(encoding="utf-8")).get("session_id"))
    if export is None:  # a run-server directory: one directory per run inside (vibe_rs)
        with contextlib.suppress(OSError):
            for inner in run.iterdir():
                if RUN_NAME_RE.fullmatch(inner.name) and not inner.is_symlink() and inner.is_dir():
                    found |= run_session_ids(inner, None)
    return {value for value in found if isinstance(value, str) and SESSION_ID_RE.fullmatch(value)}


def remove_sessions(sessions: Path, session_ids: set[str]) -> None:
    """Delete what Vibe stored for these sessions; the shared plugin packages stay (stable prompt)."""
    session_ids = {value for value in session_ids if SESSION_ID_RE.fullmatch(value)}
    if not session_ids:
        return
    for parts in SESSION_SUBDIRS:
        try:
            with _open_dir(sessions, *parts) as fd:
                for session_id in session_ids:
                    _remove_entry(fd, session_id, sessions.joinpath(*parts))
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("%s: session store %s refused: %s", LABEL, sessions.joinpath(*parts), type(exc).__name__)


def build_child_env(home: Path, command: str, *, run: Path, model: str, credentials: dict[str, str],
                    environ: dict[str, str] | None = None) -> dict[str, str]:
    """The whole environment of the Vibe child (hooks included): an allowlist, Vibe's locations and the
    credentials of ``vibe_credentials``."""
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in PASSTHROUGH_ENV if source.get(name)}
    env.update(credentials)
    bin_dir = str(Path(command).parent) if os.sep in command else ""
    env.update({
        "PATH": ":".join(part for part in (bin_dir, "/usr/local/bin", "/usr/bin", "/bin") if part),
        "HOME": str(home),
        "VIBE_HOME": str(home),
        "TMPDIR": str(run / "tmp"),
        # Documented VIBE_<KEY> overrides (they take precedence over config.toml): session logging on,
        # in the profile's own store, stable across runs so the plugin path in Vibe's system prompt
        # (and the prompt cache) stays the same.
        "VIBE_SESSION_LOGGING__ENABLED": "true",
        "VIBE_SESSION_LOGGING__SAVE_DIR": str(home.parent / SESSIONS_DIR_NAME),
        "VIBE_TOKEN_STORE": "file",
        "PYTHONNOUSERSITE": "1",
        "NO_COLOR": "1",
        "HERMES_VIBE_CAPTURE": str(run / "captures"),
        "HERMES_VIBE_MODEL": model,
    })
    return env


def max_tokens_budget() -> int:
    raw = os.getenv(MAX_TOKENS_ENV_VAR, "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        raise VibeCLIConfigError(f"{LABEL}: {MAX_TOKENS_ENV_VAR}={raw!r} is not an integer.") from None
    if value <= 0:
        raise VibeCLIConfigError(f"{LABEL}: {MAX_TOKENS_ENV_VAR} must be positive.")
    return value


def redact(text: str) -> str:
    """Hermes' own secret redaction for text that reaches logs and error messages."""
    try:
        from agent.redact import redact_sensitive_text
    except ImportError:
        return text
    return redact_sensitive_text(text)


def load_levels(ctx: ProfileContext) -> dict[str, list[str]]:
    levels = {k: list(v) for k, v in SEED_LEVELS.items()}
    with contextlib.suppress(OSError, ValueError, TypeError):
        stored = json.loads((ctx.state_dir / LEVELS_FILE).read_text(encoding="utf-8"))
        levels.update({str(k): [str(x) for x in v] for k, v in stored.items() if isinstance(v, list)})
    # The catalog wins: a run's exported levels can be Vibe's generic set, which the API then refuses.
    levels.update({k: v["levels"] for k, v in _catalog.cached(ctx).items() if v.get("levels")})
    return levels


def save_levels(ctx: ProfileContext, export: dict[str, Any]) -> None:
    models = (export.get("config") or {}).get("models")
    if not isinstance(models, dict):
        return
    found = {alias: entry["thinking_levels"] for alias, entry in models.items()
             if isinstance(entry, dict) and isinstance(entry.get("thinking_levels"), list)}
    if found:
        with contextlib.suppress(OSError):
            _write_atomic(ctx.state_dir / LEVELS_FILE, json.dumps(found, sort_keys=True))


# ── Vibe processes, Vibe home housekeeping ───────────────────────────────────────────────────────

def _proc_table() -> list[tuple[int, int, int, list[str]]]:
    """(pid, ppid, session id, stat fields after the command name) of every process."""
    rows = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        with contextlib.suppress(OSError, ValueError, IndexError):
            with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as fh:
                rest = fh.read().rsplit(")", 1)[1].split()
            rows.append((int(name), int(rest[1]), int(rest[3]), rest))
    return rows


def wait_exit_unreaped(pid: int, timeout: float) -> bool:
    """Wait for the child ``pid`` to exit without reaping it (``WNOWAIT``); True once it exited."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                return True
        except ChildProcessError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def kill_session(sid: int) -> None:
    """SIGKILL every process of the session ``sid``. Vibe puts each app-server in its own process
    group, so ``killpg`` on the leader alone leaves it running. Call it only while the leader ``sid``
    is a child not yet reaped: its pid, hence the session id, cannot belong to anyone else then."""
    for pid, _ppid, session, _rest in _proc_table():
        if session == sid:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


def end_session(proc: subprocess.Popen[bytes]) -> None:
    """After a Vibe child started with ``start_new_session`` has exited (or was killed): remove what
    is left of its session (the app-server it started), then reap it."""
    if not wait_exit_unreaped(proc.pid, 0):
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        wait_exit_unreaped(proc.pid, 10)
    kill_session(proc.pid)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)


# Vibe 3.2.1 opens logs/vibe.log with ``RotatingFileHandler(maxBytes=LOG_MAX_BYTES, backupCount=0)``,
# which never rotates (backupCount 0): the plugin bounds the logs of the homes it owns itself. The
# file is copied to ``<name>.1`` and truncated in place, as Vibe's writers append.
LOG_LIMIT_BYTES = 4 * 2**20
HOUSEKEEP_EVERY_S = 60.0
_APP_SERVER_RECORD = re.compile(r"([0-9a-f]{32})\.json")
_housekept: dict[str, float] = {}
_housekeep_lock = threading.Lock()


def bound_logs(home: Path, limit: int = LOG_LIMIT_BYTES) -> None:
    try:
        dir_fd = os.open(home / "logs", _DIR_FLAGS)
    except OSError:
        return
    try:
        for name in os.listdir(dir_fd):
            if not name.endswith(".log"):
                continue
            with contextlib.suppress(OSError):
                fd = os.open(name, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_size <= limit:
                        continue
                    tail = os.pread(fd, limit, info.st_size - limit)
                    tmp = f".{name}.{secrets.token_hex(4)}"
                    out = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                                  dir_fd=dir_fd)
                    try:
                        os.write(out, tail)
                    finally:
                        os.close(out)
                    os.replace(tmp, f"{name}.1", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                    os.ftruncate(fd, 0)
                finally:
                    os.close(fd)
    finally:
        os.close(dir_fd)


def remove_dead_app_server_records(home: Path) -> int:
    """Vibe registers each app-server in ``active/app-servers`` (``<id>.lock`` held while it lives,
    ``<id>.json``, ``<id>.states``); one that was killed leaves them. A record goes only when its lock
    is free (taken here while removing) and its process is gone. Returns the records removed."""
    removed = 0
    try:
        dir_fd = os.open(home / "active" / "app-servers", _DIR_FLAGS)
    except OSError:
        return 0
    try:
        for name in os.listdir(dir_fd):
            match = _APP_SERVER_RECORD.fullmatch(name)
            if not match:
                continue
            ident = match.group(1)
            with contextlib.suppress(OSError, ValueError):
                if not stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode):
                    continue
                lock = os.open(f"{ident}.lock", os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                               dir_fd=dir_fd)
                try:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue  # a live app-server holds it
                    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
                    with os.fdopen(fd, "rb") as fh:
                        pid = json.loads(fh.read(4096)).get("process_id")
                    if isinstance(pid, int) and pid > 0 and Path(f"/proc/{pid}").exists():
                        with contextlib.suppress(OSError):
                            if b"vibe" in Path(f"/proc/{pid}/cmdline").read_bytes():
                                continue  # still running (lock lost some other way): left alone
                    for suffix in (".states", ".json", ".lock"):
                        with contextlib.suppress(FileNotFoundError):
                            os.unlink(f"{ident}{suffix}", dir_fd=dir_fd)
                    removed += 1
                finally:
                    os.close(lock)
    finally:
        os.close(dir_fd)
    return removed


def housekeep(ctx: "ProfileContext") -> None:
    """At most once a minute per profile: bound the Vibe logs, remove dead app-server records."""
    now = time.monotonic()
    with _housekeep_lock:
        key = str(ctx.state_dir)
        if now - _housekept.get(key, -HOUSEKEEP_EVERY_S) < HOUSEKEEP_EVERY_S:
            return
        _housekept[key] = now
    with contextlib.suppress(OSError):  # metrics of processes that are gone (gateway restart, old dashboard)
        for path in ctx.state_dir.glob("vibe-cli-metrics.*.json"):
            pid = path.name.split(".")[1]
            if pid.isdigit() and int(pid) != os.getpid() and not Path(f"/proc/{pid}").exists():
                path.unlink(missing_ok=True)
    for name in ("home", "home-rs"):
        home = ctx.state_dir / name
        with contextlib.suppress(OSError):
            bound_logs(home)
            count = remove_dead_app_server_records(home)
            if count:
                logger.info("%s: removed %s record(s) of dead Vibe app-servers in %s", LABEL, count, home)


# ── Hermes messages/tools → Vibe ─────────────────────────────────────────────────────────────────

def vibe_tool_name(name: str) -> str:
    full = TOOL_PREFIX + name
    if len(full) <= MAX_TOOL_NAME and re.fullmatch(r"[A-Za-z0-9_-]+", full):
        return full
    digest = hashlib.sha256(name.encode()).hexdigest()[:8]
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", full)[: MAX_TOOL_NAME - 9]
    return f"{safe}_{digest}"


def declare_tools(tools: list[dict[str, Any]] | None, tool_choice: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Agent-socket tool definitions and the map from Vibe names back to Hermes names."""
    if tool_choice == "none":
        return [], {}
    declared: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        vname = vibe_tool_name(str(fn["name"]))
        if vname in names:
            raise VibeCLIError(f"{LABEL}: two Hermes tools map to {vname!r}.")
        names[vname] = str(fn["name"])
        schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        declared.append({"namespace": TOOL_NAMESPACE, "name": vname, "description": str(fn.get("description") or ""),
                         "inputSchema": schema, "modelAccess": "direct"})
    return declared, names


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "").strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, dict) and item.get("type") in ("image_url", "input_image", "image"):
                parts.append("[image omitted: this provider sends text only]")
        return "\n".join(p.strip() for p in parts if p and p.strip())
    return str(content).strip()


# Vibe's runtime built-ins (file_system.*, process.*, skill.*, agents.*, self.*) are always offered to
# the model; no documented option removes them. They are denied (approval policy, pre_tool hook) and a
# response using one fails closed, so the system prompt tells the model which tools work.
TOOL_POLICY = (
    "Tool policy for this session: the only working tools are the functions whose names start with "
    f"`{TOOL_PREFIX}` (for example `{TOOL_PREFIX}terminal`). Hermes runs them and returns their results. "
    "Every other function you can see (search_tool_functions, file_system.*, process.*, skill.*, agents.*, "
    "self.*, run_typescript and any other built-in) is disabled and always fails: never call it. To find or use "
    f"a tool that is not listed (MCP servers included), call `{TOOL_PREFIX}tool_search` / `{TOOL_PREFIX}tool_call` "
    f"when you have them. For files, commands, memory, web or anything else, call the matching `{TOOL_PREFIX}` tool."
)
# A request with no Hermes tool (none given, or tool_choice "none"): a text answer only. Like TOOL_POLICY, a
# constant at the head of the system prompt, so the cached prefix is the same from one request to the next.
# An instruction, not a protection: the hook, the "never" permissions, the agent socket's sandbox and the
# native_tool check still stop any other call.
TEXT_POLICY = (
    "Tool policy for this request: no tool is available. Every function you can see (run_typescript, "
    "search_tool_functions, bash, file_system.*, process.*, skill.*, agents.*, self.* and any other built-in) "
    "is disabled and always fails: never call one. Answer with text only."
)


_CLOSING_TAGS = re.compile(r"</(tool_result|tool_call|message)\b", re.IGNORECASE)


def _attr(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _body(text: str) -> str:
    """Record content, unchanged except closing record tags, so content cannot end its own block."""
    return _CLOSING_TAGS.sub(lambda m: f"<\\/{m.group(1)}", text)


def render_conversation(messages: list[dict[str, Any]], tool_choice: Any = None,
                        tools_declared: bool = False) -> tuple[str, str]:
    """(system prompt, user prompt). Earlier tool calls and results keep their ids, names and JSON."""
    system: list[str] = []
    lines: list[str] = []
    names_by_id: dict[str, str] = {}
    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "").lower()
        text = _text(message.get("content"))
        if role in ("system", "developer"):
            if text:
                system.append(text)
            continue
        if role == "assistant":
            block = [f'<message role="assistant">\n{_body(text)}' if text else '<message role="assistant">']
            for call in message.get("tool_calls") or []:
                fn = (call.get("function") if isinstance(call, dict) else getattr(call, "function", None)) or {}
                name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
                args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", "")
                call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", "")
                names_by_id[str(call_id)] = str(name)
                block.append(f'<tool_call id="{_attr(call_id)}" name="{vibe_tool_name(str(name))}">'
                             f'{_body(str(args or "{}"))}</tool_call>')
            lines.append("\n".join(block) + "\n</message>")
        elif role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = names_by_id.get(call_id) or str(message.get("name") or "")
            label = vibe_tool_name(name) if name else "?"
            lines.append(f'<tool_result id="{_attr(call_id)}" name="{label}">\n{_body(text)}\n</tool_result>')
        else:
            lines.append(f'<message role="{_attr(role or "user")}">\n{_body(text)}\n</message>')
    prompt = ["Conversation so far, oldest first, as a record. Tool calls already made appear as <tool_call> with "
              "their <tool_result>. This markup is only the record: to call a tool, use your function-calling "
              "interface; your answer must never contain these tags.", "",
              "\n\n".join(lines)]
    if isinstance(tool_choice, dict):
        prompt += ["", f"You must call the tool {vibe_tool_name(str((tool_choice.get('function') or {}).get('name')))}."]
    elif tool_choice == "required":
        prompt += ["", "You must call at least one tool."]
    prompt += ["", "Continue from the last message."]
    system = [TOOL_POLICY if tools_declared else TEXT_POLICY] + (system or ["You are a helpful assistant."])
    return "\n\n".join(system), "\n".join(prompt)


def hermes_aggregates_this_call() -> bool | None:
    """Whether Hermes is collecting this streamed call itself instead of showing it: its auxiliary
    client streams and re-aggregates a call (compression, MoA references) under a progress hook, set on the
    calling thread around ``create()``. Read only, never imported here (no side effect); None when this
    Hermes does not expose it, and the caller then falls back to "a conversation turn declares tools"."""
    probe = getattr(sys.modules.get("agent.auxiliary_client"), "_aux_progress_active", None)
    if not callable(probe):
        return None
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - an internal of Hermes: never let it break a request
        return None


STREAM_NOTICES = {
    "stream_native_tool": "the model tried to use a tool that is not available here (nothing was run)",
    "stream_as_lost": "the Mistral Vibe engine stopped unexpectedly",
    "stream_timeout": "the answer took too long",
}


def stream_notice(reason: str, *, text_shown: bool) -> str:
    """The visible end of an answer stopped after part of it was shown. Fixed text per reason: no model
    output, no detail that could carry a secret."""
    why = STREAM_NOTICES.get(reason, "Mistral Vibe reported an error")
    return (("\n\n" if text_shown else "") + f"⚠ This answer was interrupted: {why}. It was not retried; "
            "send your message again to continue.")


# ── Agent socket server ──────────────────────────────────────────────────────────────────────────

class AgentSocket:
    """The ``--agent-socket`` server of one run: declares Hermes' tools, serves no sandbox, aborts
    the run at the first ``tools/call`` (the calls were already recorded by the post_llm hook)."""

    def __init__(self, path: Path, tools: list[dict[str, Any]]):
        self.path, self.tools = path, tools
        self.calls: list[dict[str, Any]] = []
        self.unexpected: list[str] = []
        self.initialized = False
        self.version_error: str | None = None
        self.marks: dict[str, float] = {}  # monotonic time of the handshake and the first tools/call
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        # No umask change: it is process-wide and would hit concurrent requests. The run directory
        # is already 0700, so the socket is private before the chmod.
        self._sock.bind(str(path))
        os.chmod(path, 0o600)
        self._sock.listen(16)
        self._closed = False
        self._thread = threading.Thread(target=self._accept, name="vibe-cli-socket", daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(SOCKET_IO_TIMEOUT_S)
        # Outermost suppress: closing the file flushes again when Vibe has already gone.
        with contextlib.suppress(OSError), conn, conn.makefile("rw", encoding="utf-8", newline="\n") as fh:
            try:
                msg = json.loads(fh.readline(SOCKET_LINE_MAX))
                if not isinstance(msg, dict):
                    raise ValueError("not an object")
            except (OSError, ValueError):
                with self._lock:
                    self.unexpected.append("<malformed>")
                return
            params = msg.get("params")
            reply = self._reply(msg.get("method"), params if isinstance(params, dict) else {})
            with contextlib.suppress(OSError):
                fh.write(json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), **reply}) + "\n")
                fh.flush()

    def _reply(self, method: Any, params: dict[str, Any]) -> dict[str, Any]:
        if method == "agent/initialize" and params.get("protocolVersion") == 2:
            problem = vibe_version_error(params.get("vibeVersion"))
            if problem:  # refused before the model is called
                self.version_error = problem
                return {"error": {"code": ABORT_CODE, "message": problem}}
            with self._lock:
                self.initialized = True
                self.marks.setdefault("init", time.monotonic())
            return {"result": {"protocolVersion": 2, "tools": self.tools}}
        if method == "tools/call":
            with self._lock:
                self.calls.append({"name": params.get("name"), "toolCallId": params.get("toolCallId")})
                self.marks.setdefault("tools_call", time.monotonic())
            return {"error": {"code": ABORT_CODE, "message": ABORT_MESSAGE}}
        with self._lock:
            self.unexpected.append(str(method))
        return {"error": {"code": -32601, "message": f"{method} is not served by Hermes"}}

    def close(self) -> None:
        self._closed = True
        with contextlib.suppress(OSError):
            self._sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=2)


# ── Client ───────────────────────────────────────────────────────────────────────────────────────

@dataclass
class RunResult:
    content: str
    tool_calls: list[tuple[str, str, str]]  # (id, hermes name, JSON arguments)
    finish_reason: str
    usage: dict[str, Any]
    outcome: str
    thinking: str
    timings: dict[str, int] = field(default_factory=dict)


def read_captures(directory: Path, marks: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Hook payloads, one file per hook call (written with O_EXCL by the hook: no interleaving).
    The file name starts with the hook's CLOCK_MONOTONIC time (the clock of ``time.monotonic``):
    the first time of each event goes into ``marks``."""
    rows = []
    for path in sorted(directory.glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise VibeCLIError(f"{LABEL}: unreadable hook capture {path.name}: {exc}", "protocol") from exc
        rows.append(row)
        if marks is not None and isinstance(row, dict):
            with contextlib.suppress(ValueError):
                marks.setdefault(str(row.get("hook_event_name")), int(path.name.split("-", 1)[0]) / 1e9)
    return rows


def count_model_calls(directory: Path) -> tuple[int, int]:
    """(started, finished) model calls of a run from its hook captures: ``pre_llm`` is written before the
    request goes to the model, ``post_llm`` once its answer is complete. Read whatever the outcome, so a
    call interrupted after it reached the model is counted."""
    started = finished = 0
    with contextlib.suppress(OSError):
        for path in directory.glob("*.json"):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                event = json.loads(path.read_text(encoding="utf-8")).get("hook_event_name")
                started += event == "pre_llm"
                finished += event == "post_llm"
    return started, finished


# Phases of one run in the log line, each from the previous mark that exists (milliseconds).
PHASES = (("prep", "prepared"), ("spawn", "spawned"), ("boot", "init"), ("setup", "pre_llm"),
          ("llm", "post_llm"), ("abort", "tools_call"), ("exit", "exited"), ("read", "done"))


def phase_breakdown(started: float, marks: dict[str, float]) -> str:
    out, last = [], started
    for label, mark in PHASES:
        if mark in marks and marks[mark] >= last:
            out.append(f"{label}:{int((marks[mark] - last) * 1000)}")
            last = marks[mark]
    return ",".join(out)


# Record markup the model sometimes copies into its answer; removed exactly (closed tags only).
_RECORD_MARKUP = re.compile(r"<tool_result\b[^>]*>.*?</tool_result>|<tool_call\b[^>]*>.*?</tool_call>|</?message\b[^>]*>",
                            re.DOTALL)


def strip_record_markup(text: str) -> str:
    return _RECORD_MARKUP.sub("", text).strip() if "<" in text else text


def interpret_run(*, export: dict[str, Any] | None, captures: list[dict[str, Any]], sock: AgentSocket,
                  model: str, thinking: str, names: dict[str, str], stderr_tail: str) -> RunResult:
    """Turn one finished run into the response for Hermes, or raise. Pure: unit-tested directly."""
    if not isinstance(export, dict):
        raise VibeCLIError(f"{LABEL}: no export.json ({stderr_tail or 'no output'}).", "no_export")
    outcome = str(export.get("outcome"))
    error = (export.get("error") or {}).get("message") if isinstance(export.get("error"), dict) else None
    pre_llm = [c for c in captures if c.get("hook_event_name") == "pre_llm"]
    post_llm = [c for c in captures if c.get("hook_event_name") == "post_llm"]
    pre_tool = [c for c in captures if c.get("hook_event_name") == "pre_tool"]
    if sock.unexpected:
        raise VibeCLIError(f"{LABEL}: unexpected agent-socket requests {sorted(set(sock.unexpected))}.", "socket")
    wrong = [c.get("model") for c in pre_llm if c.get("model") != model]
    if wrong:
        raise VibeCLIError(f"{LABEL}: Vibe was about to call {wrong[0]!r} instead of {model!r}.", "model_mismatch")
    entry = ((export.get("config") or {}).get("models") or {}).get(model)
    if isinstance(entry, dict) and entry.get("thinking") not in (None, thinking):
        raise VibeCLIError(f"{LABEL}: Vibe ran {model} at thinking {entry.get('thinking')!r}, not {thinking!r}.",
                           "thinking_mismatch")
    if outcome not in ("finished", "aborted", "turn_limit", "length"):
        reason = {"infrastructure_failure": "upstream", "refusal": "refusal", "deadline": "timeout",
                  "terminated": "cancelled", "token_limit": "budget", "price_limit": "budget"}.get(outcome, "outcome")
        raise VibeCLIError(f"{LABEL}: run ended as {outcome}: {error or stderr_tail or 'no detail'}", reason)
    if outcome == "aborted" and error != ABORT_MESSAGE:
        raise VibeCLIError(f"{LABEL}: run aborted by something else than Hermes: {error}", "outcome")
    if len(post_llm) != 1 or len(pre_llm) != 1 or int(export.get("steps") or 0) != 1:
        raise VibeCLIError(f"{LABEL}: expected exactly one model call, got pre_llm={len(pre_llm)} "
                           f"post_llm={len(post_llm)} steps={export.get('steps')} (outcome {outcome}).", "extra_call")
    response = post_llm[0]
    calls = response.get("tool_calls") or []
    foreign = [c.get("tool_name") for c in calls if c.get("tool_name") not in names]
    foreign += [c.get("tool_name") for c in pre_tool if not str(c.get("tool_name") or "").startswith(TOOL_NAMESPACE + ".")]
    if foreign:
        raise VibeCLIError(f"{LABEL}: the model tried to use tools that are not available here "
                           f"({', '.join(sorted(set(map(str, foreign))))}); nothing was run.",
                           "native_tool")
    if outcome == "finished" and calls:
        raise VibeCLIError(f"{LABEL}: run finished with unanswered tool calls.")
    if outcome in ("aborted", "turn_limit") and not calls:
        raise VibeCLIError(f"{LABEL}: run ended as {outcome} without a tool call.")
    tool_calls = []
    for call in calls:
        tool_input = call.get("tool_input")
        arguments = tool_input if isinstance(tool_input, str) else json.dumps(tool_input if tool_input is not None else {},
                                                                              ensure_ascii=False)
        tool_calls.append((str(call.get("tool_call_id") or f"call_{len(tool_calls) + 1}"),
                           names[str(call["tool_name"])], arguments))
    finish = "tool_calls" if tool_calls else ("length" if outcome == "length" else "stop")
    return RunResult(content=strip_record_markup(str(response.get("response_text") or "")), tool_calls=tool_calls, finish_reason=finish,
                     usage=dict(export.get("usage") or {}), outcome=outcome, thinking=thinking)


class VibeCLIClient:
    """OpenAI-client facade: ``client.chat.completions.create(...)``, one ``vibe -p`` run per call."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, **_: Any):
        # The core passes the command it resolved for the profile; only the explicit override counts.
        self.api_key = api_key or PROVIDER_NAME
        self.base_url = base_url or "vibe://vibe-cli"
        self.command = os.getenv(COMMAND_ENV_VAR, "").strip() or DEFAULT_COMMAND
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        self.is_closed = False
        self._procs: set[subprocess.Popen[bytes]] = set()
        self._rs_runs: dict[str, Any] = {}  # run-server runs in progress: run id -> server
        self._as_live: dict[str, dict[str, Any]] = {}  # app-server requests in progress: run id -> info
        self._lock = threading.Lock()

    # Lifecycle ----------------------------------------------------------------------------------
    @staticmethod
    def _kill_group(proc: subprocess.Popen[bytes], sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, sig)

    def cancel(self) -> None:
        """Stop every live run (SIGTERM, Vibe's documented stop), from the interrupting thread."""
        with self._lock:
            procs = tuple(self._procs)
            rs_runs = tuple(self._rs_runs.items())
        for proc in procs:
            self._kill_group(proc, signal.SIGTERM)
        for run_id, server in rs_runs:  # run/stop: the run ends as terminated, as SIGTERM does
            server.stop_run(run_id)
        with self._lock:
            as_live = tuple(self._as_live.values())
        for info in as_live:  # turn/interrupt: the request ends with its turn, as cancelled
            _as.interrupt(info)

    def close(self) -> None:
        self.cancel()
        self.is_closed = True

    # Request ------------------------------------------------------------------------------------
    def _create_chat_completion(self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
                                tools: list[dict[str, Any]] | None = None, tool_choice: Any = None,
                                timeout: Any = None, stream: bool = False, reasoning_effort: Any = None,
                                extra_body: Any = None, **_: Any) -> Any:
        requested = str(model or "").strip()
        if not requested or requested == PROVIDER_NAME:
            raise VibeCLIError(f"{LABEL} needs an explicit model id; it never uses Vibe's default model.")
        try:
            timeout_s = float(timeout) if timeout else DEFAULT_TIMEOUT_S
        except (TypeError, ValueError):
            timeout_s = float(getattr(timeout, "read", None) or DEFAULT_TIMEOUT_S)
        effort = requested_effort(reasoning_effort, extra_body)
        ctx = resolve_profile_context()  # once per call: every later step uses this profile
        settings = _eng.load_settings(ctx)
        if settings.enabled and settings.engine == "app-server":
            aggregated = hermes_aggregates_this_call()  # read now: Hermes sets it on this thread, around create()
            displayed = bool(stream) and (not aggregated if aggregated is not None else bool(tools))
            chunks = self._as_chunks(ctx, settings, model=requested, messages=messages or [], tools=tools,
                                     tool_choice=tool_choice, effort=effort, timeout_s=timeout_s,
                                     displayed=displayed)
            return chunks if stream else self._collect(chunks, requested)
        result = self.run(model=requested, messages=messages or [], tools=tools, tool_choice=tool_choice,
                          effort=effort, timeout_s=timeout_s, ctx=ctx, settings=settings)
        return self._completion(result, requested, stream)

    # App-server mode -----------------------------------------------------------------------------
    def _as_chunks(self, ctx: ProfileContext, settings: Any, *, model: str, messages: list[dict[str, Any]],
                   tools: Any, tool_choice: Any, effort: str | None, timeout_s: float,
                   displayed: bool = True) -> Iterator[Any]:
        """OpenAI stream chunks: ``reasoning_content`` and ``content`` deltas as Vibe publishes them, then
        the tool calls with the finish reason, then the usage. A request that cannot run there (and
        certainly never reached the model) runs in ``vibe -p`` mode, as one final block. ``displayed``:
        what arrives is shown to the user (see ``hermes_aggregates_this_call``): then a failure after answer
        text was shown ends the answer with a notice instead of an error."""
        started = time.monotonic()
        home = ensure_vibe_home(ctx, _eng.HOME_NAME, _eng.HOOK_SCRIPT)
        credentials = vibe_credentials()
        thinking = map_thinking(effort, load_levels(ctx).get(model))
        declared, names = declare_tools(tools, tool_choice)
        system_text, prompt_text = render_conversation(messages, tool_choice, tools_declared=bool(declared))
        time_limit = min(MAX_TIME_LIMIT_S, max(10, int(timeout_s)))
        with contextlib.suppress(Exception):
            housekeep(ctx)
        server, why, fresh = _as.POOL.get(ctx, home, self.command, settings, credentials)
        if server is None:
            yield from self._p_chunks(ctx, model, messages, tools, tool_choice, effort, timeout_s, why)
            return
        info: dict[str, Any] = {"marks": {}, "fresh": fresh}
        status, reason = "error", "internal"
        shown = {"reasoning": 0, "text": 0}
        role = "assistant"
        fallback = None
        run = _as.stream_run(self, server, ctx=ctx, model=model, thinking=thinking, declared=declared, names=names,
                             system_text=system_text, prompt_text=prompt_text, time_limit=time_limit,
                             max_tokens=max_tokens_budget(), info=info)
        try:
            for kind, value in run:
                if kind in ("reasoning", "text"):
                    shown[kind] += len(value)
                    delta = SimpleNamespace(role=role, content=value if kind == "text" else None, tool_calls=None,
                                            reasoning_content=value if kind == "reasoning" else None, reasoning=None)
                    role = None
                    yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
                                          model=model, usage=None)
                    continue
                final = self._completion(value, model, False)
                calls = [SimpleNamespace(index=i, id=c.id, type="function",
                                         function=SimpleNamespace(name=c.function.name, arguments=c.function.arguments))
                         for i, c in enumerate(final.choices[0].message.tool_calls or [])]
                delta = SimpleNamespace(role=role, content=None, tool_calls=calls or None, reasoning_content=None,
                                        reasoning=None)
                status, reason = "ok", "-"
                _as.POOL.health.success(ctx)
                yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=value.finish_reason)],
                                      model=model, usage=None)
                yield SimpleNamespace(choices=[], model=model, usage=final.usage)
        except _as.RunFailed as failed:
            error = failed.error
            reason = getattr(error, "reason", "protocol")
            # An engine death is one failure (counted when it dies), not one per request it carried.
            if failed.fallback_ok and reason != "cancelled":
                status, fallback = "fallback", reason
                if reason != "as_lost":
                    _as.POOL.health.failure(ctx)
                _as.POOL.health.count(ctx, "fallbacks")
            else:
                if reason.startswith("as_"):
                    if reason != "as_lost":
                        _as.POOL.health.failure(ctx)
                    reason = "as_lost"
                    error = VibeCLIError(f"{error} The request may have reached the model: it is not replayed.",
                                         reason)
                raise error from None
        except VibeCLIError as exc:  # after something was shown: stream_*, never retried
            reason = exc.reason
            if (not displayed or not shown["text"]
                    or not (isinstance(reason, str) and reason.startswith("stream_")) or reason.endswith("cancelled")):
                # An error, not the notice, when:
                # - no answer text was shown (reasoning only): Hermes then treats the request as undelivered
                #   and, the error being non-retryable without fallback, fails the turn (failed=True) with no
                #   new call;
                # - the user's own Stop: Hermes ends that turn itself;
                # - not shown to anyone: a non-streamed call (title) or a stream Hermes aggregates
                #   (compression summary, MoA references): the notice must never become their text.
                # Only answer text already shown makes Hermes continue the answer (new calls): that case ends
                # here instead. Hermes then counts the turn as completed: see UPSTREAM-HERMES.md.
                raise
            # Raising now would make Hermes treat the shown part as a truncated answer and ask the model
            # to continue it (new model calls the user did not ask for). The turn ends here instead, as
            # an answer: what was shown, then a notice saying why it stopped. Nothing is called again.
            logger.warning("%s: answer stopped after it was shown (%s): %s", LABEL, reason, exc)
            notice = stream_notice(reason, text_shown=shown["text"] > 0)
            delta = SimpleNamespace(role=role, content=notice, tool_calls=None, reasoning_content=None, reasoning=None)
            yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
                                  model=model, usage=None)
            yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=SimpleNamespace(
                role=None, content=None, tool_calls=None, reasoning_content=None, reasoning=None),
                finish_reason="stop")], model=model, usage=None)
        except GeneratorExit:  # Hermes closed the stream (interrupt): the turn is stopped before returning
            status, reason = "error", "stream_closed"
            raise
        finally:
            run.close()
            marks = info["marks"]
            marks.setdefault("done", time.monotonic())
            sock = info.get("socket")
            with contextlib.suppress(Exception):  # the log line never hides the request's own outcome
                self._log_run(run_id=info.get("run_id", "-"), stderr=lambda size: "", started=started, marks=marks,
                              status=status, reason=reason, model=model, thinking=thinking,
                              export=info.get("export"), exit_code=None, time_limit=time_limit,
                              declared=len(declared), calls=len(sock.calls) if sock is not None else 0,
                              prompt_chars=len(prompt_text) + len(system_text), mode="as", ctx=ctx,
                              engine=info.get("engine", "-"), srv=info.get("srv", "-"),
                              sandbox=",".join(sorted(set(sock.sandbox))) if sock is not None else "-",
                              stream=shown, model_calls=info.get("calls"))
        if fallback is not None:
            yield from self._p_chunks(ctx, model, messages, tools, tool_choice, effort, timeout_s, fallback)

    def _p_chunks(self, ctx: ProfileContext, model: str, messages: list[dict[str, Any]], tools: Any,
                  tool_choice: Any, effort: str | None, timeout_s: float, why: str) -> Iterator[Any]:
        result = self.run(model=model, messages=messages, tools=tools, tool_choice=tool_choice, effort=effort,
                          timeout_s=timeout_s, ctx=ctx, settings=None, fallback=why)
        yield from self._completion(result, model, True)

    @staticmethod
    def _collect(chunks: Iterator[Any], model: str) -> Any:
        """One completion from the chunks (non-streaming callers)."""
        from agent.acp_openai_bridge import build_openai_tool_call

        text, reasoning, calls, finish, usage = [], [], None, "stop", None
        for chunk in chunks:
            if chunk.choices:
                delta = chunk.choices[0].delta
                text.append(delta.content or "")
                reasoning.append(getattr(delta, "reasoning_content", None) or "")
                calls = delta.tool_calls or calls
                finish = chunk.choices[0].finish_reason or finish
            elif chunk.usage is not None:
                usage = chunk.usage
        tool_calls = [build_openai_tool_call(call_id=c.id, name=c.function.name, arguments=c.function.arguments)
                      for c in calls or []]
        message = SimpleNamespace(content="".join(text), tool_calls=tool_calls or None, reasoning=None,
                                  reasoning_content="".join(reasoning) or None, reasoning_details=None,
                                  role="assistant")
        return SimpleNamespace(choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)],
                               usage=usage, model=model)

    @staticmethod
    def _completion(result: RunResult, model: str, stream: bool) -> Any:
        from agent.acp_openai_bridge import build_openai_tool_call, completion_to_stream_chunks

        tool_calls = [build_openai_tool_call(call_id=i, name=n, arguments=a) for i, n, a in result.tool_calls]
        message = SimpleNamespace(content=result.content, tool_calls=tool_calls or None, reasoning=None,
                                  reasoning_content=None, reasoning_details=None, role="assistant")
        usage = result.usage
        prompt_tokens, completion_tokens = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
        completion = SimpleNamespace(
            choices=[SimpleNamespace(index=0, message=message, finish_reason=result.finish_reason)],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                  total_tokens=int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
                                  prompt_tokens_details=SimpleNamespace(
                                      cached_tokens=int(usage.get("cached_input_tokens") or 0))),
            model=model,
        )
        return completion_to_stream_chunks(completion) if stream else completion

    def run(self, *, model: str, messages: list[dict[str, Any]], tools: Any, tool_choice: Any,
            effort: str | None, timeout_s: float, ctx: ProfileContext | None = None, settings: Any = None,
            fallback: str = "-") -> RunResult:
        """One model call in ``vibe -p`` mode, or through the run-server when the profile selects it
        (``settings``; None: ``vibe -p``, as when the app-server mode falls back)."""
        started = time.monotonic()
        ctx = ctx or resolve_profile_context()
        home = ensure_vibe_home(ctx)
        credentials = vibe_credentials()
        thinking = map_thinking(effort, load_levels(ctx).get(model))
        declared, names = declare_tools(tools, tool_choice)
        system_text, prompt_text = render_conversation(messages, tool_choice, tools_declared=bool(declared))
        time_limit = min(MAX_TIME_LIMIT_S, max(10, int(timeout_s)))
        with contextlib.suppress(Exception):
            housekeep(ctx)
        if settings is not None and settings.enabled and settings.engine == "run-server":
            result, fallback = self._run_rs(ctx, settings, credentials, started=started, model=model,
                                            thinking=thinking, declared=declared, names=names,
                                            system_text=system_text, prompt_text=prompt_text,
                                            time_limit=time_limit)
            if result is not None:
                return result
            started = time.monotonic()  # the vibe -p run is logged on its own line
        run, lock = new_run_dir(ctx)
        export: Any = None
        marks: dict[str, float] = {}
        sock: AgentSocket | None = None
        proc: subprocess.Popen[bytes] | None = None
        status, reason = "error", "internal"
        try:
            (run / "system.md").write_text(system_text, encoding="utf-8")
            (run / "prompt.md").write_text(prompt_text, encoding="utf-8")
            sock = AgentSocket(run / "s", declared)
            marks["prepared"] = time.monotonic()
            max_tokens = max_tokens_budget()
            argv = [self.command, "-p", "--prompt-file", str(run / "prompt.md"),
                    "--system-prompt-file", str(run / "system.md"), "--agent-socket", str(run / "s"),
                    "--enabled-tools", NO_VIBE_TOOLS, "--approval-policy", "ask",
                    "--model", model, "--thinking", thinking, "--max-turns", "1",
                    "--max-tokens", str(max_tokens), "--time-limit", str(time_limit),
                    "--output", "text", "--output-dir", str(run / "out")]
            with open(run / "stdout.txt", "wb") as out, open(run / "stderr.txt", "wb") as err:
                try:
                    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                            cwd=run / "work", env=build_child_env(home, self.command, run=run,
                                                                                    model=model,
                                                                                    credentials=credentials),
                                            close_fds=True, pass_fds=(lock,), start_new_session=True)
                except FileNotFoundError as exc:
                    raise VibeCLIConfigError(f"{LABEL}: command {self.command!r} not found "
                                             f"({COMMAND_ENV_VAR} overrides it).") from exc
                marks["spawned"] = time.monotonic()
                with self._lock:
                    self._procs.add(proc)
                    self.is_closed = False
                # Not reaped before end_session: the session id stays this run's until then.
                if not wait_exit_unreaped(proc.pid, time_limit + 45):
                    self._kill_group(proc, signal.SIGTERM)
                    if not wait_exit_unreaped(proc.pid, 20):
                        self._kill_group(proc, signal.SIGKILL)
                    end_session(proc)
                    raise VibeCLIError(f"{LABEL}: run exceeded {time_limit + 45}s and was stopped.", "timeout") from None
                end_session(proc)
            marks["exited"] = time.monotonic()
            with contextlib.suppress(OSError, ValueError):
                export = json.loads((run / "out" / "export.json").read_text(encoding="utf-8"))
            if isinstance(export, dict):
                save_levels(ctx, export)
            marks.update(sock.marks)
            if sock.version_error:
                raise VibeCLIConfigError(f"{LABEL}: {sock.version_error}.")
            captures = read_captures(run / "captures", marks)
            result = interpret_run(export=export, captures=captures, sock=sock, model=model, thinking=thinking,
                                   names=names, stderr_tail=_stderr_tail(run, 1500))
            status, reason = "ok", "-"
            marks["done"] = time.monotonic()
            result.timings.update({"ms": int((marks["done"] - started) * 1000),
                                   **{k: int((v - started) * 1000) for k, v in marks.items()}})
            return result
        except VibeCLIError as exc:
            reason = exc.reason
            raise
        finally:
            if proc is not None:
                if proc.returncode is None:  # an exception before end_session
                    with contextlib.suppress(Exception):
                        end_session(proc)
                with self._lock:
                    self._procs.discard(proc)
            if sock is not None:
                with contextlib.suppress(Exception):
                    marks.update(sock.marks)
                sock.close()
            marks.setdefault("done", time.monotonic())
            with contextlib.suppress(Exception):  # the log line never hides the run's own outcome
                self._log_run(run_id=run.name, stderr=lambda size: _stderr_tail(run, size), started=started,
                              marks=marks, status=status, reason=reason, model=model, thinking=thinking,
                              export=export, exit_code=proc.returncode if proc is not None else None,
                              time_limit=time_limit, declared=len(declared),
                              calls=len(sock.calls) if sock is not None else 0,
                              prompt_chars=len(prompt_text) + len(system_text), mode="p", fallback=fallback, ctx=ctx,
                              model_calls=count_model_calls(run / "captures"))
            try:
                remove_sessions(ctx.state_dir / SESSIONS_DIR_NAME, run_session_ids(run, export))
                shutil.rmtree(run, ignore_errors=True)
            except Exception as exc:  # never fails a finished request; the next request's sweep retries
                logger.warning("%s: cleanup of run %s failed: %s", LABEL, run.name, type(exc).__name__)
            finally:
                os.close(lock)

    def _run_rs(self, ctx: ProfileContext, settings: Any, credentials: dict[str, str], *, started: float,
                model: str, thinking: str,
                declared: list[dict[str, Any]], names: dict[str, str], system_text: str, prompt_text: str,
                time_limit: int) -> tuple[RunResult | None, str]:
        """The request through the profile's run-server: (result, "-"), or (None, reason) when it must
        run in ``vibe -p`` mode instead (no server, or a failure that certainly never reached the model)."""
        home = ensure_vibe_home(ctx, _rs.HOME_NAME, _rs.HOOK_SCRIPT)
        server, why = _rs.POOL.get(ctx, home, self.command, settings, credentials)
        if server is None:
            return None, why
        marks: dict[str, float] = {}
        info: dict[str, Any] = {}
        status, reason = "error", "internal"
        try:
            result = _rs.run(self, server, model=model, thinking=thinking, declared=declared, names=names,
                             system_text=system_text, prompt_text=prompt_text, time_limit=time_limit,
                             max_tokens=max_tokens_budget(), marks=marks, info=info)
            status, reason = "ok", "-"
            _rs.POOL.success(ctx)
            marks["done"] = time.monotonic()
            result.timings.update({"ms": int((marks["done"] - started) * 1000), "engine": info.get("engine"),
                                   **{k: int((v - started) * 1000) for k, v in marks.items()}})
            return result, "-"
        except _rs.RunFailed as failed:
            error = failed.error
            reason = getattr(error, "reason", "protocol")
            if failed.fallback_ok and reason != "cancelled":
                status = "fallback"
                _rs.POOL.failure(ctx)
                _rs.POOL.count(ctx, "fallbacks")
                return None, reason
            if reason.startswith("rs_"):
                _rs.POOL.failure(ctx)
                reason = "rs_lost"
                error = VibeCLIError(f"{error} The request may have reached the model: it is not replayed.", reason)
            raise error from None
        finally:
            marks.setdefault("done", time.monotonic())
            with contextlib.suppress(Exception):
                sock = info.get("socket")
                self._log_run(run_id=info.get("run_id", "-"), stderr=lambda size: "", started=started, marks=marks,
                              status=status, reason=reason, model=model, thinking=thinking, export=info.get("export"),
                              exit_code=info.get("exit"), time_limit=time_limit, declared=len(declared),
                              calls=len(sock.calls) if sock is not None else 0,
                              prompt_chars=len(prompt_text) + len(system_text), mode="rs", ctx=ctx,
                              engine=info.get("engine", "-"), srv=info.get("srv", "-"),
                              sandbox=",".join(sorted(set(sock.sandbox))) if sock is not None else "-")

    @staticmethod
    def _log_run(*, run_id: str, stderr: Any, started: float, marks: dict[str, float], status: str, reason: str,
                 model: str, thinking: str, export: Any, exit_code: Any, time_limit: int, declared: int, calls: int,
                 prompt_chars: int, mode: str, engine: str = "-", srv: str = "-", fallback: str = "-",
                 sandbox: str = "-", stream: dict[str, int] | None = None, ctx: Any = None,
                 model_calls: tuple[int, int] | None = None) -> None:
        """One line per run, whatever its outcome (timeouts and cancellations included): the phase
        durations locate a slow run (``llm`` is the upstream call, Vibe's own retries included).
        ``mode`` is ``p`` (vibe -p), ``as`` (app-server) or ``rs`` (run-server); ``engine`` warm or cold;
        ``fallback`` names the reason a vibe -p run replaced a warm one. App-server lines add when the
        first reasoning and answer fragments were shown and how many characters (never their text)."""
        export = export if isinstance(export, dict) else {}
        usage = export.get("usage") or {}
        elapsed = int((marks["done"] - started) * 1000)
        slow = elapsed > SLOW_RUN_S * 1000
        level = logging.INFO if status == "ok" and not slow else logging.WARNING
        tail = ""
        if status != "ok" or slow:  # Vibe's stderr: warnings and errors, never the conversation
            tail = " stderr=" + json.dumps(stderr(600), ensure_ascii=False)
        logger.log(level,
                   "%s run status=%s reason=%s model=%s thinking=%s outcome=%s exit=%s steps=%s ms=%s phases=%s "
                   "slow=%s run_id=%s time_limit=%s input=%s cached=%s output=%s tools_declared=%s tool_calls=%s "
                   "prompt_chars=%s mode=%s engine=%s srv=%s fallback=%s sandbox=%s%s",
                   LABEL, status, reason, model, thinking, export.get("outcome"), exit_code, export.get("steps"),
                   elapsed, phase_breakdown(started, marks), int(slow), run_id, time_limit, usage.get("input_tokens"),
                   usage.get("cached_input_tokens"), usage.get("output_tokens"), declared, calls, prompt_chars,
                   mode, engine, srv, fallback, sandbox or "-", tail + _stream_fields(started, marks, stream))
        if ctx is not None:
            first = {k: int((marks[f"first_{k}"] - started) * 1000) for k in ("reasoning", "text")
                     if f"first_{k}" in marks}
            latencies = {"total_ms": elapsed, "first_reasoning_ms": first.get("reasoning"),
                         "first_text_ms": first.get("text")}
            if "interrupted" in marks and "interrupt" in marks:
                latencies["interrupt_ms"] = int((marks["interrupted"] - marks["interrupt"]) * 1000)
            _eng.METRICS.run(ctx, mode=mode, status=status, reason=reason, fallback=fallback,
                             steps=export.get("steps"), usage=usage, latencies=latencies, model_calls=model_calls)


def _stream_fields(started: float, marks: dict[str, float], stream: dict[str, int] | None) -> str:
    if stream is None:
        return ""
    first = {k: int((marks[f"first_{k}"] - started) * 1000) if f"first_{k}" in marks else "-"
             for k in ("reasoning", "text")}
    stop = (f" interrupt_ms={int((marks['interrupted'] - marks['interrupt']) * 1000)}"
            if "interrupted" in marks and "interrupt" in marks else "")
    return (f" first_reasoning_ms={first['reasoning']} first_text_ms={first['text']}"
            f" reasoning_chars={stream['reasoning']} text_chars={stream['text']}{stop}")


def _stderr_tail(run: Path, size: int) -> str:
    try:
        text = (run / "stderr.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return redact(text[-size:].strip())


def classify_api_error(error: Any, **_: Any) -> dict[str, Any] | None:
    """Setup errors and Vibe protocol breaches never retry (straight to ``fallback_providers``); a
    cancelled run is not retried either. Upstream (API) errors, timeouts and model behaviour (a native
    tool, an extra call) follow Hermes' normal retry pipeline."""
    reason = getattr(error, "reason", None)
    if not isinstance(error, VibeCLIError) and type(error).__name__ not in ("VibeCLIError", "VibeCLIConfigError"):
        return None
    if reason in ("config", "socket", "no_export", "protocol", "model_mismatch", "thinking_mismatch"):
        return {"reason": "format_error", "retryable": False, "should_fallback": True}
    # Not "format_error": Hermes would tell the user the request was malformed and to start a new session.
    if reason in ("cancelled", "rs_lost", "as_lost"):  # *_lost: may have reached the model, never replayed
        return {"reason": "unknown", "retryable": False, "should_fallback": False}
    if isinstance(reason, str) and reason.startswith("stream_"):  # something was shown: never generated again
        return {"reason": "unknown", "retryable": False, "should_fallback": False}
    return None


def _load_sibling(suffix: str, file: str, *deps: Any):
    """A module of this plugin, loaded next to this one (Hermes loads each profile's copy under its own
    name, so each profile has its own pools)."""
    name = f"{__name__}.{suffix}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        module.setup(sys.modules[__name__], *deps)
    except BaseException:
        del sys.modules[name]
        raise
    return module


_eng = _load_sibling("_engine", "vibe_engine.py")
_as = _load_sibling("_app_server", "vibe_as.py", _eng)
_rs = _load_sibling("_run_server", "vibe_rs.py", _eng)  # rollback only
_usage = _load_sibling("_usage", "vibe_usage.py")
_catalog = _load_sibling("_catalog", "vibe_catalog.py", _usage)
atexit.register(_as.POOL.shutdown)
atexit.register(_rs.POOL.shutdown)
