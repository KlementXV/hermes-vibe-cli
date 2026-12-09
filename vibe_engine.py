"""Warm-engine base of the ``vibe-cli`` provider, shared by its two warm transports: the app-server mode
(``vibe_as.py``, the target) and the run-server mode (``vibe_rs.py``, kept for rollback only).

* Opt-in per profile, ``<state>/run-server.json`` (the name predates the app-server mode):
  ``{"enabled": true, "engine": "app-server", "warm_seconds": 600}``. ``engine`` is ``app-server`` or
  ``run-server``, the default (a file written before the app-server mode keeps its behaviour).
* At most ``max_warm_engines`` warm engines in the pod, whatever their transport (``flock``'d lock files
  shared by all profiles and processes); without a free slot the least recently used idle engine of
  another profile is asked to stop, else the request runs in ``vibe -p`` mode.
* Both transports run Vibe in the profile's home ``home-rs`` (managed ``config.toml``, the profile's
  credentials from Hermes, hook ``vibe_hook_rs.py``), with a sandbox that runs NOTHING (``RunSocket``) and Hermes'
  tools on the agent socket.
* Failure policy: after ``FAILURES_BEFORE_PAUSE`` consecutive failures a profile runs in ``vibe -p``
  mode for ``PAUSE_S``; a safety breach switches warm mode off for the profile until reload.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import fcntl
import hashlib
import json
import os
import secrets
import re
import shlex
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

vc: Any = None  # the vibe_cli module, set by setup()

CONFIG_FILE = "run-server.json"  # per profile
# Pod-wide, in the default profile's state directory (which is also that profile's own one, hence another
# name): {"max_warm_engines": 3, "evict_after_idle_seconds": 60, "max_channels_per_engine": 8}
GLOBAL_FILE = "warm-engines.json"
HOME_NAME = "home-rs"
HOOK_SCRIPT = Path(__file__).with_name("vibe_hook_rs.py")
ENGINES = ("app-server", "run-server")
DEFAULT_ENGINE = "run-server"  # a file written before the app-server mode keeps its behaviour
DEFAULT_WARM_S = 600
MIN_WARM_S = 60
DEFAULT_MAX_WARM = 3
DEFAULT_EVICT_IDLE_S = 60  # an engine used less than this ago is in a conversation: never evicted
DEFAULT_MAX_CHANNELS = 8  # concurrent requests on one app-server; beyond, vibe -p
EVICT_WAIT_S = 8.0  # a request waits that long for an evicted engine's slot, then runs in vibe -p mode
MAX_SERVER_AGE_S = 4 * 3600  # an idle server older than this is stopped; the next request starts a new one
FAILURES_BEFORE_PAUSE = 3  # consecutive failures: vibe -p for PAUSE_S
PAUSE_S = 600
STATS_EVERY_S = 300

SANDBOX_PYTHON = "/usr/bin/python3"  # declared to Vibe as the helper's interpreter; never run
# Vibe 3.2.1 sandbox requests, audited 2026-12-05 on a real run: the project-config probe,
# and the skills scan through the tool helper (bootstrap below, by hash). Nothing else is expected.
PROJECT_SCAN = 'for source in .vibe/*; do if [ -e "$source" ]; then echo "$source"; fi; done'
HELPER_BOOTSTRAP_SHA256 = "b8bd1a47006e1ac5e4ef81d298204c18ec08f6a11015e312fef405a0a17bbc8d"
SKILLS_NONE = json.dumps({"ok": False, "error": "Hermes: no skills in this sandbox"})
_B64URL = re.compile(r"[A-Za-z0-9_-]+={0,2}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PROMPT_FILE = re.compile(r"hermes-([0-9a-f]{12})([0-9a-f]{12})\.(md|toml)")


def spawn(target, *args, name: str) -> None:
    """Start a daemon thread in a copy of the caller's context: Hermes routes a profile's log lines (and
    resolves its scope) by context variables, which a plain thread does not inherit."""
    threading.Thread(target=contextvars.copy_context().run, args=(target, *args), name=name, daemon=True).start()


# ── Settings ─────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    engine: str = DEFAULT_ENGINE
    warm_s: float = DEFAULT_WARM_S
    max_warm: int = DEFAULT_MAX_WARM
    evict_idle_s: float = DEFAULT_EVICT_IDLE_S
    max_channels: int = DEFAULT_MAX_CHANNELS


def root_state_dir(ctx: Any) -> Path:
    """The default profile's state directory: shared by all profiles (warm-engine slots)."""
    home = ctx.home
    return (home.parent.parent if home.parent.name == "profiles" else home) / vc.STATE_DIR_NAME


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {type(exc).__name__}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not an object")
    return data


def _number(value: Any, low: float, high: float, *, integer: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        return False
    return low <= value <= high


def load_settings(ctx: Any) -> Settings:
    """The profile's opt-in. A file that cannot be read or has a wrong value turns warm mode off."""
    try:
        own, shared = _read_json(ctx.state_dir / CONFIG_FILE), _read_json(root_state_dir(ctx) / GLOBAL_FILE)
        warm, cap = own.get("warm_seconds", DEFAULT_WARM_S), shared.get("max_warm_engines", DEFAULT_MAX_WARM)
        evict = shared.get("evict_after_idle_seconds", DEFAULT_EVICT_IDLE_S)
        channels = shared.get("max_channels_per_engine", DEFAULT_MAX_CHANNELS)
        engine = own.get("engine", DEFAULT_ENGINE)
        if own.get("enabled") not in (True, False, None) or engine not in ENGINES \
                or not _number(warm, MIN_WARM_S, 3600) or not _number(cap, 0, 32, integer=True) \
                or not _number(evict, 0, 3600) or not _number(channels, 1, 16, integer=True):
            raise ValueError("enabled must be a boolean, engine app-server or run-server, warm_seconds 60..3600, "
                             "max_warm_engines 0..32, evict_after_idle_seconds 0..3600, "
                             "max_channels_per_engine 1..16")
    except ValueError as exc:
        vc.logger.warning("%s: warm-engine settings ignored (vibe -p mode): %s", vc.LABEL, exc)
        return Settings()
    return Settings(enabled=own.get("enabled") is True, engine=engine, warm_s=float(warm), max_warm=cap,
                    evict_idle_s=float(evict), max_channels=channels)


# ── Warm-engine slots (pod-wide) ─────────────────────────────────────────────────────────────────

def _slots_dir(ctx: Any) -> Path:
    return root_state_dir(ctx) / "warm-slots"


def acquire_slot(ctx: Any, max_warm: int) -> tuple[int, int] | None:
    """A free warm-engine slot: (descriptor, index). The slot is the ``flock`` on
    ``warm-slots/<n>.lock``, held as long as the descriptor (all profiles and processes of the pod)."""
    slots = _slots_dir(ctx)
    root_state_dir(ctx).mkdir(mode=0o700, exist_ok=True)  # a fresh install has no shared state dir yet
    with contextlib.suppress(FileExistsError):
        slots.mkdir(mode=0o700)
    for index in range(max_warm):
        try:
            fd = os.open(slots / f"{index}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        with contextlib.suppress(FileNotFoundError):  # a request left for the previous holder
            os.unlink(slots / f"{index}.evict")
        return fd, index
    return None


def _slot_held(path: Path) -> bool:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def warm_engines(ctx: Any) -> int:
    """Slots held right now, all profiles and processes of the pod."""
    with contextlib.suppress(OSError):
        slots = _slots_dir(ctx)
        return sum(1 for name in os.listdir(slots) if name.endswith(".lock") and _slot_held(slots / name))
    return 0


def write_slot_state(ctx: Any, index: int, state: dict[str, Any]) -> None:
    """What other profiles read to choose an engine to evict: its profile, last use, live requests."""
    with contextlib.suppress(OSError):
        vc._write_atomic(_slots_dir(ctx) / f"{index}.json", json.dumps(state, sort_keys=True))


def slot_states(ctx: Any, max_warm: int) -> list[dict[str, Any]]:
    """The published state of every held slot."""
    slots, states = _slots_dir(ctx), []
    for index in range(max_warm):
        if not _slot_held(slots / f"{index}.lock"):
            continue
        with contextlib.suppress(OSError, ValueError):
            fd = os.open(slots / f"{index}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            with os.fdopen(fd, "rb") as fh:
                state = json.loads(fh.read(4096))
            if isinstance(state, dict):
                states.append({**state, "index": index})
    return states


def evict_and_acquire(ctx: Any, settings: Settings) -> tuple[tuple[int, int] | None, str]:
    """No free slot: ask the least recently used idle engine to stop, and take its slot. The holder decides
    (it never stops with a request in progress, or one used less than ``evict_after_idle_seconds`` ago).
    An engine of the same profile is a candidate too: it is never this pool's own (that one would have been
    reused), but another process's, or the previous copy of the plugin after a reload, which would otherwise
    keep its slot until its idle stop. Returns (slot or None, what happened)."""
    now = time.time()
    candidates = [s for s in slot_states(ctx, settings.max_warm)
                  if s.get("busy") == 0
                  and isinstance(s.get("last_used"), (int, float)) and now - s["last_used"] >= settings.evict_idle_s]
    if not candidates:
        return None, "no_warm_slot"
    victim = min(candidates, key=lambda s: s["last_used"])
    request = _slots_dir(ctx) / f"{victim['index']}.evict"
    with contextlib.suppress(OSError):
        vc._write_atomic(request, json.dumps({"at": now, "by": str(ctx.home)}))
    deadline = time.monotonic() + EVICT_WAIT_S
    try:
        while time.monotonic() < deadline:
            slot = acquire_slot(ctx, settings.max_warm)
            if slot is not None:
                return slot, "evicted"
            time.sleep(0.1)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(request)  # not taken in time: the holder must not act on it later
    return None, "evict_timeout"


def eviction_requested(ctx: Any, index: int) -> bool:
    with contextlib.suppress(OSError, ValueError, TypeError):
        fd = os.open(_slots_dir(ctx) / f"{index}.evict", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as fh:
            at = json.loads(fh.read(4096)).get("at")
        return isinstance(at, (int, float)) and time.time() - at <= EVICT_WAIT_S + 2
    return False


def release_slot(ctx: Any, slot: int, index: int) -> None:
    """Give a slot back: its published state and any pending eviction request go first."""
    for leftover in (f"{index}.json", f"{index}.evict"):
        with contextlib.suppress(OSError):
            os.unlink(_slots_dir(ctx) / leftover)
    with contextlib.suppress(OSError):
        os.close(slot)


# ── Processes ────────────────────────────────────────────────────────────────────────────────────

def _proc_table() -> list[tuple[int, int, int, list[str]]]:
    return vc._proc_table()


def kill_session(sid: int) -> None:
    vc.kill_session(sid)


def _wait_exit_unreaped(pid: int, timeout: float) -> None:
    vc.wait_exit_unreaped(pid, timeout)


def session_usage(sid: int) -> tuple[float, float]:
    """(CPU seconds, resident MiB) of the live processes of session ``sid``, their reaped children
    included in the CPU time."""
    tick, page = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
    cpu = rss = 0.0
    for pid, _ppid, session, rest in _proc_table():
        if session == sid:
            cpu += sum(int(rest[i]) for i in (11, 12, 13, 14)) / tick
            with contextlib.suppress(OSError, ValueError, IndexError):
                with open(f"/proc/{pid}/statm", encoding="ascii") as fh:
                    rss += int(fh.read().split()[1]) * page / 2**20
    return cpu, rss


def server_env(home: Path, command: str, server_dir: Path, credentials: dict[str, str]) -> dict[str, str]:
    """The filtered environment of a warm engine: ``vibe -p``'s allowlist and credentials, no per-run
    capture or model (the hook finds each run from its sandbox workspace under ``HERMES_VIBE_RS_DIR``)."""
    env = vc.build_child_env(home, command, run=server_dir, model="", credentials=credentials)
    env.pop("HERMES_VIBE_CAPTURE", None)
    env.pop("HERMES_VIBE_MODEL", None)
    env["HERMES_VIBE_RS_DIR"] = str(server_dir)
    return env


# ── Sandbox socket ───────────────────────────────────────────────────────────────────────────────

def _skills_request_ok(blob: str, workspace: str) -> bool:
    """The skills-scan request decodes (bounded) to an object whose roots are this run's workspace."""
    if len(blob) > 64 * 1024 or not _B64URL.fullmatch(blob):
        return False
    try:
        inflater = zlib.decompressobj()
        data = inflater.decompress(base64.urlsafe_b64decode(blob), 1 << 20)
        request = json.loads(data) if not inflater.unconsumed_tail else None
    except (ValueError, zlib.error):
        return False
    roots = request.get("roots") if isinstance(request, dict) else None
    return isinstance(roots, list) and all(root == workspace for root in roots)


def classify_sandbox_command(params: dict[str, Any], workspace: str) -> str:
    """Name of an audited sandbox request (``project-scan``, ``skills-scan``) or ``unknown``. Only
    used to pick a canned answer: nothing is ever executed, whatever the command looks like."""
    command, cwd = params.get("command"), params.get("cwd")
    if not isinstance(command, str) or len(command) > 256 * 1024:
        return "unknown"
    if command == PROJECT_SCAN and cwd == workspace:
        return "project-scan"
    try:
        argv = shlex.split(command)
    except ValueError:
        return "unknown"
    if (cwd == "/" and len(argv) == 8 and shlex.join(argv) == command and argv[0] == SANDBOX_PYTHON
            and argv[1:3] == ["-I", "-c"] and hashlib.sha256(argv[3].encode()).hexdigest() == HELPER_BOOTSTRAP_SHA256
            and _HEX64.fullmatch(argv[4]) and argv[5] == "skills-scan" and argv[6] == "--request-base64"
            and _skills_request_ok(argv[7], workspace)):
        return "skills-scan"
    return "unknown"


def _make_run_socket():
    """The request socket, built on ``vc.AgentSocket`` once the provider module is known."""

    class RunSocket(vc.AgentSocket):
        """A request's socket: Hermes' tools, as in ``vibe -p``, plus a sandbox that runs nothing."""

        def __init__(self, path: Path, tools: list[dict[str, Any]], workspace: str):
            self.workspace = workspace
            self.sandbox: list[str] = []
            super().__init__(path, tools)

        def _reply(self, method: Any, params: dict[str, Any]) -> dict[str, Any]:
            if method == "agent/initialize" and params.get("protocolVersion") == 2:
                with self._lock:
                    if self.initialized:
                        self.unexpected.append("agent/initialize (again)")
                    self.initialized = True
                    self.marks.setdefault("init", time.monotonic())
                return {"result": {"protocolVersion": 2, "workspace": self.workspace, "python": SANDBOX_PYTHON,
                                   "tools": self.tools}}
            if method == "sandbox/execute":
                op = classify_sandbox_command(params, self.workspace)
                with self._lock:
                    self.sandbox.append(op)
                    if op == "unknown":
                        self.unexpected.append("sandbox/execute (unknown command)")
                if op == "skills-scan":
                    return {"result": {"exitCode": 0, "stdout": SKILLS_NONE, "stderr": ""}}
                if op == "unknown":  # not refused and carried on: the run stops here (documented abort)
                    return {"error": {"code": vc.ABORT_CODE, "message": "Hermes: unexpected sandbox request"}}
                return {"result": {"exitCode": 126, "stdout": "", "stderr": "Hermes: this sandbox runs nothing."}}
            if method == "sandbox/readFile":
                with self._lock:
                    self.sandbox.append("readFile")
                return {"result": {"contentBase64": None}}
            return super()._reply(method, params)

    return RunSocket


RunSocket: Any = None


# ── Per-request files ────────────────────────────────────────────────────────────────────────────

def model_config(base: dict[str, Any], model: str, thinking: str) -> dict[str, Any]:
    config = dict(base)
    config.update({"active_model": model,
                   "models": [{"name": model, "provider": "mistral", "alias": model, "thinking": thinking}]})
    return config


def write_agent_files(home: Path, prompt_id: str, system_text: str) -> list[Path]:
    """The request's system prompt and agent profile in the engine's home (removed after the request)."""
    files = [home / "prompts" / f"{prompt_id}.md", home / "agents" / f"{prompt_id}.toml"]
    for sub in ("prompts", "agents"):
        (home / sub).mkdir(mode=0o700, exist_ok=True)
    vc._write_atomic(files[0], system_text)
    vc._write_atomic(files[1], f'display_name = "Hermes"\ndescription = "Hermes request"\n'
                               f'system_prompt_id = "{prompt_id}"\n')
    return files


def sweep_prompt_files(home: Path, runs: Path, *, exclude: str | None, only: str | None = None) -> None:
    """Remove the per-run system prompts and agent files of servers that are gone (``only``: of that
    server). Names are checked; entries are unlinked through the directory, never followed."""
    for sub in ("prompts", "agents"):
        with contextlib.suppress(OSError), vc._open_dir(home, sub) as fd:
            for name in os.listdir(fd):
                match = _PROMPT_FILE.fullmatch(name)
                if not match or match.group(1) == exclude:
                    continue
                if only is not None and match.group(1) != only:
                    continue
                if only is None and os.path.lexists(runs / match.group(1)):
                    continue
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=fd)


def remove_run_dir(ctx: Any, path: Path, export: Any, extra: set[str] = frozenset()) -> None:
    """A run's directory and its Vibe session files, through the directory, never followed."""
    sessions = vc.run_session_ids(path, export) | {s for s in extra if s and vc.SESSION_ID_RE.fullmatch(s)}
    vc.remove_sessions(ctx.state_dir / vc.SESSIONS_DIR_NAME, sessions)
    with contextlib.suppress(OSError), vc._open_dir(path.parent) as fd:
        vc._remove_entry(fd, path.name, path.parent)


def no_model_call(path: Path) -> bool:
    """No ``pre_llm`` hook ran for this run: Vibe calls the model only after that (strict) hook."""
    if not path.is_dir():
        return False  # nothing left to prove it
    try:
        names = os.listdir(path / "captures")
    except OSError:
        return False
    return not any("pre_llm" in name for name in names)


# ── Failure policy (per profile, per loaded copy of the plugin) ──────────────────────────────────

class Health:
    """Consecutive failures pause warm mode (``vibe -p`` for ``PAUSE_S``); a safety breach disables it."""

    def __init__(self, label: str) -> None:
        self.label = label
        self._lock = threading.RLock()
        self._disabled: dict[Path, str] = {}
        self._paused: dict[Path, float] = {}
        self._streak: dict[Path, int] = {}
        self._counters: dict[Path, dict[str, int]] = {}

    def refusal(self, ctx: Any) -> str | None:
        with self._lock:
            if ctx.home in self._disabled:
                return f"{self.label}_disabled"
            if self._paused.get(ctx.home, 0) > time.monotonic():
                return f"{self.label}_paused"
        return None

    def disable(self, ctx: Any, why: str) -> bool:
        with self._lock:
            first = ctx.home not in self._disabled
            self._disabled[ctx.home] = why
        if first:
            vc.logger.error("%s: %s mode SWITCHED OFF for %s (vibe -p from now on, until the plugin is "
                            "reloaded): %s", vc.LABEL, self.label, ctx.home, why)
        return first

    def is_disabled(self, ctx: Any) -> bool:
        return ctx.home in self._disabled

    def failure(self, ctx: Any) -> None:
        key = ctx.home
        with self._lock:
            self._streak[key] = self._streak.get(key, 0) + 1
            self._count_locked(key, "failures")
            if self._streak[key] >= FAILURES_BEFORE_PAUSE:
                self._paused[key] = time.monotonic() + PAUSE_S
                self._streak[key] = 0
                vc.logger.warning("%s: %s %s failures in a row for %s: vibe -p mode for %ss.", vc.LABEL,
                                  FAILURES_BEFORE_PAUSE, self.label, key, PAUSE_S)

    def success(self, ctx: Any) -> None:
        with self._lock:
            self._streak[ctx.home] = 0

    def count(self, ctx: Any, name: str) -> None:
        with self._lock:
            self._count_locked(ctx.home, name)

    def _count_locked(self, key: Path, name: str) -> None:
        counters = self._counters.setdefault(key, {"failures": 0, "fallbacks": 0})
        counters[name] = counters.get(name, 0) + 1

    def profile_counters(self, ctx: Any) -> dict[str, int]:
        with self._lock:
            counters = dict(self._counters.get(ctx.home, {"failures": 0, "fallbacks": 0}))
        return {f"profile_{k}": v for k, v in counters.items()}


class Metrics:
    """Per-profile counters and latency percentiles of this process, from the run lines and the engines,
    written to ``<profile>/vibe-cli/vibe-cli-metrics.json``. Numbers only: never a prompt, answer or
    reasoning text. Percentiles are over the last ``WINDOW`` runs of each kind."""

    WINDOW = 500
    LATENCIES = ("first_reasoning_ms", "first_text_ms", "total_ms", "interrupt_ms")
    CORE = ("runs_as", "runs_p", "status_ok", "status_error",
            "calls_started", "calls_finished", "calls_cancelled", "calls_failed",
            "calls_tokens_measured", "calls_tokens_unknown",
            "input_tokens_cached", "input_tokens_uncached", "output_tokens",
            "fallbacks_vibe_p", "no_warm_slot", "channel_saturated", "engine_crashes",
            "error_native_tool", "error_stream_native_tool")
    # Requests in a row that wanted a warm engine and ran in vibe -p for want of one (no slot, all
    # channels busy, mode paused): from this many, the profile is reported as starved.
    STARVED_AFTER = 20
    WANTED_WARM = ("no_warm_slot", "as_saturated", "app-server_paused", "evict_timeout")

    def __init__(self) -> None:
        self.tag = secrets.token_hex(3)
        self._lock = threading.Lock()
        self._profiles: dict[Path, dict[str, Any]] = {}

    def _profile(self, ctx: Any) -> dict[str, Any]:
        return self._profiles.setdefault(ctx.home, {
            "since": int(time.time()), "counters": dict.fromkeys(self.CORE, 0),
            "samples": {k: [] for k in self.LATENCIES},
            "engine": {}, "warm": {"last_warm_run_at": None, "starved_streak": 0, "starved_since": None}})

    def count(self, ctx: Any, name: str, n: int = 1) -> None:
        with self._lock:
            counters = self._profile(ctx)["counters"]
            counters[name] = counters.get(name, 0) + n

    def run(self, ctx: Any, *, mode: str, status: str, reason: str, fallback: str, steps: Any, usage: dict[str, Any],
            latencies: dict[str, Any], model_calls: tuple[int, int] | None = None) -> None:
        def tokens(key: str) -> int:
            value = usage.get(key)
            return value if isinstance(value, int) and value >= 0 else 0
        cached, total_in, output = tokens("cached_input_tokens"), tokens("input_tokens"), tokens("output_tokens")
        if model_calls is None:  # no captures to read: the export's steps
            n = steps if isinstance(steps, int) and steps > 0 else 0
            model_calls = (n, n)
        started, finished = model_calls
        unfinished = max(0, started - finished)
        cancelled = reason in ("cancelled", "stream_closed")
        measured = total_in > 0 or output > 0
        report = None
        with self._lock:
            profile = self._profile(ctx)
            c = profile["counters"]
            for name, n in ((f"runs_{mode}", 1), (f"status_{status}", 1),
                            ("calls_started", started), ("calls_finished", finished),
                            ("calls_cancelled" if cancelled else "calls_failed", unfinished),
                            ("calls_tokens_measured" if measured else "calls_tokens_unknown", started),
                            ("input_tokens_cached", cached), ("input_tokens_uncached", max(0, total_in - cached)),
                            ("output_tokens", output)):
                c[name] = c.get(name, 0) + n
            if status != "ok":
                c[f"error_{reason}"] = c.get(f"error_{reason}", 0) + 1
            if fallback not in ("-", "", None):
                c["fallbacks_vibe_p"] += 1
                c[f"fallback_{fallback}"] = c.get(f"fallback_{fallback}", 0) + 1
                c["no_warm_slot"] += fallback == "no_warm_slot"
            warm = profile["warm"]
            if mode in ("as", "rs"):
                warm.update(last_warm_run_at=int(time.time()), starved_streak=0, starved_since=None)
            elif fallback in self.WANTED_WARM:
                warm["starved_streak"] = warm.get("starved_streak", 0) + 1
                warm["starved_since"] = warm.get("starved_since") or int(time.time())
                if warm["starved_streak"] % (self.STARVED_AFTER * 5) == self.STARVED_AFTER:
                    report = dict(warm)
            for key, value in latencies.items():
                if isinstance(value, int) and key in profile["samples"]:
                    window = profile["samples"][key]
                    window.append(value)
                    del window[:-self.WINDOW]
        if report is not None:
            vc.logger.warning("%s: profile %s has had no warm engine for %s requests in a row (since %s, last "
                              "warm run %s): raise max_warm_engines or reduce the active profiles.", vc.LABEL,
                              ctx.home, report["starved_streak"], report["starved_since"], report["last_warm_run_at"])
        self.write(ctx)

    def engine(self, ctx: Any, snap: dict[str, Any]) -> None:
        with self._lock:
            engine = self._profile(ctx)["engine"]
            engine.update(cpu_s=snap.get("cpu_s"), rss_mib=snap.get("rss_mib"), live_channels=snap.get("live_channels"))
            engine["rss_mib_peak"] = max(engine.get("rss_mib_peak") or 0, snap.get("rss_mib") or 0)
        self.write(ctx)

    def summary(self, ctx: Any) -> dict[str, Any]:
        def stats(values: list[int]) -> dict[str, Any]:
            if not values:
                return {"n": 0}
            ordered = sorted(values)
            pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
            return {"n": len(ordered), "p50": pick(0.5), "p95": pick(0.95), "max": ordered[-1]}
        with self._lock:
            profile = self._profile(ctx)
            return {"since": profile["since"], "pid": os.getpid(), "counters": dict(sorted(profile["counters"].items())),
                    "latency_ms": {k: stats(v) for k, v in profile["samples"].items()},
                    "engine": dict(profile["engine"]), "warm": dict(profile["warm"])}

    def write(self, ctx: Any) -> None:
        with contextlib.suppress(OSError, AttributeError):
            # One file per loaded copy of the plugin: after a hot reload, the old and the new module of the
            # same process each keep counting (a reader sums the files); housekeeping removes dead pids.
            vc._write_atomic(ctx.state_dir / f"vibe-cli-metrics.{os.getpid()}.{self.tag}.json",
                             json.dumps(self.summary(ctx), sort_keys=True))


METRICS = Metrics()


def setup(module: Any) -> None:
    global vc, RunSocket
    vc = module
    RunSocket = _make_run_socket()
