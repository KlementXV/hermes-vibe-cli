"""App-server mode of the ``vibe-cli`` provider (opt-in per profile: ``"engine": "app-server"`` in
``run-server.json``): real streaming of the reasoning and the answer, on an engine that stays warm.

Documented interface only (docs/reference/app-server-protocol.md, docs/programmatic-mode.md); Vibe is not
patched. ``vibe run-server`` is a pool of ``vibe-app-server --cli-plugins --multiplex`` processes that
its Rust client drives over multiplexed channels; this module is that client, minus the pool:

* One ``vibe-app-server --cli-plugins --multiplex`` per profile and per Hermes process, in the profile's
  Vibe home ``home-rs`` (managed ``config.toml``, the profile's credentials from Hermes, hook ``vibe_hook_rs.py``),
  with the filtered environment of ``vibe -p``. It holds a pod-wide warm-engine slot (``vibe_engine``:
  limit, LRU eviction, TTL ``warm_seconds``, maximum age) and at most ``max_channels_per_engine``
  requests at once. It stays warm because its input stays open: no keepalive run.
* One request = one channel, opened with the run id, the request's agent socket (``RunSocket``: Hermes'
  tools, a sandbox that runs nothing) and the request's model config, then the very sequence of the
  Rust headless client: ``initialize``, ``session/start`` (``maxTurns`` 1, headless, every Vibe tool
  off), ``session/ready/wait``, ``config/effective/read``, ``turn/start``, ``turn/completed``,
  ``runtime/read``, ``session/stop``. The run's outcome is derived exactly as the Rust client derives
  it, a second assistant message stops the turn as ``turn_limit`` (its ``TurnCounter``), and the result
  goes through the same ``interpret_run`` as ``vibe -p``: one model call (hooks), the model and thinking
  level checked, tool calls from the ``post_llm`` capture (ids kept), abort at the first ``tools/call``.
* Streaming: the reasoning (``history`` entries of type ``reasoning``) and the answer (assistant
  ``message`` entries) are forwarded as Vibe publishes them (``history/entryAdded`` then
  ``history/entryUpdated`` ``append`` patches). At the end, the authoritative answer (``post_llm``)
  must extend the streamed text (only the rest is sent); a discarded generation, a second assistant
  message or a mismatch after something was shown, and any error after the first fragment (reasoning
  included), fail the call as ``stream_*``: never retried, never replayed in ``vibe -p``.
* Fallback to ``vibe -p`` only before anything was shown and when the request certainly never reached
  the model (no ``pre_llm`` hook ran): no slot, saturated engine, engine start or protocol failure.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import queue
import secrets
import shutil
import subprocess
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Iterator

vc: Any = None  # the vibe_cli module, set by setup()
eng: Any = None  # vibe_engine, set by setup()

APP_SERVER_ENV_VAR = "HERMES_VIBE_APP_SERVER"  # the engine's program (tests); default: next to ``vibe``
APP_SERVER_NAME = "vibe-app-server"
APP_SERVER_ARGS = ("--cli-plugins", "--multiplex")  # as ``vibe run-server`` starts its app-servers
EXPECTED_SERVER = {"name": "vibe-app-server", "version": "3.2.1"}
INIT_TIMEOUT_S = 90.0  # first channel of a cold engine: ~2 s boot
RPC_TIMEOUT_S = 60.0
INTERRUPT_WAIT_S = 15.0
CLOSE_ACK_S = 20.0
WARM_INIT_S = 0.5  # channel initialize: ~2 ms on a live app-server
TEXT_PATH = "/content/0/text"
REASONING_PATH = "/text"


class Lost(Exception):
    """The app-server or the channel went away."""


class RunFailed(Exception):
    """A request that failed before anything was shown. ``fallback_ok``: certainly never reached the model."""

    def __init__(self, error: Exception, fallback_ok: bool):
        super().__init__(str(error))
        self.error, self.fallback_ok = error, fallback_ok


def app_server_program(command: str) -> str:
    override = os.getenv(APP_SERVER_ENV_VAR, "").strip()
    if override:
        return override
    resolved = shutil.which(command) or command
    sibling = Path(resolved).resolve().parent / APP_SERVER_NAME
    return str(sibling) if sibling.exists() else APP_SERVER_NAME


# ── One app-server ───────────────────────────────────────────────────────────────────────────────

class AppServer:
    def __init__(self, pool: "Pool", ctx: Any, home: Path, command: str, settings: Any, slot: tuple[int, int],
                 credentials: dict[str, str]):
        self.pool, self.ctx, self.home, self.settings = pool, ctx, home, settings
        self.credentials_id = vc.credentials_fingerprint(credentials)
        self.slot, self.slot_index = slot
        try:
            self.dir, self._dir_lock = vc.new_run_dir(ctx)
        except BaseException:
            eng.release_slot(ctx, *slot)
            raise
        self.id = self.dir.name
        self.started = self.last_used = time.monotonic()
        self._lock = threading.Lock()
        self._write = threading.Lock()
        self._channels: dict[str, queue.Queue] = {}
        self._reserved = 0
        self._ids = itertools.count(1)
        self._wake = threading.Event()
        self.closing = self.dead = self._stopped = False
        self.counters = {"requests": 0, "cold": 0, "reuses": 0, "saturated": 0, "lost": 0}
        self._last_stats = self.started
        self.proc: subprocess.Popen[bytes] | None = None
        try:
            for sub in ("work", "tmp"):
                (self.dir / sub).mkdir(mode=0o700, exist_ok=True)
            env = eng.server_env(home, command, self.dir, credentials)
            env["MALLOC_ARENA_MAX"] = "2"  # as vibe run-server starts its app-servers
            program = app_server_program(command)
            with open(self.dir / "stderr.txt", "wb") as err:
                self.proc = subprocess.Popen([program, *APP_SERVER_ARGS], stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE, stderr=err, cwd=self.dir / "work", env=env,
                                             close_fds=True, pass_fds=(self._dir_lock,), start_new_session=True)
        except BaseException:
            self._stop("start failed")
            raise
        self.base_config = tomllib.loads(vc.render_managed_config())
        eng.spawn(self._read, name="vibe-as-read")
        eng.spawn(self._supervise, name="vibe-as-supervise")
        self._publish()
        vc.logger.info("%s app-server start srv=%s pid=%s slot=%s warm_engines=%s", vc.LABEL, self.id,
                       self.proc.pid, self.slot_index, eng.warm_engines(ctx))

    # transport --------------------------------------------------------------------------------
    def _read(self) -> None:
        reason = "output closed"
        try:
            while True:
                line = self.proc.stdout.readline(1 << 24)
                if not line:
                    break
                now = time.monotonic()
                frame = json.loads(line)
                if not isinstance(frame, dict):
                    raise ValueError("not an object")
                with self._lock:
                    q = self._channels.get(str(frame.get("channelId")))
                if q is not None:
                    message = frame.get("message")
                    q.put((now, message if isinstance(message, dict) else None, frame.get("error") or "closed"))
        except (OSError, ValueError) as exc:
            reason = f"protocol: {type(exc).__name__}"
        self._died(reason)

    def _died(self, reason: str) -> None:
        with self._lock:
            if self.dead:
                return
            self.dead = True
            crashed = not self._stopped  # not our own stop: the engine exited or broke its protocol
            waiting = list(self._channels.values())
            if waiting:
                self.counters["lost"] += len(waiting)
        if crashed:
            eng.METRICS.count(self.ctx, "engine_crashes")
            self.pool.health.failure(self.ctx)  # one failure per death, whatever the requests it carried
        # Nothing of the engine outlives this point: its whole session is killed, then reaped.
        if self.proc is not None and self.proc.returncode is None:
            eng.kill_session(self.proc.pid)
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=10)
        if self.proc is not None:
            with contextlib.suppress(OSError, ValueError):
                self.proc.stdin.close()
        for q in waiting:
            q.put((time.monotonic(), None, "lost"))
        if not self.closing:
            vc.logger.warning("%s app-server srv=%s died: %s", vc.LABEL, self.id, reason)
        self._wake.set()

    def send(self, channel: str, message: dict[str, Any] | None, open_: dict[str, Any] | None = None) -> None:
        frame: dict[str, Any] = {"channelId": channel, "message": message}
        if open_ is not None:
            frame["open"] = open_
        data = (json.dumps(frame, ensure_ascii=False) + "\n").encode()
        with self._lock:
            if self.dead:
                raise Lost("app-server is gone")
        try:
            with self._write:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
        except (OSError, ValueError):
            self._died("input closed")
            raise Lost("app-server input closed") from None

    def retire(self, why: str) -> None:
        """No new request: the engine stops once its requests are done (``_supervise``)."""
        with self._lock:
            if self.closing or self.dead:
                return
            self.closing = True
        vc.logger.info("%s app-server srv=%s retired: %s", vc.LABEL, self.id, why)
        self._wake.set()

    # channels ---------------------------------------------------------------------------------
    def reserve(self) -> bool:
        """For a new request: False when the engine is stopping or has no free channel."""
        with self._lock:
            if self.dead or self.closing:
                return False
            if len(self._channels) + self._reserved >= self.settings.max_channels:
                self.counters["saturated"] += 1
                eng.METRICS.count(self.ctx, "channel_saturated")
                return False
            self._reserved += 1
            self.last_used = time.monotonic()
            self.counters["requests"] += 1
        self._publish()
        return True

    def open_channel(self) -> tuple[str, queue.Queue]:
        with self._lock:
            if self.dead:
                raise Lost("app-server is gone")  # the reservation stays: release(None) gives it back
            self._reserved -= 1
            cid = str(next(self._ids))
            q: queue.Queue = queue.Queue()
            self._channels[cid] = q
        return cid, q

    def release(self, cid: str | None) -> None:
        with self._lock:
            if cid is None:
                self._reserved -= 1
            else:
                self._channels.pop(cid, None)
            self.last_used = time.monotonic()
        self._publish()
        self._wake.set()

    def note_engine(self, warm: bool) -> None:
        with self._lock:
            self.counters["reuses" if warm else "cold"] += 1

    def _publish(self) -> None:
        """The slot's state, for the eviction choice of other profiles."""
        with self._lock:
            if self._stopped:
                return
            state = {"home": str(self.ctx.home), "srv": self.id, "engine": "app-server",
                     "busy": len(self._channels) + self._reserved,
                     "last_used": time.time() - (time.monotonic() - self.last_used)}
        eng.write_slot_state(self.ctx, self.slot_index, state)

    # supervision ------------------------------------------------------------------------------
    def _supervise(self) -> None:
        next_settings = 0.0
        while True:
            self._wake.wait(1.0)
            self._wake.clear()
            now = time.monotonic()
            if not self.dead and self.proc.poll() is not None:  # its children may keep the output open
                self._died(f"exited with {self.proc.returncode}")
            if now >= next_settings:  # opt-out, engine switch and warm time apply without a restart
                self.settings = eng.load_settings(self.ctx)
                next_settings = now + 10
            asked = eng.eviction_requested(self.ctx, self.slot_index)
            with self._lock:
                busy = bool(self._channels or self._reserved)
                idle = now - self.last_used > self.settings.warm_s
                evicted = asked and not busy and now - self.last_used >= self.settings.evict_idle_s
                off = not self.settings.enabled or self.settings.engine != "app-server" \
                    or self.pool.health.is_disabled(self.ctx)
                retired = self.closing
                stop = self.dead or (not busy and (retired or idle or evicted or off
                                                   or now - self.started > eng.MAX_SERVER_AGE_S))
                if stop:
                    self.closing = True
            if stop:
                self._stop("gone" if self.dead else "retired" if retired else "idle" if idle
                           else "evicted" if evicted else "disabled" if off else "age")
                return
            if now - self._last_stats >= eng.STATS_EVERY_S:
                self._last_stats = now
                self.log_stats("stats")

    def snapshot(self) -> dict[str, Any]:
        cpu, rss = eng.session_usage(self.proc.pid) if self.proc is not None and not self.dead else (0.0, 0.0)
        with self._lock:
            live = len(self._channels)
            counters = dict(self.counters)
        return {"srv": self.id, "pid": self.proc.pid if self.proc else None,
                "uptime_s": int(time.monotonic() - self.started), "live_channels": live, **counters,
                "cpu_s": round(cpu, 2), "rss_mib": round(rss, 1)}

    def log_stats(self, what: str, snap: dict[str, Any] | None = None) -> None:
        snap = snap or self.snapshot()
        snap.update(self.pool.health.profile_counters(self.ctx), warm_engines=eng.warm_engines(self.ctx))
        eng.METRICS.engine(self.ctx, snap)
        vc.logger.info("%s app-server %s %s", vc.LABEL, what, " ".join(f"{k}={v}" for k, v in snap.items()))
        with contextlib.suppress(OSError):
            vc._write_atomic(self.ctx.state_dir / "app-server-metrics.json",
                             json.dumps({"event": what, "at": int(time.time()), **snap}, sort_keys=True))

    def stop(self, reason: str) -> None:
        with self._lock:
            self.closing = True
        self._stop(reason)

    def _stop(self, reason: str) -> None:
        """Stop the engine (end of input: it closes every channel and exits), remove what it left. Once."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = self.closing = True
        snap = self.snapshot() if self.proc is not None else None
        if self.proc is not None and not self.dead:
            with contextlib.suppress(OSError, ValueError), self._write:
                self.proc.stdin.close()
            vc.wait_exit_unreaped(self.proc.pid, 20)
        self._died(reason)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:  # the requests of lost channels clean up their own runs first
            with self._lock:
                if not self._channels and self._reserved <= 0:
                    break
            time.sleep(0.1)
        try:
            vc.remove_sessions(self.ctx.state_dir / vc.SESSIONS_DIR_NAME, vc.run_session_ids(self.dir, None))
            eng.sweep_prompt_files(self.home, self.ctx.state_dir / "runs", exclude=None, only=self.id)
            with contextlib.suppress(OSError), vc._open_dir(self.dir.parent) as fd:
                vc._remove_entry(fd, self.dir.name, self.dir.parent)
        finally:
            with contextlib.suppress(OSError):
                os.close(self._dir_lock)
            self.pool.released(self)
            eng.release_slot(self.ctx, self.slot, self.slot_index)
        if snap is not None:
            self.log_stats(f"stop reason={reason}", snap)


# ── Pool (one per loaded copy of the plugin, i.e. per profile and process) ──────────────────────

class Pool:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._servers: dict[Path, AppServer] = {}
        self._starting: dict[Path, threading.Lock] = {}
        self.health = eng.Health("app-server")

    def get(self, ctx: Any, home: Path, command: str, settings: Any,
            credentials: dict[str, str]) -> tuple[AppServer | None, str, bool]:
        """(the profile's engine with a reserved channel, "-", fresh) or (None, reason for vibe -p, False).
        An engine started with other credentials (key or endpoint changed) is retired: it finishes its
        requests and stops, and a new one starts with the current credentials."""
        key = ctx.home
        refusal = self.health.refusal(ctx)
        if refusal:
            return None, refusal, False
        with self._lock:
            starting = self._starting.setdefault(key, threading.Lock())
        with starting:  # one start per profile at a time: concurrent requests then share it
            with self._lock:
                server = self._servers.get(key)
            if server is not None and server.credentials_id != vc.credentials_fingerprint(credentials):
                server.retire("credentials changed")
            elif server is not None and not (server.dead or server.closing):
                return (server, "-", False) if server.reserve() else (None, "as_saturated", False)
            try:
                slot = eng.acquire_slot(ctx, settings.max_warm)
                how = "free"
                if slot is None:
                    slot, how = eng.evict_and_acquire(ctx, settings)
            except OSError as exc:  # local and before the model: vibe -p, never an error for Hermes to retry
                vc.logger.warning("%s: warm slots unavailable (%s); vibe -p mode.", vc.LABEL, exc)
                return None, "as_slots", False
            if slot is None:
                return None, how, False
            try:
                server = AppServer(self, ctx, home, command, settings, slot, credentials)
            except OSError as exc:
                vc.logger.warning("%s: app-server did not start (%s); vibe -p mode.", vc.LABEL, exc)
                self.health.failure(ctx)
                return None, "as_start", False
            if how == "evicted":
                vc.logger.info("%s app-server srv=%s took the slot of the least recently used idle engine",
                               vc.LABEL, server.id)
            # After new_run_dir's sweep: the files of engines that are gone (killed gateway, pod restart).
            eng.sweep_prompt_files(home, ctx.state_dir / "runs", exclude=server.id)
            with self._lock:
                self._servers[key] = server
            return (server, "-", True) if server.reserve() else (None, "as_saturated", False)

    def released(self, server: AppServer) -> None:
        with self._lock:
            if self._servers.get(server.ctx.home) is server:
                del self._servers[server.ctx.home]

    def shutdown(self) -> None:
        with self._lock:
            servers = list(self._servers.values())
        for server in servers:
            with contextlib.suppress(Exception):
                server.stop("shutdown")


POOL: Any = None


# ── One channel ──────────────────────────────────────────────────────────────────────────────────

class Channel:
    """One request on one channel: JSON-RPC requests, and the notifications in between."""

    def __init__(self, server: AppServer):
        self.server = server
        self.cid, self.q = server.open_channel()
        self._rpc = itertools.count(1)
        self.backlog: list[tuple[float, dict[str, Any]]] = []
        self.closed = False

    def request(self, method: str, params: dict[str, Any], timeout: float = RPC_TIMEOUT_S,
                open_: dict[str, Any] | None = None) -> dict[str, Any]:
        rid = next(self._rpc)
        self.server.send(self.cid, {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}, open_)
        end = time.monotonic() + timeout
        while True:
            now, msg = self._next(end, method)
            if msg.get("id") == rid and "method" not in msg:
                if "error" in msg:
                    raise vc.VibeCLIError(f"{vc.LABEL}: app-server refused {method}: "
                                          f"{vc.redact(json.dumps(msg['error'], ensure_ascii=False))[:500]}",
                                          "protocol")
                result = msg.get("result")
                return result if isinstance(result, dict) else {}
            self.backlog.append((now, msg))

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self.server.send(self.cid, {"jsonrpc": "2.0", "method": method, "params": params})

    def _next(self, end: float, what: str) -> tuple[float, dict[str, Any]]:
        if self.closed:  # the close already came: nothing more will
            raise Lost(f"channel closed during {what}")
        try:
            now, msg, why = self.q.get(timeout=max(0.05, end - time.monotonic()))
        except queue.Empty:
            raise TimeoutError(what) from None
        if msg is None:
            self.closed = True
            raise Lost(f"channel closed ({why}) during {what}")
        if "id" in msg and "method" in msg:  # a server request (callback): denied, as headless runs do
            with contextlib.suppress(Lost):
                self.server.send(self.cid, {"jsonrpc": "2.0", "id": msg["id"],
                                            "error": {"code": -32601, "message": "not served by Hermes"}})
        return now, msg

    def next_event(self, end: float) -> tuple[float, dict[str, Any]]:
        if self.backlog:
            return self.backlog.pop(0)
        return self._next(end, "the turn")

    def interrupt(self, sid: str, turn_id: str) -> None:
        """``turn/interrupt`` without waiting for its answer (from any thread)."""
        with contextlib.suppress(Lost):
            self.server.send(self.cid, {"jsonrpc": "2.0", "id": f"interrupt-{secrets.token_hex(4)}",
                                        "method": "turn/interrupt",
                                        "params": {"sessionId": sid, "expectedTurnId": turn_id}})

    def close(self) -> None:
        """Close the channel and wait (bounded) for the acknowledgement: the session is flushed by then."""
        try:
            if not self.closed:
                with contextlib.suppress(Lost):
                    self.server.send(self.cid, None)
                end = time.monotonic() + CLOSE_ACK_S
                while time.monotonic() < end:
                    try:
                        _, msg, _ = self.q.get(timeout=max(0.05, end - time.monotonic()))
                    except queue.Empty:
                        break
                    if msg is None:
                        break
        finally:
            self.server.release(self.cid)


# ── Outcome, as Vibe's Rust headless client derives it ──────────────────────────────────────────

_ERROR_OUTCOMES = {"invalid_api_key": "config_error", "invalid_model": "config_error",
                   "pricing_unavailable": "config_error", "context_too_long": "length",
                   "response_too_long": "length", "refusal": "refusal"}


def run_outcome(turn: dict[str, Any], aborted: str | None, turn_limit: bool) -> tuple[str, dict[str, Any] | None]:
    """(outcome, error) of the run, as ``vibe run-server`` writes them in ``export.json``
    (cli-rust ``headless/drive.rs``, ``report.rs``): the socket's abort wins; a failed turn maps its
    error code; a completed turn its budget stop or stop reason; the client's turn limit wins over a
    turn that ended without error."""
    if aborted is not None:
        return "aborted", {"message": aborted, "code": None}
    status = turn.get("status")
    if status == "failed":
        error = turn.get("error") if isinstance(turn.get("error"), dict) else {}
        code = error.get("code") if isinstance(error.get("code"), str) else None
        return _ERROR_OUTCOMES.get(code, "infrastructure_failure"), {
            "message": str(error.get("message") or "Turn failed"), "code": code}
    if turn_limit:
        return "turn_limit", None
    budget = turn.get("budgetStopReason")
    if budget in ("token_limit", "price_limit"):
        return budget, None
    if status == "interrupted":
        return "terminated", None
    return {"limit": "turn_limit", "length": "length"}.get(turn.get("stopReason"), "finished"), None


def build_export(turn: dict[str, Any], aborted: str | None, turn_limit: bool, runtime: dict[str, Any],
                 config: Any, model_calls: int) -> dict[str, Any]:
    """The fields of ``export.json`` that ``interpret_run`` reads (usage from the session's stats: one
    session per request; steps from the hooks, Vibe's strict ``pre_llm`` runs once per model call)."""
    outcome, error = run_outcome(turn, aborted, turn_limit)
    snapshot = runtime.get("runtime") if isinstance(runtime.get("runtime"), dict) else {}
    stats = snapshot.get("stats") if isinstance(snapshot.get("stats"), dict) else {}
    prompt, completion = stats.get("sessionPromptTokens"), stats.get("sessionCompletionTokens")
    usage = {"input_tokens": prompt, "output_tokens": completion,
             "cached_input_tokens": stats.get("sessionCachedTokens")}
    if isinstance(prompt, int) and isinstance(completion, int):
        usage["total_tokens"] = prompt + completion
    return {"outcome": outcome, "error": error, "usage": usage, "steps": model_calls,
            "stop_reason": turn.get("stopReason"), "config": config if isinstance(config, dict) else None,
            "session_id": None}


def _discarded(outcome: Any) -> bool:
    return isinstance(outcome, dict) and outcome.get("type") == "discarded" and outcome.get("cause") != "interrupt"


_MARKUP_OPENERS = ("<tool_result", "<tool_call", "<message", "</message")


class TextGate:
    """What of the streamed answer may be shown now, so that the shown text is always the beginning of
    the answer ``interpret_run`` returns (record markup removed, outer whitespace stripped): leading
    whitespace is dropped, trailing whitespace waits for what follows, and from the first record
    markup on (or what may become one) everything waits for the authoritative answer."""

    def __init__(self) -> None:
        self.pending = ""
        self.sent = ""
        self.held = False

    def feed(self, fragment: str) -> str:
        self.pending += fragment
        if self.held:
            return ""
        if not self.sent:
            self.pending = self.pending.lstrip()
        cut = len(self.pending)
        start = self.pending.find("<")
        while start != -1:
            tail = self.pending[start:]
            if any(tail.startswith(o) for o in _MARKUP_OPENERS):
                self.held, cut = True, start
                break
            if any(o.startswith(tail) for o in _MARKUP_OPENERS):  # may become markup: wait
                cut = start
                break
            start = self.pending.find("<", start + 1)
        out = self.pending[:cut]
        out = out[:len(out.rstrip())]
        self.pending = self.pending[len(out):]
        self.sent += out
        return out


def _text_of(entry: dict[str, Any]) -> str:
    return "".join(c.get("text", "") for c in entry.get("content") or []
                   if isinstance(c, dict) and c.get("type", "text") == "text" and isinstance(c.get("text"), str))


# ── One request ──────────────────────────────────────────────────────────────────────────────────

def stream_run(client: Any, server: AppServer, *, ctx: Any, model: str, thinking: str,
               declared: list[dict[str, Any]], names: dict[str, str], system_text: str, prompt_text: str,
               time_limit: int, max_tokens: int, info: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yields ``("reasoning", fragment)`` and ``("text", fragment)`` as Vibe publishes them, then
    ``("result", RunResult)``. The channel must have been reserved (``Pool.get``). Raises ``RunFailed``
    while nothing was yielded, ``VibeCLIError`` (``stream_*``) after."""
    marks: dict[str, float] = info.setdefault("marks", {})
    rid = secrets.token_hex(6)
    info.update(srv=server.id, run_id=rid)
    path = server.dir / rid
    prompt_id = f"hermes-{server.id}{rid}"
    files: list[Path] = []
    sock = None
    ch: Channel | None = None
    sid = turn_id = None
    turn_done = False
    shown = {"reasoning": 0, "text": 0}  # characters yielded
    gate = TextGate()
    export: Any = None

    def fail(error: Exception, fallback_ok: bool = False) -> Exception:
        if shown["reasoning"] or shown["text"]:
            reason = getattr(error, "reason", "protocol")
            reason = reason if reason.startswith("stream_") else "stream_" + reason
            return vc.VibeCLIError(f"{error} (after {shown['reasoning']} reasoning and {shown['text']} answer "
                                   "characters were shown: not retried)", reason)
        return RunFailed(error, fallback_ok)

    try:
        try:
            path.mkdir(mode=0o700)
            for sub in ("captures", "work", "tmp"):
                (path / sub).mkdir(mode=0o700)
            (path / "model.txt").write_text(model, encoding="utf-8")
            files = eng.write_agent_files(server.home, prompt_id, system_text)
            sock = eng.RunSocket(path / "s", declared, str(path / "work"))
            info["socket"] = sock
            ch = Channel(server)
        except Lost as exc:
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: app-server lost: {exc}", "as_lost"), True) from None
        except OSError as exc:
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: app-server request failed: {exc}", "as_local"), True) from None
        marks["prepared"] = time.monotonic()
        with client._lock:
            client._as_live[rid] = info
        try:
            hello = ch.request("initialize", {"clientInfo": {"name": "hermes-vibe-cli", "version": "1",
                                                             "entrypoint": "programmatic"},
                                              "capabilities": {"callbackKinds": []}},
                               timeout=INIT_TIMEOUT_S,
                               open_={"runId": rid, "agentSocket": str(path / "s"),
                                      "config": eng.model_config(server.base_config, model, thinking)})
            found = hello.get("serverInfo") if isinstance(hello.get("serverInfo"), dict) else {}
            if {k: found.get(k) for k in EXPECTED_SERVER} != EXPECTED_SERVER:  # only the audited Vibe
                server.retire("unexpected version")
                raise vc.VibeCLIError(f"{vc.LABEL}: unexpected app-server {vc.redact(str(found))[:200]}; "
                                      f"expected {EXPECTED_SERVER}.", "as_version")
            marks["spawned"] = time.monotonic()
            warm = marks["spawned"] - marks["prepared"] < WARM_INIT_S
            warm = warm and not info.get("fresh")
            info["engine"] = "warm" if warm else "cold"
            server.note_engine(warm)
            ch.notify("initialized", {})
            started = ch.request("session/start", {
                "agentConfig": {"agent": prompt_id, "enabledTools": [vc.NO_VIBE_TOOLS],
                                "disabledTools": ["ask_user_question", "cron"], "maxTurns": 1,
                                "maxSessionTokens": max_tokens, "headless": True},
                "historyLimit": 1})
            sid = ((started.get("state") or {}).get("session") or {}).get("id")
            if not isinstance(sid, str):
                raise vc.VibeCLIError(f"{vc.LABEL}: session/start gave no session id.", "protocol")
            info["session"] = sid
            ch.request("session/ready/wait", {"sessionId": sid, "integrations": True})
            config = None
            with contextlib.suppress(vc.VibeCLIError, TimeoutError):
                config = ch.request("config/effective/read", {"sessionId": sid}).get("config")
            applied = ((config.get("models") or {}).get(model) if isinstance(config, dict) else None)
            if isinstance(applied, dict) and applied.get("thinking") not in (None, thinking):  # before any spend
                raise vc.VibeCLIError(f"{vc.LABEL}: Vibe would run {model} at thinking {applied.get('thinking')!r}, "
                                      f"not {thinking!r}.", "thinking_mismatch")
            aborted = next((m.get("params", {}).get("message") for _, m in ch.backlog
                            if m.get("method") == "agentSocket/aborted"), None)
            if aborted is not None:  # the handshake failed: no turn, as the Rust client's pending_abort
                raise vc.VibeCLIError(f"{vc.LABEL}: the agent socket aborted before the turn: {aborted}", "socket")
            if info.get("cancelled"):  # Hermes cancelled while the request was being set up
                raise vc.VibeCLIError(f"{vc.LABEL}: cancelled before the turn started.", "cancelled")
            turn = ch.request("turn/start", {"sessionId": sid, "message": [{"type": "text", "text": prompt_text}]})
            turn_id = (turn.get("turn") or {}).get("id")
            if not isinstance(turn_id, str):
                raise vc.VibeCLIError(f"{vc.LABEL}: turn/start gave no turn id.", "protocol")
        except (vc.VibeCLIError, Lost, TimeoutError) as exc:
            reason = getattr(exc, "reason", "as_lost" if isinstance(exc, Lost) else "as_timeout")
            error = exc if isinstance(exc, vc.VibeCLIError) else vc.VibeCLIError(
                f"{vc.LABEL}: app-server {'lost' if isinstance(exc, Lost) else 'gave no answer to'}: {exc}", reason)
            raise RunFailed(error, eng.no_model_call(path)) from None
        info["live"] = (ch, sid, turn_id)
        if info.get("cancelled"):  # cancelled during turn/start: the turn stops at once
            ch.interrupt(sid, turn_id)
        marks["turn"] = time.monotonic()
        end = marks["turn"] + time_limit
        assistant: list[str] = []
        kinds: dict[str, str] = {}  # entry id -> "text" or "reasoning", for the patches
        completed: dict[str, Any] = {}
        aborted_message: str | None = None
        turn_limit = False
        while True:
            try:
                now, msg = ch.next_event(end)
            except TimeoutError:
                ch.interrupt(sid, turn_id)
                raise fail(vc.VibeCLIError(f"{vc.LABEL}: turn exceeded {time_limit}s and was interrupted.",
                                           "timeout")) from None
            except Lost as exc:
                raise fail(vc.VibeCLIError(f"{vc.LABEL}: app-server lost during the turn: {exc}. The request may "
                                           "have reached the model: it is not replayed.", "as_lost"),
                           eng.no_model_call(path)) from None
            method = msg.get("method")
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            if method == "history/entryAdded":
                entry = params.get("entry") if isinstance(params.get("entry"), dict) else {}
                kind = None
                if entry.get("type") == "message" and entry.get("role") == "assistant":
                    assistant.append(str(entry.get("id")))
                    if len(assistant) > 1:  # one assistant turn too many (Rust TurnCounter): stop as a limit
                        turn_limit = True
                        ch.interrupt(sid, turn_id)
                        if shown["text"]:
                            raise fail(vc.VibeCLIError(f"{vc.LABEL}: a second answer started after the first "
                                                       "was shown.", "stream_invalidated"))
                        continue
                    kind, fragment = "text", _text_of(entry)
                elif entry.get("type") == "reasoning":
                    kind = "reasoning"
                    fragment = entry.get("text") if isinstance(entry.get("text"), str) else ""
                if kind is None:
                    continue
                kinds[str(entry.get("id"))] = kind
                if _discarded(entry.get("outcome")) and (shown["reasoning"] or shown["text"]):
                    raise fail(vc.VibeCLIError(f"{vc.LABEL}: Vibe discarded a generation that was shown.",
                                               "stream_invalidated"))
                if kind == "text" and fragment:
                    fragment = gate.feed(fragment)
                if fragment and not turn_limit:
                    marks.setdefault("first_" + kind, now)
                    shown[kind] += len(fragment)
                    yield kind, fragment
            elif method == "history/entryUpdated":
                kind = kinds.get(str(params.get("entryId")))
                if kind is None:
                    continue
                for op in params.get("patch") or []:
                    if not isinstance(op, dict):
                        continue
                    if op.get("path") == "/outcome" and _discarded(op.get("value")):
                        if shown["reasoning"] or shown["text"]:
                            raise fail(vc.VibeCLIError(f"{vc.LABEL}: Vibe discarded a generation that was shown.",
                                                       "stream_invalidated"))
                    elif op.get("op") == "append" and op.get("path") == (TEXT_PATH if kind == "text" else REASONING_PATH) \
                            and isinstance(op.get("value"), str) and op["value"] and not turn_limit:
                        fragment = gate.feed(op["value"]) if kind == "text" else op["value"]
                        if fragment:
                            marks.setdefault("first_" + kind, now)
                            shown[kind] += len(fragment)
                            yield kind, fragment
            elif method == "agentSocket/aborted":
                aborted_message = str(params.get("message") or "")
            elif method == "turn/completed" and (params.get("turn") or {}).get("id") == turn_id:
                completed = params.get("turn") or {}
                turn_done = True
                marks["exited"] = now
                break
        runtime: dict[str, Any] = {}
        with contextlib.suppress(vc.VibeCLIError, Lost, TimeoutError):
            runtime = ch.request("runtime/read", {"sessionId": sid}, timeout=15)
        captures = vc.read_captures(path / "captures", marks)
        model_calls = sum(1 for c in captures if c.get("hook_event_name") == "pre_llm")
        info["calls"] = (model_calls, sum(1 for c in captures if c.get("hook_event_name") == "post_llm"))
        export = build_export(completed, aborted_message, turn_limit, runtime, config, model_calls)
        info["export"] = export
        if isinstance(config, dict):
            vc.save_levels(ctx, export)
        marks.update(sock.marks)
        detail = (export.get("error") or {}).get("message") or ""
        try:
            result = vc.interpret_run(export=export, captures=captures, sock=sock, model=model, thinking=thinking,
                                      names=names, stderr_tail=vc.redact(str(detail))[:1500])
        except vc.VibeCLIError as exc:
            infra = exc.reason in ("socket", "no_export", "protocol", "upstream", "outcome")
            raise fail(exc, infra and eng.no_model_call(path)) from None
        sent = gate.sent
        result.content = result.content.lstrip()  # as shown: the stream never starts with whitespace
        if not result.content.startswith(sent):
            raise fail(vc.VibeCLIError(f"{vc.LABEL}: the final answer differs from the streamed text "
                                       f"({len(sent)} characters shown).", "stream_mismatch"))
        result.timings["sandbox"] = list(sock.sandbox)
        rest = result.content[len(sent):]
        if rest:  # Vibe published less than the answer (never seen with 3.2.1): the rest, once
            marks.setdefault("first_text", time.monotonic())
            yield "text", rest
        yield "result", result
    finally:
        # GeneratorExit (Hermes closed the stream) lands here too: the turn is interrupted before the
        # channel closes, or the app-server would let it run on with no channel.
        with client._lock:
            client._as_live.pop(rid, None)
        if ch is not None:
            if sid and turn_id and not turn_done:
                marks.setdefault("interrupt", time.monotonic())
                ch.interrupt(sid, turn_id)
                deadline = time.monotonic() + INTERRUPT_WAIT_S
                with contextlib.suppress(Lost, TimeoutError):
                    while True:
                        _, msg = ch.next_event(deadline)
                        if msg.get("method") == "turn/completed":
                            marks["interrupted"] = time.monotonic()
                            break
            if sid:
                with contextlib.suppress(vc.VibeCLIError, Lost, TimeoutError):
                    ch.request("session/stop", {"sessionId": sid}, timeout=30)
            ch.close()
        else:
            server.release(None)
        if sock is not None:
            with contextlib.suppress(Exception):
                marks.update(sock.marks)
            sock.close()
        for file in files:
            with contextlib.suppress(OSError):
                file.unlink()
        if "calls" not in info:
            info["calls"] = vc.count_model_calls(path / "captures")
        eng.remove_run_dir(ctx, path, export, extra={sid} if isinstance(sid, str) else set())


def interrupt(info: dict[str, Any]) -> None:
    """From Hermes' interrupting thread: ``turn/interrupt`` without waiting; the request then ends with
    the turn, as ``cancelled`` (never replayed)."""
    info["cancelled"] = True
    live = info.get("live")
    if live:
        ch, sid, turn_id = live
        ch.interrupt(sid, turn_id)


def setup(module: Any, engine: Any) -> None:
    global vc, eng, POOL
    vc, eng = module, engine
    POOL = Pool()
