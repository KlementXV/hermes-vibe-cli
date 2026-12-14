"""Run-server mode of the ``vibe-cli`` provider: KEPT FOR ROLLBACK ONLY (``"engine": "run-server"`` in
``run-server.json``). The app-server mode (``vibe_as.py``) replaces it: real streaming, and an engine that
stays warm without keepalive runs. Everything in this file is specific to ``vibe run-server`` and goes
when the rollback is no longer needed; the shared base is ``vibe_engine.py``.

Documented interface only (docs/programmatic-mode.md, "Many runs in one process", experimental); Vibe
is not patched. Each request is still one run with ``maxTurns 1``, the same hooks, the same checks
(``interpret_run``), the same session store and cleanup as ``vibe -p``; only the process changes.

* One ``vibe run-server`` per profile and per Hermes process, in the profile's Vibe home ``home-rs``.
* Warm engine: Vibe starts an app-server for a run and stops it when its last run has gone. A
  keepalive run ("pin") keeps one alive between requests: its socket holds the handshake (at most
  ``PIN_HOLD_MAX_S``, below Vibe's 60 s), then refuses it with the documented abort. A run whose
  handshake failed never starts a session, so a pin never reaches a model; the hook also denies
  pins, and every pin's end is checked (no step, no token, no hook, no other request), else run-server
  mode is switched off for the profile at once. Pins run only within ``warm_seconds`` of the last
  request, hold at most two run slots of an app-server out of 16, and stop with the server.
* Fallback to ``vibe -p`` only when the run certainly never reached the model: the run is over
  (``run/ended``, or the server and all its processes are gone) and no ``pre_llm`` hook ran. Any
  other failure goes to Hermes as an error (no replay, no double generation or tool call).
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import secrets
import subprocess
import threading
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

vc: Any = None  # the vibe_cli module, set by setup()
eng: Any = None  # vibe_engine, set by setup()

# Names of the shared base (vibe_engine) this module uses, bound by setup(); they stay reachable here.
SHARED = ("CONFIG_FILE", "GLOBAL_FILE", "HOME_NAME", "HOOK_SCRIPT", "DEFAULT_WARM_S", "MIN_WARM_S",
          "DEFAULT_MAX_WARM", "DEFAULT_EVICT_IDLE_S", "EVICT_WAIT_S", "MAX_SERVER_AGE_S", "FAILURES_BEFORE_PAUSE",
          "PAUSE_S", "STATS_EVERY_S", "SANDBOX_PYTHON", "PROJECT_SCAN", "HELPER_BOOTSTRAP_SHA256", "SKILLS_NONE",
          "Settings", "root_state_dir", "load_settings", "acquire_slot", "warm_engines", "write_slot_state",
          "slot_states", "evict_and_acquire", "eviction_requested", "kill_session", "session_usage",
          "classify_sandbox_command", "RunSocket", "model_config", "sweep_prompt_files")

SERVER_NAME = "vibe-run-server"
PIN_HOLD_MAX_S = 50.0  # Vibe waits 60 s for the handshake
PIN_ROTATE_S = 35.0  # age of the current pin when the next one starts
PIN_ATTACH_S = 10.0  # a pin not attached by then counts as a failed rotation
PIN_MESSAGE = "hermes keepalive"
PIN_MAX_LIVE = 3  # keepalive runs live at once, ending ones included (an app-server has 16 slots)
PIN_FAILURES_MAX = 3  # consecutive failed rotations: pins stop (engine cold), runs go on
RPC_TIMEOUT_S = 30.0
WARM_BOOT_S = 0.5  # run/start to handshake: ~2 ms on a live app-server, ~2 s when one boots (Vibe 3.2.1)


def _spawn(target, *args, name: str) -> None:
    eng.spawn(target, *args, name=name)


def _slots_dir(ctx: Any) -> Path:
    return eng._slots_dir(ctx)


def _wait_exit_unreaped(pid: int, timeout: float) -> None:
    vc.wait_exit_unreaped(pid, timeout)


def _make_pin_socket():
    class PinSocket(vc.AgentSocket):
        """A keepalive run's socket: holds the handshake, then refuses it. Never declares a tool,
        never answers a request with a result."""

        def __init__(self, path: Path, on_attach: Any):
            self.release = threading.Event()
            self.attached: float | None = None
            self.on_attach = on_attach  # the supervisor releases the previous pin at once
            super().__init__(path, [])

        def _reply(self, method: Any, params: dict[str, Any]) -> dict[str, Any]:
            if method == "agent/initialize":
                with self._lock:
                    first = self.attached is None
                    if first:
                        self.attached = time.monotonic()
                    else:
                        self.unexpected.append("agent/initialize (again)")
                if first:
                    self.on_attach()
                    self.release.wait(PIN_HOLD_MAX_S)  # hard limit, whatever the supervisor does
            else:
                with self._lock:
                    self.unexpected.append(str(method))
            return {"error": {"code": vc.ABORT_CODE, "message": PIN_MESSAGE}}

    return PinSocket


PinSocket: Any = None

# ── One run-server ───────────────────────────────────────────────────────────────────────────────

class ServerError(Exception):
    """A run-server failure (not a run's): the server is stopped."""


@dataclass
class _Live:
    event: threading.Event = field(default_factory=threading.Event)
    ended: dict[str, Any] | None = None
    lost: bool = False


@dataclass
class _Pin:
    rid: str
    path: Path
    sock: Any
    started: float
    live: _Live


@dataclass
class Counters:
    runs: int = 0
    reuses: int = 0
    cold: int = 0
    failures: int = 0
    pins_started: int = 0
    pins_ok: int = 0
    pin_failures: int = 0


class RunServer:
    def __init__(self, pool: "Pool", ctx: Any, home: Path, command: str, settings: Settings, slot: tuple[int, int],
                 credentials: dict[str, str]):
        self.pool, self.ctx, self.home, self.command, self.settings = pool, ctx, home, command, settings
        self.credentials_id = vc.credentials_fingerprint(credentials)
        self.slot, self.slot_index = slot
        try:
            self.dir, self._dir_lock = vc.new_run_dir(ctx)
        except BaseException:
            os.close(self.slot)
            raise
        self.id = self.dir.name
        self.started = self.last_used = time.monotonic()
        self.counters = Counters()
        self._lock = threading.Lock()
        self._write = threading.Lock()
        self._rpc: dict[int, _Live] = {}
        self._runs: dict[str, _Live] = {}  # live runs, keepalive ones included
        self._real: set[str] = set()
        self._pending: set[str] = set()  # reserved, run/start not sent yet
        self._pins: list[_Pin] = []
        self._ids = itertools.count(1)
        self._wake = threading.Event()
        self.pins_on = True
        self._pin_fail_streak = 0
        self.closing = self.dead = self._stopped = False
        self._last_stats = self.started
        self.proc: subprocess.Popen[bytes] | None = None
        try:
            env = vc.build_child_env(home, command, run=self.dir, model="", credentials=credentials)
            env.pop("HERMES_VIBE_CAPTURE", None)
            env.pop("HERMES_VIBE_MODEL", None)
            env["HERMES_VIBE_RS_DIR"] = str(self.dir)
            with open(self.dir / "stderr.txt", "wb") as err:
                self.proc = subprocess.Popen([command, "run-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=err, cwd=self.dir / "work", env=env, close_fds=True,
                                             pass_fds=(self._dir_lock,), start_new_session=True)
            _spawn(self._read, name="vibe-rs-read")
            info = self.request("initialize", {"protocolVersion": 1,
                                               "clientInfo": {"name": "hermes-vibe-cli", "version": "1"}})
            server = info.get("serverInfo") if isinstance(info, dict) else None
            if info.get("protocolVersion") != 1 or not isinstance(server, dict) or \
                    server.get("name") != SERVER_NAME:
                raise ServerError(f"unexpected run-server {server!r}")
            if problem := vc.vibe_version_error(server.get("version")):
                raise ServerError(problem)
        except BaseException:
            self._stop("start failed")
            raise
        self.base_config = tomllib.loads(vc.render_managed_config())
        self._publish()
        _spawn(self._supervise, name="vibe-rs-supervise")
        vc.logger.info("%s run-server start srv=%s pid=%s ms=%s slot=%s warm_engines=%s", vc.LABEL, self.id,
                       self.proc.pid, int((time.monotonic() - self.started) * 1000), self.slot_index, warm_engines(ctx))

    # protocol --------------------------------------------------------------------------------
    def _read(self) -> None:
        reason = "output closed"
        try:
            while True:
                line = self.proc.stdout.readline(1 << 20)
                if not line:
                    break
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    raise ValueError("not an object")
                if msg.get("method") == "run/ended":
                    params = msg.get("params") or {}
                    with self._lock:
                        live = self._runs.pop(str(params.get("runId")), None)
                    if live is not None:
                        live.ended = params
                        live.event.set()
                elif "id" in msg:
                    with self._lock:
                        live = self._rpc.pop(msg["id"], None) if isinstance(msg["id"], int) else None
                    if live is not None:
                        live.ended = msg
                        live.event.set()
        except (OSError, ValueError) as exc:
            reason = f"protocol: {type(exc).__name__}"
        self._died(reason)
        with contextlib.suppress(OSError):
            self.proc.stdout.close()

    def _died(self, reason: str) -> None:
        with self._lock:
            if self.dead:
                return
            self.dead = True
            waiting = list(self._rpc.values()) + list(self._runs.values())
            self._rpc.clear()
            self._runs.clear()
        # Nothing of the server may outlive this point: a lost run counts as over only once all its
        # processes are gone. The server is reaped only here, after the kill: until then its pid,
        # which is also the session id, cannot be reused by another process.
        if self.proc is not None and self.proc.returncode is None:
            kill_session(self.proc.pid)
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=10)
        if self.proc is not None:
            with contextlib.suppress(OSError, ValueError):
                self.proc.stdin.close()
        for live in waiting:
            live.lost = True
            live.event.set()
        if not self.closing:
            vc.logger.warning("%s run-server srv=%s died: %s", vc.LABEL, self.id, reason)
        self._wake.set()

    def request(self, method: str, params: dict[str, Any], timeout: float = RPC_TIMEOUT_S) -> dict[str, Any]:
        rpc_id = next(self._ids)
        live = _Live()
        with self._lock:
            if self.dead:
                raise ServerError("run-server is gone")
            self._rpc[rpc_id] = live
        line = json.dumps({"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}, ensure_ascii=False)
        try:
            with self._write:
                self.proc.stdin.write(line.encode() + b"\n")
                self.proc.stdin.flush()
        except OSError:
            self._died("input closed")
        if not live.event.wait(timeout):
            self._died(f"no answer to {method}")  # wedged: stopped, its runs are lost
            raise ServerError(f"no answer to {method}")
        if live.lost or live.ended is None:
            raise ServerError(f"run-server gone during {method}")
        if "error" in live.ended:
            error = live.ended["error"] if isinstance(live.ended["error"], dict) else {}
            raise RefusedError(str(error.get("code")), error.get("data"))
        return live.ended.get("result") or {}

    def start_run(self, rid: str, params: dict[str, Any], *, real: bool) -> _Live:
        live = _Live()
        with self._lock:
            if self.dead:
                raise ServerError("run-server is gone")
            self._runs[rid] = live
            if real:
                self._real.add(rid)
                self._pending.discard(rid)
        try:
            self.request("run/start", {"runId": rid, **params})
        except BaseException:
            with self._lock:
                self._runs.pop(rid, None)
                self._real.discard(rid)
            raise
        return live

    def finish_run(self, rid: str) -> None:
        with self._lock:
            self._real.discard(rid)
            self._pending.discard(rid)
            self.last_used = time.monotonic()
        self._publish()
        self._wake.set()

    def _publish(self) -> None:
        """The slot's state, for the eviction choice of other profiles."""
        with self._lock:
            if self._stopped:
                return
            state = {"home": str(self.ctx.home), "srv": self.id, "busy": len(self._real | self._pending),
                     "last_used": time.time() - (time.monotonic() - self.last_used)}
        write_slot_state(self.ctx, self.slot_index, state)

    def stop_run(self, rid: str) -> None:
        with contextlib.suppress(Exception):
            self.request("run/stop", {"runId": rid}, timeout=10)

    def retire(self, why: str) -> None:
        """No new run: the server stops once its runs are done (``_supervise``)."""
        with self._lock:
            if self.closing or self.dead:
                return
            self.closing = True
            pins = list(self._pins)
        vc.logger.info("%s run-server srv=%s retired: %s", vc.LABEL, self.id, why)
        for pin in pins:
            pin.sock.release.set()
        self._wake.set()

    # reservation ----------------------------------------------------------------------------
    def reserve(self, rid: str) -> bool:
        """For a new real run: False when this server takes no more runs."""
        with self._lock:
            if self.dead or self.closing:
                return False
            self.last_used = time.monotonic()
            self.counters.runs += 1
            self._pending.add(rid)  # until start_run: an engine about to run is never evicted
        self._publish()
        self._wake.set()  # first run of a cold engine: the pin starts now, on the same app-server
        return True

    def note_engine(self, warm: bool) -> None:
        with self._lock:
            if warm:
                self.counters.reuses += 1
            else:
                self.counters.cold += 1

    # keepalive ------------------------------------------------------------------------------
    def _start_pin(self) -> None:
        rid = secrets.token_hex(6)
        path = self.dir / rid
        path.mkdir(mode=0o700)
        for sub in ("captures", "work", "out"):
            (path / sub).mkdir(mode=0o700)
        (path / "pin").touch(mode=0o600)
        sock = PinSocket(path / "s", self._wake.set)
        pin = _Pin(rid, path, sock, time.monotonic(), _Live())
        try:
            pin.live = self.start_run(rid, {
                "prompt": "Hermes keepalive. This run must end before any model call.",
                "agentSocket": str(path / "s"), "outputDir": str(path / "out"),
                "enabledTools": [vc.NO_VIBE_TOOLS], "maxTurns": 1, "maxTokens": 1, "timeLimit": 90,
                "config": self.base_config}, real=False)
        except (ServerError, RefusedError) as exc:
            sock.close()
            self._remove_run_dir(path, None)
            self._pin_failed(f"run/start refused: {exc}")
            return
        with self._lock:
            self._pins.append(pin)
            self.counters.pins_started += 1
        _spawn(self._reap_pin, pin, name="vibe-rs-pin")

    def _reap_pin(self, pin: _Pin) -> None:
        pin.live.event.wait(PIN_HOLD_MAX_S + 120)
        pin.sock.release.set()
        pin.sock.close()
        ended = pin.live.ended or {}
        export = None
        with contextlib.suppress(OSError, ValueError):
            export = json.loads((pin.path / "out" / "export.json").read_text(encoding="utf-8"))
        problem = pin_problem(ended=ended, export=export, sock=pin.sock, lost=pin.live.lost,
                              captures=list((pin.path / "captures").glob("*")))
        session = ended.get("sessionId")
        self._remove_run_dir(pin.path, export, extra={session} if isinstance(session, str) else set())
        with self._lock:
            with contextlib.suppress(ValueError):
                self._pins.remove(pin)
        if problem == "unsafe":
            self.pool.disable(self.ctx, f"keepalive run {pin.rid}: {describe_pin(ended, export, pin.sock)}")
            self._wake.set()
        elif problem:
            if not (self.closing or self.dead):  # a server stopping ends its pins any way it can
                self._pin_failed(f"{problem}: {describe_pin(ended, export, pin.sock)}")
        else:
            with self._lock:
                self.counters.pins_ok += 1
                self._pin_fail_streak = 0

    def _pin_failed(self, why: str) -> None:
        with self._lock:
            self.counters.pin_failures += 1
            self._pin_fail_streak += 1
            stop = self._pin_fail_streak >= PIN_FAILURES_MAX and self.pins_on
            if stop:
                self.pins_on = False
        vc.logger.warning("%s run-server srv=%s keepalive failed: %s%s", vc.LABEL, self.id, why,
                          "; keepalive stopped for this server (runs go on, cold)" if stop else "")

    def _rotate(self, now: float, want: bool) -> None:
        with self._lock:
            pins = list(self._pins)
            on = want and self.pins_on and not (self.closing or self.dead) and not self.pool.is_disabled(self.ctx)
        active = [pin for pin in pins if not pin.sock.release.is_set()]
        if not on:
            for pin in active:
                pin.sock.release.set()
            return
        if len(pins) >= PIN_MAX_LIVE:  # released ones not yet ended included: pins never pile up
            return
        if not active:
            self._start_pin()
            return
        newest = active[-1]
        if newest.sock.attached is not None:
            for older in active[:-1]:  # the newest holds the app-server: the older ones can go
                older.sock.release.set()
            if len(active) == 1 and now - newest.sock.attached >= PIN_ROTATE_S:
                self._start_pin()
        elif now - newest.started > PIN_ATTACH_S:
            newest.sock.release.set()  # never attached: stopped; an older pin holds until its limit
            _spawn(self.stop_run, newest.rid, name="vibe-rs-stop")
            self._pin_failed("not attached in time")

    # supervision ----------------------------------------------------------------------------
    def _supervise(self) -> None:
        next_settings = 0.0
        while True:
            self._wake.wait(1.0)
            self._wake.clear()
            now = time.monotonic()
            if now >= next_settings:  # opt-out and warm time apply without a restart
                self.settings = load_settings(self.ctx)
                next_settings = now + 10
            asked = eviction_requested(self.ctx, self.slot_index)
            with self._lock:
                busy = bool(self._real or self._pending)
                idle = now - self.last_used > self.settings.warm_s
                evicted = asked and not busy and now - self.last_used >= self.settings.evict_idle_s
                off = not self.settings.enabled or self.settings.engine != "run-server"
                retired = self.closing
                stop = self.dead or (not busy and (retired or idle or evicted or off
                                                   or now - self.started > MAX_SERVER_AGE_S
                                                   or self.pool.is_disabled(self.ctx)))
                if stop:
                    self.closing = True
            if stop:
                self._stop("gone" if self.dead else "retired" if retired else "idle" if idle else "evicted" if evicted
                           else "disabled" if off or self.pool.is_disabled(self.ctx) else "age")
                return
            self._rotate(now, want=not (idle or retired))
            if now - self._last_stats >= STATS_EVERY_S:
                self._last_stats = now
                self.log_stats("stats")

    def snapshot(self) -> dict[str, Any]:
        cpu, rss = session_usage(self.proc.pid) if self.proc is not None and not self.dead else (0.0, 0.0)
        with self._lock:
            pins = sum(1 for p in self._pins if p.sock.attached and not p.sock.release.is_set())
            live = len(self._real)
        return {"srv": self.id, "pid": self.proc.pid if self.proc else None,
                "uptime_s": int(time.monotonic() - self.started), "live_runs": live, "pins_active": pins,
                "pins_on": self.pins_on, **self.counters.__dict__, "cpu_s": round(cpu, 2), "rss_mib": round(rss, 1)}

    def log_stats(self, what: str, snap: dict[str, Any] | None = None) -> None:
        snap = snap or self.snapshot()
        snap.update(self.pool.profile_counters(self.ctx), warm_engines=warm_engines(self.ctx))
        vc.logger.info("%s run-server %s %s", vc.LABEL, what, " ".join(f"{k}={v}" for k, v in snap.items()))
        with contextlib.suppress(OSError):
            vc._write_atomic(self.ctx.state_dir / "run-server-metrics.json",
                             json.dumps({"event": what, "at": int(time.time()), **snap}, sort_keys=True))

    def _stop(self, reason: str) -> None:
        """Stop the server (its runs end as terminated, documented), remove everything it left. Once."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = self.closing = True
            pins = list(self._pins)
        for pin in pins:
            pin.sock.release.set()
        snap = self.snapshot() if self.proc is not None else None
        if self.proc is not None and not self.dead:
            with contextlib.suppress(OSError), self._write:
                self.proc.stdin.close()  # end of input: every live run ends, the server exits 0
            _wait_exit_unreaped(self.proc.pid, 30)
        self._died(reason)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:  # the requests of lost runs check their captures first
            with self._lock:
                if not self._real:
                    break
            time.sleep(0.1)
        for pin in pins:
            pin.live.event.wait(5)
        try:
            vc.remove_sessions(self.ctx.state_dir / vc.SESSIONS_DIR_NAME, vc.run_session_ids(self.dir, None))
            sweep_prompt_files(self.home, self.ctx.state_dir / "runs", exclude=None, only=self.id)
            with contextlib.suppress(OSError), vc._open_dir(self.dir.parent) as fd:
                vc._remove_entry(fd, self.dir.name, self.dir.parent)
        finally:
            with contextlib.suppress(OSError):
                os.close(self._dir_lock)
            self.pool.released(self)
            eng.release_slot(self.ctx, self.slot, self.slot_index)
        if snap is not None:
            self.log_stats(f"stop reason={reason}", snap)

    def _remove_run_dir(self, path: Path, export: Any, extra: set[str] = frozenset()) -> None:
        eng.remove_run_dir(self.ctx, path, export, extra)


class RefusedError(Exception):
    """run-server answered a request with an error (documented codes)."""

    def __init__(self, code: str, data: Any):
        super().__init__(f"{code} {json.dumps(data)[:200] if data is not None else ''}".strip())
        self.code, self.data = code, data


def pin_problem(*, ended: dict[str, Any], export: Any, sock: Any, lost: bool, captures: list[Path]) -> str | None:
    """``unsafe`` when a keepalive run may have gone past its handshake (a step, a token, a hook, any
    other request), ``failed`` when it only ended in an unexpected way, else None."""
    usage = (export or {}).get("usage") if isinstance(export, dict) else None
    tokens = sum(int(v) for v in (usage or {}).values() if isinstance(v, (int, float)) and not isinstance(v, bool))
    steps = (export or {}).get("steps") if isinstance(export, dict) else None
    if sock.unexpected or captures or tokens or (steps not in (None, 0)):
        return "unsafe"
    if lost or not ended:
        return "failed"
    outcome = ended.get("outcome")
    message = (ended.get("error") or {}).get("message") if isinstance(ended.get("error"), dict) else None
    if outcome == "aborted" and message == PIN_MESSAGE and sock.attached is not None:
        return None
    if outcome in ("infrastructure_failure", "terminated", "aborted"):
        return "failed"  # handshake not answered in time, server stopping: no session started
    return "unsafe"


def describe_pin(ended: dict[str, Any], export: Any, sock: Any) -> str:
    usage = (export or {}).get("usage") if isinstance(export, dict) else None
    return (f"outcome={ended.get('outcome')} error={json.dumps(ended.get('error'))[:160]} "
            f"steps={(export or {}).get('steps') if isinstance(export, dict) else None} usage={json.dumps(usage)} "
            f"unexpected={sorted(set(sock.unexpected))}")

# ── Pool (one per loaded copy of the plugin, i.e. per profile and process) ──────────────────────

class Pool:
    def __init__(self) -> None:
        self._lock = threading.RLock()  # a server failing to start reports back while get() holds it
        self._servers: dict[Path, RunServer] = {}
        self._disabled: dict[Path, str] = {}
        self._paused: dict[Path, float] = {}
        self._streak: dict[Path, int] = {}
        self._counters: dict[Path, dict[str, int]] = {}
        self._starting: dict[Path, threading.Lock] = {}

    def get(self, ctx: Any, home: Path, command: str, settings: Settings,
            credentials: dict[str, str]) -> tuple[RunServer | None, str]:
        """The profile's server (started if needed), or None with the reason for ``vibe -p``. A live
        server is always reused; a new one needs a slot, freed if need be by evicting the least
        recently used idle engine of another profile (``evict_and_acquire``)."""
        key = ctx.home
        with self._lock:
            starting = self._starting.setdefault(key, threading.Lock())
        with starting:  # one start per profile at a time: concurrent requests then share it
            with self._lock:
                if key in self._disabled:
                    return None, "rs_disabled"
                if self._paused.get(key, 0) > time.monotonic():
                    return None, "rs_paused"
                server = self._servers.get(key)
                if server is not None and server.credentials_id != vc.credentials_fingerprint(credentials):
                    server.retire("credentials changed")
                elif server is not None and not (server.dead or server.closing):
                    return server, "-"
            slot = acquire_slot(ctx, settings.max_warm)
            how = "free"
            if slot is None:
                slot, how = evict_and_acquire(ctx, settings)
                if slot is None:
                    return None, how
            try:
                server = RunServer(self, ctx, home, command, settings, slot, credentials)
            except (ServerError, RefusedError, OSError) as exc:
                vc.logger.warning("%s: run-server did not start (%s); vibe -p mode.", vc.LABEL, exc)
                self.failure(ctx)
                return None, "rs_start"
            if how == "evicted":
                vc.logger.info("%s run-server srv=%s took the slot of the least recently used idle engine",
                               vc.LABEL, server.id)
            # After new_run_dir's sweep: the files of servers that are gone (killed gateway, pod restart).
            sweep_prompt_files(home, ctx.state_dir / "runs", exclude=server.id)
            with self._lock:
                self._servers[key] = server
            return server, "-"

    def released(self, server: RunServer) -> None:
        with self._lock:
            if self._servers.get(server.ctx.home) is server:
                del self._servers[server.ctx.home]

    def disable(self, ctx: Any, why: str) -> None:
        with self._lock:
            first = ctx.home not in self._disabled
            self._disabled[ctx.home] = why
            server = self._servers.get(ctx.home)
        if first:
            vc.logger.error("%s: run-server mode SWITCHED OFF for %s (vibe -p from now on, until the plugin is "
                            "reloaded): %s", vc.LABEL, ctx.home, why)
        if server is not None:
            with server._lock:
                server.pins_on = False
                pins = list(server._pins)
            for pin in pins:
                pin.sock.release.set()
            server._wake.set()

    def is_disabled(self, ctx: Any) -> bool:
        return ctx.home in self._disabled

    def _failure_locked(self, key: Path) -> None:
        self._streak[key] = self._streak.get(key, 0) + 1
        self._count_locked(key, "failures")
        if self._streak[key] >= FAILURES_BEFORE_PAUSE:
            self._paused[key] = time.monotonic() + PAUSE_S
            self._streak[key] = 0
            vc.logger.warning("%s: %s run-server failures in a row for %s: vibe -p mode for %ss.", vc.LABEL,
                              FAILURES_BEFORE_PAUSE, key, PAUSE_S)

    def failure(self, ctx: Any) -> None:
        with self._lock:
            self._failure_locked(ctx.home)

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

    def shutdown(self) -> None:
        with self._lock:
            servers = list(self._servers.values())
        for server in servers:
            with server._lock:
                server.closing = True
            with contextlib.suppress(Exception):
                server._stop("shutdown")


POOL = Pool()


# ── One request ──────────────────────────────────────────────────────────────────────────────────

class RunFailed(Exception):
    """A failed run-server request. ``fallback_ok``: certainly never reached the model."""

    def __init__(self, error: Exception, fallback_ok: bool):
        super().__init__(str(error))
        self.error, self.fallback_ok = error, fallback_ok

def run(client: Any, server: RunServer, *, model: str, thinking: str, declared: list[dict[str, Any]],
        names: dict[str, str], system_text: str, prompt_text: str, time_limit: int, max_tokens: int,
        marks: dict[str, float], info: dict[str, Any]) -> Any:
    """One model call through ``server``. Raises ``RunFailed``."""
    rid = secrets.token_hex(6)
    path = server.dir / rid
    prompt_id = f"hermes-{server.id}{rid}"
    files = [server.home / "prompts" / f"{prompt_id}.md", server.home / "agents" / f"{prompt_id}.toml"]
    sock = None
    live: _Live | None = None
    export: Any = None
    sent = False  # run/start not written yet: the run certainly never existed
    over = True
    if not server.reserve(rid):
        raise RunFailed(vc.VibeCLIError("run-server is stopping", "rs_closing"), True)
    try:
        info.update(srv=server.id, run_id=rid)
        path.mkdir(mode=0o700)
        for sub in ("captures", "work", "out"):
            (path / sub).mkdir(mode=0o700)
        (path / "model.txt").write_text(model, encoding="utf-8")
        files = eng.write_agent_files(server.home, prompt_id, system_text)
        sock = RunSocket(path / "s", declared, str(path / "work"))
        marks["prepared"] = time.monotonic()
        over, sent = False, True
        try:
            live = server.start_run(rid, {
                "prompt": prompt_text, "agentSocket": str(path / "s"), "outputDir": str(path / "out"),
                "agent": prompt_id, "enabledTools": [vc.NO_VIBE_TOOLS], "maxTurns": 1, "maxTokens": max_tokens,
                "timeLimit": time_limit, "config": model_config(server.base_config, model, thinking)}, real=True)
        except RefusedError as exc:
            over = True  # refused: never started
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: run-server refused the run: {exc}", "rs_refused"), True)
        except ServerError as exc:
            over = True  # _died() killed every process of the server before raising
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: run-server failed: {exc}", "rs_died"), _no_model_call(path))
        marks["spawned"] = time.monotonic()
        with client._lock:
            client._rs_runs[rid] = server
        if not live.event.wait(time_limit + 45):
            server.stop_run(rid)
            if not live.event.wait(25):  # documented: cancelled 15 s after the stop, export within 5 s more
                server._died(f"run {rid} did not end after run/stop")
            over = True
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: run exceeded {time_limit + 45}s and was stopped.",
                                            "timeout"), False)
        over = True
        marks["exited"] = time.monotonic()
        marks.update(sock.marks)
        if "init" in marks:  # the handshake comes at once from a live app-server, after its boot otherwise
            warm = marks["init"] - marks["spawned"] < WARM_BOOT_S
            info["engine"] = "warm" if warm else "cold"
            server.note_engine(warm)
        if live.lost:
            raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: run-server died during the run.", "rs_died"),
                            _no_model_call(path))
        ended = live.ended or {}
        info["exit"] = ended.get("exitCode")
        with contextlib.suppress(OSError, ValueError):
            export = json.loads((path / "out" / "export.json").read_text(encoding="utf-8"))
        info["export"] = export
        if isinstance(export, dict):
            vc.save_levels(server.ctx, export)
        marks.update(sock.marks)
        detail = "; ".join(str(x) for x in ((ended.get("error") or {}).get("message"), ended.get("exportError")) if x)
        try:
            captures = vc.read_captures(path / "captures", marks)
            result = vc.interpret_run(export=export, captures=captures, sock=sock, model=model, thinking=thinking,
                                      names=names, stderr_tail=vc.redact(detail)[:1500])
        except vc.VibeCLIError as exc:
            # A run refused before its model call (sandbox, handshake, setup) may go to vibe -p; a
            # model or hook verdict (wrong model, thinking) never does.
            infra = exc.reason in ("socket", "no_export", "protocol", "upstream", "outcome")
            raise RunFailed(exc, infra and _no_model_call(path)) from None
        result.timings["sandbox"] = list(sock.sandbox)
        return result
    except RunFailed:
        raise
    except vc.VibeCLIError as exc:
        raise RunFailed(exc, not sent or (over and _no_model_call(path))) from None
    except OSError as exc:
        raise RunFailed(vc.VibeCLIError(f"{vc.LABEL}: run-server request failed: {exc}", "rs_local"),
                        not sent or (over and _no_model_call(path))) from None
    finally:
        with client._lock:
            client._rs_runs.pop(rid, None)
        if sock is not None:
            with contextlib.suppress(Exception):
                marks.update(sock.marks)
            sock.close()
            info["socket"] = sock
        server.finish_run(rid)
        session = ((live.ended or {}).get("sessionId") if live is not None else None)
        server._remove_run_dir(path, export, extra={session} if isinstance(session, str) else set())
        for path_ in files:
            with contextlib.suppress(OSError):
                path_.unlink()

def _no_model_call(path: Path) -> bool:
    return eng.no_model_call(path)


def setup(module: Any, engine: Any) -> None:
    global vc, eng, PinSocket
    vc, eng = module, engine
    globals().update({name: getattr(engine, name) for name in SHARED})
    PinSocket = _make_pin_socket()
