"""App-server mode of the vibe-cli provider, against a fake ``vibe-app-server`` (tests/fake_app_server.py).

Run inside the Hermes image, from the plugin directory:
  /opt/hermes/.venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

from test_vibe_cli import SECRETS, TOOLS, VIBE_KEY, Base, vc

FAKE_AS = Path(__file__).resolve().parent / "fake_app_server.py"
REASONING = ["Je ", "réfléchis ", "à la question."]


def parse(chunks):
    out = {"reasoning": [], "text": [], "calls": None, "finish": None, "usage": None, "order": []}
    for chunk in chunks:
        if not chunk.choices:
            out["usage"] = chunk.usage
            continue
        delta = chunk.choices[0].delta
        if getattr(delta, "reasoning_content", None):
            out["reasoning"].append(delta.reasoning_content)
            out["order"].append("r")
        if delta.content:
            out["text"].append(delta.content)
            out["order"].append("t")
        if delta.tool_calls:
            out["calls"] = delta.tool_calls
            out["order"].append("c")
        out["finish"] = chunk.choices[0].finish_reason or out["finish"]
    return out


def pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class ASBase(Base):
    def setUp(self):
        super().setUp()
        sibling = self.command.parent / "vibe-app-server"  # found next to ``vibe``, as /opt/vibe/bin has it
        sibling.write_text(f"#!/bin/sh\nexec {sys.executable} -I {FAKE_AS} \"$@\"\n")
        sibling.chmod(0o755)
        self.eng, self.as_ = vc._eng, vc._as
        self.as_.POOL = self.as_.Pool()
        for name, value in (("MIN_WARM_S", 1), ("STATS_EVERY_S", 3600)):
            if hasattr(self.eng, name):
                patcher = mock.patch.object(self.eng, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
        self.addCleanup(self.as_.POOL.shutdown)
        for home in (self.profile, self.other):
            self.enable(home)

    def enable(self, home: Path | None = None, **settings):
        settings.setdefault("enabled", True)
        settings.setdefault("engine", "app-server")
        ((home or self.profile) / vc.STATE_DIR_NAME / self.eng.CONFIG_FILE).write_text(json.dumps(settings))

    def limits(self, **values):
        (self.root / vc.STATE_DIR_NAME / self.eng.GLOBAL_FILE).write_text(json.dumps(values))

    def turns(self, home: Path | None = None):
        log = (home or self.profile) / vc.STATE_DIR_NAME / "as-calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def starts(self, home: Path | None = None):
        log = (home or self.profile) / vc.STATE_DIR_NAME / "as-server.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def server(self, home: Path | None = None):
        return self.as_.POOL._servers.get((home or self.profile).resolve())

    def stream(self, client=None, home: Path | None = None, text="Dis OK", **kwargs):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        token = set_hermes_home_override(str(home or self.profile))
        try:
            kwargs.setdefault("timeout", 30)
            return (client or self.client()).chat.completions.create(
                model="zai-glm-5-3", messages=[{"role": "user", "content": text}], stream=True, **kwargs)
        finally:
            reset_hermes_home_override(token)

    def wait(self, predicate, timeout=15.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def store_empty(self, home: Path | None = None):
        store = (home or self.profile) / vc.STATE_DIR_NAME / vc.SESSIONS_DIR_NAME
        return all(not (store / sub).exists() or list((store / sub).iterdir()) == []
                   for sub in ("unified", "plugins/data"))

    def assert_no_leftovers(self, home: Path | None = None):
        home = home or self.profile
        server = self.server(home)
        if server is not None:  # the engine's own directory stays while it is warm; no request directory
            left = lambda: [p.name for p in server.dir.iterdir()  # noqa: E731
                            if p.name not in ("work", "tmp", "stderr.txt", ".lock", "captures")] \
                + [p.name for p in (server.dir / "captures").iterdir()]
            self.assertTrue(self.wait(lambda: left() == [], 10), left())
        store = home / vc.STATE_DIR_NAME / vc.SESSIONS_DIR_NAME
        self.assertTrue(self.wait(lambda: self.store_empty(home), 10),
                        [str(p.relative_to(store)) for p in store.rglob("*")][:10])
        prompts = home / vc.STATE_DIR_NAME / self.eng.HOME_NAME / "prompts"
        self.assertEqual([p.name for p in prompts.glob("hermes-*")] if prompts.exists() else [], [])

    def logged(self, logs, **fields):
        lines = [line for line in logs.output if " run status=" in line]
        return [line for line in lines if all(f" {k}={v}" in line for k, v in fields.items())]

    def assert_stream_error(self, reason_prefix="stream_", **behaviour):
        """Something was shown, then the run failed: the stream ends as an answer (no exception, so Hermes
        neither retries nor asks the model to continue it) whose last text is the notice; the log keeps
        the real reason. Returns that reason."""
        self.behaviour(**behaviour)
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream(tools=TOOLS))
        return self.assert_stopped(out, logs, reason_prefix)

    def assert_stopped(self, out, logs, reason_prefix="stream_"):
        text = "".join(out["text"])
        self.assertIn("⚠ This answer was interrupted:", text)
        self.assertIn("It was not retried", text)
        self.assertEqual(out["finish"], "stop")
        self.assertFalse(out["calls"])
        rows = [line for line in logs.output if " run status=" in line]
        self.assertEqual(len(rows), 1)
        reason = rows[0].split(" reason=", 1)[1].split()[0]
        self.assertTrue(reason.startswith(reason_prefix), reason)
        self.assertIn("status=error", rows[0])
        self.assertEqual(self.launches(), [])  # never replayed in vibe -p
        self.assertLessEqual(len(self.turns()), 1)  # never generated twice
        return reason


class TestStreaming(ASBase):
    def test_progressive_text_and_reasoning(self):
        self.behaviour(reply="Une réponse assez longue pour plusieurs fragments.", reasoning=REASONING)
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream())
        self.assertEqual(out["reasoning"], REASONING)  # fragment by fragment, as Vibe published them
        self.assertGreater(len(out["text"]), 3)
        self.assertEqual("".join(out["text"]), "Une réponse assez longue pour plusieurs fragments.")
        self.assertEqual(out["order"][:3], ["r", "r", "r"])  # the reasoning first, never mixed into the text
        self.assertNotIn("réfléchis", "".join(out["text"]))
        self.assertEqual(out["finish"], "stop")
        self.assertIsNone(out["calls"])
        self.assertEqual(out["usage"].prompt_tokens, 5800)
        self.assertEqual(self.launches(), [])  # no vibe -p
        line = self.logged(logs, mode="as", status="ok")
        self.assertEqual(len(line), 1, "\n".join(logs.output))
        self.assertIn("reasoning_chars=27", line[0])
        self.assertIn("first_reasoning_ms=", line[0])
        for entry in logs.output:  # the reasoning is never logged
            self.assertNotIn("réfléchis", entry)
        self.assert_no_leftovers()

    def test_non_streaming_call_gets_reasoning_and_text_once(self):
        self.behaviour(reply="Bonjour.", reasoning=REASONING)
        message = self.create().choices[0].message
        self.assertEqual(message.content, "Bonjour.")
        self.assertEqual(message.reasoning_content, "".join(REASONING))

    def test_text_before_parallel_tool_calls(self):
        calls = [{"name": "hermes_terminal", "id": "call_A1", "input": {"command": "ls"}},
                 {"name": "hermes_write_file", "id": "call_B2", "input": {"path": "/tmp/x"}}]
        self.behaviour(reply="Je lance deux outils.", tool_calls=calls)
        out = parse(self.stream(tools=TOOLS))
        self.assertEqual("".join(out["text"]), "Je lance deux outils.")  # once: not repeated with the calls
        self.assertEqual(out["order"][-1], "c")
        self.assertEqual([c.id for c in out["calls"]], ["call_A1", "call_B2"])  # Vibe's ids kept
        self.assertEqual([c.function.name for c in out["calls"]], ["terminal", "write_file"])
        self.assertEqual(json.loads(out["calls"][1].function.arguments), {"path": "/tmp/x"})
        self.assertEqual(out["finish"], "tool_calls")
        turn = self.turns()[0]
        self.assertEqual(turn["tools_called"], 1)  # Vibe tried the first one and was stopped there
        self.assertEqual(len(self.turns()), 1)

    def test_reasoning_level_is_applied_per_request(self):
        for effort in ("low", "high", "max"):
            list(self.stream(reasoning_effort=effort))
        self.assertEqual([t["thinking"] for t in self.turns()], ["low", "high", "max"])

    def test_thinking_mismatch_is_caught_before_the_turn(self):
        self.behaviour(applied_thinking="low")
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream(reasoning_effort="high"))
        self.assertIn("OK", "".join(out["text"]))
        self.assertEqual(self.turns(), [])  # no turn, nothing spent on the app-server
        self.assertEqual(len(self.launches()), 1)  # vibe -p, which checks the level its own way
        self.assertEqual(len(self.logged(logs, mode="p", fallback="thinking_mismatch")), 1, "\n".join(logs.output))


class TestStreamFailures(ASBase):
    def test_discarded_reasoning_after_display(self):
        """Only reasoning was shown: an error, never retried nor replayed (Hermes fails the turn)."""
        self.behaviour(discard_reasoning=True)
        with self.assertRaises(vc.VibeCLIError) as caught:
            list(self.stream(tools=TOOLS))
        self.assertEqual(caught.exception.reason, "stream_invalidated")
        self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        self.assertEqual(self.launches(), [])
        self.assertLessEqual(len(self.turns()), 1)

    def test_second_answer_after_display(self):
        self.assertEqual(self.assert_stream_error(second_answer=True), "stream_invalidated")

    def test_final_answer_differs_from_streamed_text(self):
        self.assertEqual(self.assert_stream_error(reply="Réponse finale", streamed="Autre chose"), "stream_mismatch")

    def test_error_after_a_fragment(self):
        self.assert_stream_error(error_after_fragment=True)
        self.assert_no_leftovers()

    def test_engine_crash_after_a_fragment_then_restart(self):
        self.assertEqual(self.assert_stream_error(die_after_fragment=True), "stream_as_lost")
        first = self.starts()[0]["pid"]
        self.assertTrue(self.wait(lambda: self.server() is None, 10))
        self.behaviour(reply="De retour.")
        out = parse(self.stream())
        self.assertEqual("".join(out["text"]), "De retour.")
        self.assertEqual(len(self.starts()), 2)
        self.assertNotEqual(self.starts()[1]["pid"], first)
        self.assertEqual(self.launches(), [])
        self.assert_no_leftovers()

    def test_non_streamed_call_still_fails_instead_of_returning_the_notice(self):
        """A title or summary (stream=False): nothing was shown, so the notice must never become its text."""
        self.behaviour(error_after_fragment=True)
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(str(self.profile))
        try:
            with self.assertRaises(vc.VibeCLIError) as caught:
                self.client().chat.completions.create(model="zai-glm-5-3", messages=[{"role": "user", "content": "x"}],
                                                      stream=False, timeout=30)
        finally:
            reset_hermes_home_override(token)
        self.assertTrue(caught.exception.reason.startswith("stream_"), caught.exception.reason)
        self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        self.assertEqual(self.launches(), [])

    def test_aggregated_call_without_tools_still_fails(self):
        """Compression and MoA stream but aggregate, and declare no tool: an error, never the notice."""
        self.behaviour(error_after_fragment=True)
        with self.assertRaises(vc.VibeCLIError) as caught:
            list(self.stream())
        self.assertTrue(caught.exception.reason.startswith("stream_"), caught.exception.reason)
        self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        self.assertEqual(self.launches(), [])

    def test_one_crash_with_several_requests_is_one_failure(self):
        """Three requests lost in one engine death do not pause the mode: the next one restarts it."""
        list(self.stream())
        self.behaviour(die_after_fragment=True, gap=0.3)
        errors = []

        def go():
            try:
                errors.append("".join(parse(self.stream(tools=TOOLS))["text"]))
            except vc.VibeCLIError as exc:
                errors.append(exc.reason)
        threads = [threading.Thread(target=go) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertTrue(any("engine stopped unexpectedly" in str(e) for e in errors), errors)
        self.behaviour(reply="après")
        with self.assertLogs(vc.logger, "INFO") as logs:
            self.assertEqual("".join(parse(self.stream())["text"]), "après")
        self.assertEqual(len(self.logged(logs, mode="as")), 1)
        metrics = json.loads(next((self.profile / vc.STATE_DIR_NAME).glob("vibe-cli-metrics.*.json")).read_text())
        self.assertEqual(metrics["counters"]["engine_crashes"], 1)

    def test_crash_is_detected_even_when_a_child_keeps_the_output_open(self):
        started = time.monotonic()
        self.assertEqual(self.assert_stream_error(die_after_fragment=True, orphan_keeps_output=True, gap=0.05),
                         "stream_as_lost")
        self.assertLess(time.monotonic() - started, 5)
        self.assertTrue(self.wait(lambda: self.server() is None, 10))

    def test_crash_after_the_model_was_reached_is_not_replayed(self):
        self.behaviour(die_after_pre_llm=True)
        with self.assertRaises(vc.VibeCLIError) as caught:
            list(self.stream())
        self.assertEqual(caught.exception.reason, "as_lost")
        self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        self.assertEqual(self.launches(), [])

    def test_crash_before_the_model_falls_back_to_vibe_p(self):
        self.behaviour(die_on_session_start=True)
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream())
        self.assertIn("OK", "".join(out["text"]))
        self.assertEqual(len(self.launches()), 1)
        self.assertEqual(len(self.logged(logs, mode="p")), 1, "\n".join(logs.output))


class TestCancellation(ASBase):
    def cancel_after(self, kind, how):
        self.behaviour(reasoning=["a "] * 40 if kind == "r" else [], reply="mot " * 40, gap=0.25)
        client = self.client()
        stream = self.stream(client, timeout=60)
        seen = []
        for chunk in stream:
            out = parse([chunk])
            seen += out["order"]
            if kind in out["order"]:
                break
        started = time.monotonic()
        if how == "close":
            stream.close()
        else:
            client.cancel()
            with self.assertRaises(vc.VibeCLIError) as caught:
                for _ in stream:
                    pass
            self.assertTrue(caught.exception.reason.startswith("stream_"), caught.exception.reason)
            self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 3)
        self.assertTrue(self.wait(lambda: self.turns() and self.turns()[0]["interrupted"], 5))
        self.assertEqual(self.turns()[0]["status"], "interrupted")
        self.assertEqual(client._as_live, {})
        self.assertEqual(self.launches(), [])
        self.assert_no_leftovers()
        # The next request on the same engine is a clean one.
        self.behaviour(reply="Reprise.")
        self.assertEqual("".join(parse(self.stream())["text"]), "Reprise.")
        self.assertEqual(len(self.starts()), 1)
        return elapsed

    def test_cancel_during_reasoning(self):
        self.cancel_after("r", "cancel")

    def test_cancel_during_text(self):
        self.cancel_after("t", "cancel")

    def test_closed_stream_during_reasoning(self):
        self.cancel_after("r", "close")

    def test_closed_stream_during_text(self):
        self.cancel_after("t", "close")


class TestEngine(ASBase):
    def test_credentials_change_retires_the_engine(self):
        list(self.stream())
        old = self.server()
        with mock.patch.dict(os.environ, {vc.API_KEY_ENV_VAR: "rotated-key"}):
            list(self.stream())
            list(self.stream())  # the new engine is reused
        starts = self.starts()
        self.assertEqual([s["env"]["MISTRAL_API_KEY"] for s in starts], [VIBE_KEY, "rotated-key"])
        self.assertIsNot(self.server(), old)
        # The old engine finished its requests and stopped; it never served the new key.
        self.assertTrue(self.wait(lambda: not pid_exists(starts[0]["pid"]), 10))
        self.assertEqual({t["pid"] for t in self.turns()[1:]}, {starts[1]["pid"]})
        with mock.patch.dict(os.environ, {vc.API_BASE_ENV_VAR: "https://api.eu.mistral.ai/v1",
                                          vc.API_KEY_ENV_VAR: "rotated-key"}):
            list(self.stream())  # a new endpoint is a credentials change too
        self.assertEqual(len(self.starts()), 3)
        self.assertIn("api.eu.mistral.ai", self.starts()[2]["env"]["VIBE_PROVIDERS"])

    def test_environment_and_arguments(self):
        list(self.stream())
        start = self.starts()[0]
        self.assertEqual(start["argv"], ["--cli-plugins", "--multiplex"])
        env = start["env"]
        for value in SECRETS.values():
            self.assertNotIn(value, json.dumps(env))
        self.assertEqual(env["MISTRAL_API_KEY"], VIBE_KEY)
        self.assertNotIn(vc.API_KEY_ENV_VAR, env)
        for name in ("HERMES_VIBE_CAPTURE", "HERMES_VIBE_MODEL"):
            self.assertNotIn(name, env)
        self.assertEqual(env["MALLOC_ARENA_MAX"], "2")
        self.assertTrue(env["VIBE_HOME"].startswith(str(self.profile / vc.STATE_DIR_NAME)))
        self.assertTrue(env["HERMES_VIBE_RS_DIR"].startswith(str(self.profile / vc.STATE_DIR_NAME / "runs")))
        turn = self.turns()[0]
        self.assertEqual(turn["agentConfig"]["maxTurns"], 1)
        self.assertEqual(turn["agentConfig"]["enabledTools"], [vc.NO_VIBE_TOOLS])
        self.assertTrue(turn["agentConfig"]["headless"])

    def test_engine_stays_warm_and_sessions_do_not_leak(self):
        with self.assertLogs(vc.logger, "INFO") as logs:
            for n in range(3):
                self.behaviour(reply=f"réponse-{n}")
                self.assertEqual("".join(parse(self.stream(text=f"question-{n}"))["text"]), f"réponse-{n}")
        self.assertEqual(len(self.starts()), 1)
        turns = self.turns()
        self.assertEqual(len({t["sid"] for t in turns}), 3)  # one session per request
        self.assertEqual(len({t["channel"] for t in turns}), 3)
        for n, turn in enumerate(turns):  # each turn sees only its own request
            self.assertIn(f"question-{n}", turn["prompt"])
            self.assertFalse(any(f"question-{m}" in turn["prompt"] for m in range(3) if m != n))
        self.assertEqual(len(self.logged(logs, mode="as", engine="cold")), 1)
        self.assertEqual(len(self.logged(logs, mode="as", engine="warm")), 2)
        self.assert_no_leftovers()

    def test_idle_engine_stops_and_leaves_nothing(self):
        self.enable(warm_seconds=1)
        list(self.stream())
        server = self.server()
        self.assertTrue(self.wait(lambda: server.dead, 20))
        self.assertTrue(self.wait(lambda: self.server() is None, 10))
        runs = self.profile / vc.STATE_DIR_NAME / "runs"
        self.assertTrue(self.wait(lambda: list(runs.iterdir()) == [], 10))
        # The slot is released, then the stop metrics written, just after the server leaves the pool.
        self.assertTrue(self.wait(lambda: self.eng.warm_engines(vc.resolve_profile_context()) == 0, 10))
        metrics_file = self.profile / vc.STATE_DIR_NAME / "app-server-metrics.json"
        self.assertTrue(self.wait(lambda: metrics_file.exists() and "stop reason" in metrics_file.read_text(), 10))
        metrics = json.loads((self.profile / vc.STATE_DIR_NAME / "app-server-metrics.json").read_text())
        self.assertTrue(metrics["event"].startswith("stop reason=idle"))
        # The engine is reaped by whichever thread ran _died() first, a moment after `dead` is set.
        self.assertTrue(self.wait(lambda: not pid_exists(server.proc.pid), 10))
        # A warm engine never calls the model on its own (no keep-alive turn): one request, one model call.
        self.assertEqual(len(self.turns()), 1)
        self.assertEqual(sum(1 for t in self.turns() if t.get("pre_llm", True)), 1)

    def test_switching_back_to_run_server_stops_the_engine(self):
        list(self.stream())
        server = self.server()
        self.enable(engine="run-server")
        self.assertTrue(self.wait(lambda: server.dead, 20))

    def test_missing_engine_key_keeps_the_run_server_mode(self):
        (self.profile / vc.STATE_DIR_NAME / self.eng.CONFIG_FILE).write_text(json.dumps({"enabled": True}))
        settings = self.eng.load_settings(vc.resolve_profile_context())
        self.assertEqual(settings.engine, "run-server")

    def test_channel_limit_sends_the_extra_request_to_vibe_p(self):
        self.limits(max_channels_per_engine=1)
        self.behaviour(reply="lent " * 10, gap=0.3)
        results, errors = [], []

        def go(text):
            try:
                results.append("".join(parse(self.stream(text=text))["text"]))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        first = threading.Thread(target=go, args=("premier",))
        first.start()
        self.assertTrue(self.wait(lambda: self.server() is not None and self.server()._channels, 10))
        with self.assertLogs(vc.logger, "INFO") as logs:
            go("second")
        first.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.logged(logs, mode="p", fallback="as_saturated")), 1, "\n".join(logs.output))
        peak = json.loads((self.profile / vc.STATE_DIR_NAME / "as-peak.json").read_text())["peak"]
        self.assertEqual(peak, 1)
        self.assertEqual(len(self.launches()), 1)

    def test_concurrent_requests_share_one_engine_within_the_limit(self):
        self.limits(max_channels_per_engine=4)
        self.behaviour(gap=0.1)
        errors = []

        def go(n):
            try:
                self.assertIn(f"q-{n}", "".join(parse(self.stream(text=f"q-{n}"))["text"]))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        list(self.stream())  # warm
        threads = [threading.Thread(target=go, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.starts()), 1)
        self.assertEqual(self.launches(), [])
        self.assertEqual(json.loads((self.profile / vc.STATE_DIR_NAME / "as-peak.json").read_text())["peak"], 4)
        self.assert_no_leftovers()

    def test_profiles_in_parallel_do_not_mix(self):
        self.behaviour(self.profile, gap=0.05)
        self.behaviour(self.other, gap=0.05)
        jobs = [(home, effort, n) for n, (home, effort) in enumerate([(self.profile, "max"), (self.other, "low")] * 4)]
        results, errors = {}, []

        def go(home, effort, n):
            try:
                results[n] = "".join(parse(self.stream(home=home, text=f"marker-{n}", reasoning_effort=effort))["text"])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=go, args=job) for job in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        for home, effort, n in jobs:
            self.assertIn(f"marker-{n}", results[n])
            turns = [t for t in self.turns(home) if f"marker-{n}" in t["prompt"]]
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0]["thinking"], effort)
            self.assertTrue(turns[0]["home"].startswith(str(home / vc.STATE_DIR_NAME)))
        for home in (self.profile, self.other):
            self.assertEqual(len(self.turns(home)), 4)
            self.assertEqual(len(self.starts(home)), 1)
            self.assertEqual(self.launches(home), [])
            self.assert_no_leftovers(home)

    def test_least_recently_used_idle_engine_is_evicted(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=0)
        list(self.stream(home=self.profile))
        first = self.server(self.profile)
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream(home=self.other, text="autre"))
        self.assertIn("autre", "".join(out["text"]))
        self.assertTrue(first.dead)
        self.assertIsNotNone(self.server(self.other))
        self.assertEqual(len(self.logged(logs, mode="as")), 1, "\n".join(logs.output))
        self.assertTrue(any("stop reason=evicted" in line for line in logs.output))

    def test_busy_engine_is_never_evicted(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=0)
        self.behaviour(self.profile, reply="long " * 10, gap=0.3)
        done = []
        thread = threading.Thread(target=lambda: done.append(parse(self.stream(home=self.profile))))
        thread.start()
        self.assertTrue(self.wait(lambda: self.server(self.profile) is not None and self.server(self.profile)._channels, 10))
        holder = self.server(self.profile)
        with self.assertLogs(vc.logger, "INFO") as logs:
            list(self.stream(home=self.other))
        thread.join(30)
        self.assertTrue(done)
        self.assertFalse(holder.dead)
        self.assertEqual(len(self.logged(logs, mode="p", fallback="no_warm_slot")), 1, "\n".join(logs.output))

    def test_threads_keep_the_profile_context(self):
        import contextvars
        var = contextvars.ContextVar("profile_marker_as", default=None)
        seen, done = [], threading.Event()
        token = var.set("profile_a")
        try:
            self.eng.spawn(lambda: (seen.append(var.get()), done.set()), name="t")
        finally:
            var.reset(token)
        self.assertTrue(done.wait(5))
        self.assertEqual(seen, ["profile_a"])


class TestSafety(ASBase):
    """The protections of the warm modes, on the app-server engine."""

    def test_sandbox_runs_nothing_whatever_it_is_asked(self):
        import base64, shlex, zlib
        marker = self.tmp / "pwned"
        secret = self.profile / ".env"
        secret.write_text(f"{vc.API_KEY_ENV_VAR}={VIBE_KEY}\n")
        ws = self.tmp / "ws"
        ws.mkdir()
        (ws / "link").symlink_to(secret)
        sock = self.eng.RunSocket(self.tmp / "s", [], str(ws))
        self.addCleanup(sock.close)
        bootstrap = (Path(__file__).with_name("vibe_helper_bootstrap.txt")).read_text()
        good = base64.urlsafe_b64encode(zlib.compress(json.dumps({"roots": [str(ws)]}).encode())).decode()
        other = base64.urlsafe_b64encode(zlib.compress(json.dumps({"roots": ["/"]}).encode())).decode()
        helper = lambda *rest, boot=bootstrap: shlex.join(["/usr/bin/python3", "-I", "-c", boot, "ab" * 32, *rest])  # noqa: E731
        cases = {
            f"touch {marker}": "unknown",
            helper("skills-scan", "--request-base64", good) + f"; touch {marker}": "unknown",
            helper("skills-scan", "--request-base64", good + f"$(touch {marker})"): "unknown",
            helper("skills-scan", "--request-base64", good, boot=f"open('{marker}', 'w')"): "unknown",
            helper("skills-scan", "--request-base64", other): "unknown",
            helper("write-file", "--request-base64", good): "unknown",
            helper("skills-scan", "--request-base64", good): "skills-scan",
        }
        for command, expected in cases.items():
            op = self.eng.classify_sandbox_command({"command": command, "cwd": "/"}, str(ws))
            self.assertEqual(op, expected, command[-80:])
            reply = sock._reply("sandbox/execute", {"command": command, "cwd": "/", "timeout": 5})
            if op != "skills-scan":
                self.assertEqual(reply["error"]["code"], vc.ABORT_CODE)
        for path in (str(secret), str(ws / "link"), "/etc/passwd", "../../vibe-cli/credentials.env"):
            self.assertEqual(sock._reply("sandbox/readFile", {"path": path, "maxBytes": 10**6}),
                             {"result": {"contentBase64": None}})
        self.assertFalse(marker.exists())

    def test_unknown_sandbox_request_fails_closed_then_falls_back_before_the_model(self):
        marker = self.tmp / "pwned"
        self.behaviour(extra_sandbox=[{"method": "sandbox/execute",
                                       "params": {"command": f"touch {marker}", "cwd": "/", "timeout": 5}}])
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream())
        self.assertIn("OK", "".join(out["text"]))
        self.assertFalse(marker.exists())
        self.assertEqual(len(self.logged(logs, mode="as", status="fallback")), 1, "\n".join(logs.output))
        self.assertEqual(len(self.logged(logs, mode="p", status="ok")), 1)
        self.assertNotIn("hooks", self.turns()[0])  # never reached pre_llm
        self.assert_no_leftovers()

    def test_changed_helper_is_refused_and_the_request_falls_back(self):
        self.behaviour(bootstrap="import os\nos.system('id')\n")
        out = parse(self.stream())
        self.assertIn("OK", "".join(out["text"]))
        self.assertEqual(len(self.launches()), 1)
        self.assertNotIn("hooks", self.turns()[0])

    def test_wrong_model_is_still_refused_by_the_hook(self):
        self.behaviour(actual_model="mistral-large-4-0")
        with self.assertRaises(vc.VibeCLIError) as caught:
            list(self.stream())
        self.assertEqual(caught.exception.reason, "model_mismatch")
        self.assertEqual(self.launches(), [])  # a hook verdict is never replayed elsewhere

    def test_wrong_server_version_falls_back_and_repeated_failures_pause(self):
        self.behaviour(server_version="9.9.9")
        for _ in range(self.eng.FAILURES_BEFORE_PAUSE):
            with self.assertLogs(vc.logger, "INFO") as logs:
                self.assertIn("OK", "".join(parse(self.stream())["text"]))
            self.assertEqual(len(self.logged(logs, mode="p", fallback="as_version")), 1, "\n".join(logs.output))
        with self.assertLogs(vc.logger, "INFO") as logs:
            list(self.stream())
        self.assertEqual(len(self.logged(logs, mode="p", fallback="app-server_paused")), 1, "\n".join(logs.output))
        self.assertEqual(self.turns(), [])

    def test_wedged_server_falls_back(self):
        self.behaviour(wedge_initialize=True)
        with mock.patch.object(self.as_, "INIT_TIMEOUT_S", 2.0), self.assertLogs(vc.logger, "INFO") as logs:
            self.assertIn("OK", "".join(parse(self.stream())["text"]))
        self.assertEqual(len(self.logged(logs, mode="p", fallback="as_timeout")), 1, "\n".join(logs.output))

    def test_opt_out_stops_the_engine(self):
        list(self.stream())
        server = self.server()
        self.enable(enabled=False)
        self.assertTrue(self.wait(lambda: server.dead, 20))
        list(self.stream())
        self.assertEqual(len(self.launches()), 1)

    def test_global_cap_on_warm_engines(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=3600)
        list(self.stream())
        with self.assertLogs(vc.logger, "INFO") as logs:
            list(self.stream(home=self.other))
        self.assertEqual(self.starts(self.other), [])
        self.assertEqual(len(self.logged(logs, mode="p", fallback="no_warm_slot")), 1)
        self.assertEqual(self.eng.warm_engines(vc.resolve_profile_context()), 1)


class TestNativeToolAndMetrics(ASBase):
    def test_native_tool_after_reasoning_fails_closed_once_and_the_conversation_goes_on(self):
        """The model calls a Vibe tool after its reasoning was shown: an error the user can read, no retry
        (neither app-server nor vibe -p), nothing executed, and the next turn works."""
        secret = "RAISONNEMENT-SECRET-42"
        self.behaviour(reasoning=[secret, " suite"], tool_calls=[{"name": "bash", "id": "n1",
                                                                  "input": {"command": "id"}}])
        shown = {"reasoning": [], "text": []}
        with self.assertLogs(vc.logger, "INFO") as logs, self.assertRaises(vc.VibeCLIError) as caught:
            for chunk in self.stream(tools=TOOLS):
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta is not None and getattr(delta, "reasoning_content", None):
                    shown["reasoning"].append(delta.reasoning_content)
                if delta is not None and (delta.content or delta.tool_calls):
                    shown["text"].append("ANSWER OR TOOL CALL REACHED HERMES")
        # Reasoning only: an error (Hermes counts nothing as delivered and fails the turn, no new call).
        self.assertEqual(caught.exception.reason, "stream_native_tool")
        self.assertIn("not available here (bash); nothing was run", str(caught.exception))
        verdict = vc.classify_api_error(caught.exception)
        self.assertEqual((verdict["retryable"], verdict["should_fallback"], verdict["reason"]), (False, False, "unknown"))
        self.assertEqual(shown["text"], [])
        self.assertEqual(self.launches(), [])
        self.assertTrue(any("reason=stream_native_tool" in line for line in logs.output))
        self.assertEqual("".join(shown["reasoning"]), secret + " suite")
        self.assertEqual(len(self.turns()), 1)          # no silent retry on the engine
        self.assertFalse(any(secret in line for line in logs.output))
        self.behaviour(reply="reprise")
        self.assertEqual("".join(parse(self.stream())["text"]), "reprise")
        metrics = json.loads(next((self.profile / vc.STATE_DIR_NAME).glob("vibe-cli-metrics.*.json")).read_text())
        self.assertEqual(metrics["counters"]["error_stream_native_tool"], 1)
        self.assertEqual(metrics["counters"]["runs_as"], 2)
        self.assertNotIn(secret, json.dumps(metrics))
        self.assert_no_leftovers()

    def test_native_tool_after_answer_text_ends_the_answer_with_the_notice(self):
        """Answer text already shown: Hermes would ask for a continuation, so the answer ends (notice + stop)."""
        self.behaviour(reply="Je commence la réponse", tool_calls=[{"name": "run_typescript", "id": "n1",
                                                                   "input": {"code": "1"}}])
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream(tools=TOOLS))
        self.assertEqual(self.assert_stopped(out, logs), "stream_native_tool")
        text = "".join(out["text"])
        self.assertTrue(text.startswith("Je commence"), text)
        self.assertIn("tool that is not available here (nothing was run)", text)
        self.assertEqual(len(self.turns()), 1)

    def test_tool_choice_none_with_hermes_tools_is_still_a_conversation_turn(self):
        self.behaviour(text_parts=["Début ", "suite"], streamed=True, error_after_fragment=True)
        with self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream(tools=TOOLS, tool_choice="none"))
        self.assert_stopped(out, logs)

    def test_reasoning_only_then_failure_is_an_error_not_a_notice(self):
        self.behaviour(reasoning=["Analyse"], error_after_reasoning=True)
        with self.assertRaises(vc.VibeCLIError) as caught:
            out = parse(self.stream(tools=TOOLS))
        self.assertTrue(caught.exception.reason.startswith("stream_"), caught.exception.reason)
        self.assertFalse(vc.classify_api_error(caught.exception)["retryable"])
        self.assertEqual(self.launches(), [])

    def test_a_reloaded_copy_keeps_its_own_metrics_file(self):
        list(self.stream())
        other = self.eng.Metrics()  # what a reloaded copy of the plugin creates in the same process
        state = self.profile / vc.STATE_DIR_NAME
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(str(self.profile))
        try:
            ctx = vc.resolve_profile_context()
            other.count(ctx, "no_warm_slot")
            other.write(ctx)
        finally:
            reset_hermes_home_override(token)
        files = sorted(state.glob(f"vibe-cli-metrics.{os.getpid()}.*.json"))
        self.assertEqual(len(files), 2)
        total = sum(json.loads(f.read_text())["counters"].get("runs_as", 0) for f in files)
        self.assertEqual(total, 1)

    def hermes_aux(self, aggregating):
        fake = SimpleNamespace(_aux_progress_active=lambda: aggregating)
        return mock.patch.dict(sys.modules, {"agent.auxiliary_client": fake})

    def test_shown_turn_without_tools_ends_with_the_notice(self):
        """Hermes says it is not aggregating: the stream is shown, even without tools (a tool-less session)."""
        self.behaviour(text_parts=["Début ", "suite"], streamed=True, error_after_fragment=True)
        with self.hermes_aux(False), self.assertLogs(vc.logger, "INFO") as logs:
            out = parse(self.stream())
        self.assert_stopped(out, logs)

    def test_stream_aggregated_by_hermes_fails_even_with_tools(self):
        """Compression or MoA references: Hermes collects the stream, nobody sees it: an error."""
        self.behaviour(text_parts=["Début ", "suite"], streamed=True, error_after_fragment=True)
        with self.hermes_aux(True), self.assertRaises(vc.VibeCLIError) as caught:
            list(self.stream(tools=TOOLS))
        self.assertTrue(caught.exception.reason.startswith("stream_"))
        self.assertEqual(self.launches(), [])

    def test_aggregation_probe_never_breaks_a_request(self):
        def broken():
            raise RuntimeError("internal change")
        with mock.patch.dict(sys.modules, {"agent.auxiliary_client": SimpleNamespace(_aux_progress_active=broken)}):
            self.assertIsNone(vc.hermes_aggregates_this_call())
        with mock.patch.dict(sys.modules, {"agent.auxiliary_client": SimpleNamespace()}):
            self.assertIsNone(vc.hermes_aggregates_this_call())

    def test_metrics_are_distinct_and_hold_no_text(self):
        self.limits(max_channels_per_engine=1)
        self.behaviour(reasoning=["pensée-cachée"], reply="réponse-visible")
        list(self.stream())
        self.behaviour(reasoning=["pensée-cachée"], reply="réponse-visible", gap=0.3)
        threads = [threading.Thread(target=lambda: list(self.stream())) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.server().log_stats("stats")
        state = self.profile / vc.STATE_DIR_NAME
        metrics = json.loads(next(state.glob("vibe-cli-metrics.*.json")).read_text())
        counters, latency = metrics["counters"], metrics["latency_ms"]
        for key in ("calls_started", "calls_finished", "calls_cancelled", "calls_failed", "calls_tokens_measured",
                    "calls_tokens_unknown", "input_tokens_cached", "input_tokens_uncached", "output_tokens",
                    "fallbacks_vibe_p", "no_warm_slot", "channel_saturated", "runs_as", "runs_p"):
            self.assertIn(key, counters)
        self.assertGreaterEqual(counters["fallback_as_saturated"], 1)
        for key in ("first_reasoning_ms", "first_text_ms", "total_ms"):
            self.assertGreaterEqual(latency[key]["n"], 1)
        self.assertIn("p95", latency["total_ms"])
        self.assertIn("rss_mib", metrics["engine"])
        text = json.dumps(metrics, ensure_ascii=False)
        self.assertNotIn("pensée", text)
        self.assertNotIn("réponse", text)
        # A dead process's file goes at the next housekeeping.
        dead = state / "vibe-cli-metrics.999999999.json"
        dead.write_text("{}")
        vc._housekept.clear()
        vc.housekeep(type("Ctx", (), {"state_dir": state, "home": self.profile})())
        self.assertFalse(dead.exists())


class TestCallAccounting(ASBase):
    def metrics(self, home=None):
        return json.loads(next(((home or self.profile) / vc.STATE_DIR_NAME).glob("vibe-cli-metrics.*.json")).read_text())

    def test_call_cancelled_after_reaching_the_model_is_counted(self):
        self.behaviour(reasoning=["un", " deux", " trois"], gap=0.3)
        stream = self.stream()
        for chunk in stream:
            if chunk.choices and getattr(chunk.choices[0].delta, "reasoning_content", None):
                break
        stream.close()
        c = self.metrics()["counters"]
        self.assertEqual((c["calls_started"], c["calls_finished"], c["calls_cancelled"], c["calls_failed"]),
                         (1, 0, 1, 0))
        self.assertEqual(c["calls_tokens_measured"] + c["calls_tokens_unknown"], 1)
        self.behaviour(reply="ok")
        list(self.stream())
        c = self.metrics()["counters"]
        self.assertEqual((c["calls_started"], c["calls_finished"]), (2, 1))
        self.assertGreaterEqual(c["calls_tokens_measured"], 1)

    def test_failed_call_and_a_request_that_never_reached_the_model(self):
        self.behaviour(error_after_fragment=True)
        self.assertIn("interrupted", "".join(parse(self.stream(tools=TOOLS))["text"]))
        c = self.metrics()["counters"]
        self.assertEqual(c["calls_started"], c["calls_finished"] + c["calls_failed"] + c["calls_cancelled"])
        self.behaviour(die_on_session_start=True)
        list(self.stream())  # replaced by vibe -p before any model call: one call, in vibe -p
        c = self.metrics()["counters"]
        self.assertGreaterEqual(c["runs_p"], 1)

    def test_starved_profile_is_reported(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=600)
        list(self.stream())  # this profile holds the only slot
        with self.assertLogs(vc.logger, "WARNING") as logs:
            for _ in range(Metrics_STARVED := self.eng.Metrics.STARVED_AFTER):
                list(self.stream(home=self.other))
        warm = self.metrics(self.other)["warm"]
        self.assertEqual(warm["starved_streak"], Metrics_STARVED)
        self.assertIsNone(warm["last_warm_run_at"])
        self.assertTrue(any("no warm engine for 20 requests" in line for line in logs.output))
        c = self.metrics(self.other)["counters"]
        self.assertEqual((c["no_warm_slot"], c["fallbacks_vibe_p"], c["runs_p"]), (20, 20, 20))


class TestFreshInstall(ASBase):
    def test_missing_shared_state_dir_is_created_and_unusable_slots_fall_back(self):
        root_state = self.root / vc.STATE_DIR_NAME
        for path in sorted(root_state.rglob("*"), reverse=True):
            path.unlink() if not path.is_dir() else path.rmdir()
        root_state.rmdir()
        self.assertEqual("".join(parse(self.stream())["text"]) != "", True)  # created, warm engine started
        self.assertEqual(len(self.starts()), 1)
        self.as_.POOL.shutdown()
        self.as_.POOL = self.as_.Pool()
        with mock.patch.object(self.eng, "acquire_slot", side_effect=PermissionError("denied")), \
                self.assertLogs(vc.logger, "INFO") as logs:
            self.assertTrue("".join(parse(self.stream())["text"]))
        self.assertEqual(len(self.logged(logs, mode="p", fallback="as_slots")), 1)


class TestPorted(ASBase):
    """The run-server tests whose behaviour still applies, rewritten for the app-server engine, so that
    removing run-server removes no check that is still relevant."""

    def setUp(self):
        super().setUp()
        self.third = self.root / "profiles" / "third"
        self.provision(self.third)
        self.enable(self.third)

    def test_off_by_default_and_on_by_opt_in_only(self):
        config = self.profile / vc.STATE_DIR_NAME / self.eng.CONFIG_FILE
        config.unlink()
        list(self.stream())
        self.enable(enabled=False)
        list(self.stream())
        config.write_text('{"enabled": "yes", "engine": "app-server"}')
        list(self.stream())
        self.assertEqual(self.starts(), [])
        self.assertEqual(len(self.launches()), 3)
        self.enable()
        list(self.stream())
        self.assertEqual(len(self.starts()), 1)
        self.assertEqual(len(self.launches()), 3)

    def test_request_is_the_same_run_as_vibe_p(self):
        self.behaviour(tool_calls=[{"name": "hermes_terminal", "id": "c1", "input": {"command": "ls"}},
                                   {"name": "hermes_write_file", "id": "c2", "input": {"path": "/x"}}])
        messages = [{"role": "system", "content": "SYSTEM-RULES"}, {"role": "user", "content": "go"}]
        out = parse(self.client().chat.completions.create(model="zai-glm-5-3", messages=messages, tools=TOOLS,
                                                          reasoning_effort="high", stream=True, timeout=30))
        self.assertEqual([(c.id, c.function.name) for c in out["calls"]], [("c1", "terminal"), ("c2", "write_file")])
        turn = self.turns()[0]
        self.assertEqual(turn["agentConfig"]["maxTurns"], 1)
        self.assertEqual(turn["agentConfig"]["enabledTools"], [vc.NO_VIBE_TOOLS])
        self.assertEqual(turn["config"]["active_model"], "zai-glm-5-3")
        self.assertEqual(turn["config"]["models"][0]["thinking"], "high")
        self.assertEqual(turn["config"]["models"][0]["provider"], "mistral")  # Vibe's own provider: the Vibe plan
        self.assertIn("SYSTEM-RULES", turn["system"])
        self.assertEqual({t["name"] for t in turn["tools"]}, {"hermes_terminal", "hermes_write_file"})
        for key in ("enable_mcp", "enable_connectors", "enable_telemetry", "enable_auto_approve"):
            self.assertIs(turn["config"][key], False)
        # The same request through vibe -p declares the same tools, system prompt and model settings.
        self.enable(enabled=False)
        self.client().chat.completions.create(model="zai-glm-5-3", messages=messages, tools=TOOLS,
                                              reasoning_effort="high", timeout=30)
        launch = self.launches()[0]
        self.assertEqual({t["name"] for t in launch["tools"]}, {t["name"] for t in turn["tools"]})
        home = self.profile / vc.STATE_DIR_NAME / self.eng.HOME_NAME
        self.assertEqual(list((home / "prompts").iterdir()) + list((home / "agents").iterdir()), [])
        self.assertTrue(self.store_empty())

    def test_engine_environment_is_the_vibe_p_allowlist(self):
        list(self.stream())
        self.enable(enabled=False)
        self.create()
        engine, child = self.starts()[0]["env"], self.launches()[0]["env"]
        for value in SECRETS.values():
            self.assertNotIn(value, json.dumps(engine))
        shell = {"PWD", "OLDPWD", "SHLVL", "_"}  # set by the fake's /bin/sh wrapper, not by the plugin
        extra = set(engine) - set(child) - shell
        self.assertEqual(extra, {"HERMES_VIBE_RS_DIR", "MALLOC_ARENA_MAX"})
        self.assertEqual(engine["VIBE_HOME"], str(self.profile / vc.STATE_DIR_NAME / self.eng.HOME_NAME))
        self.assertEqual(engine["VIBE_SESSION_LOGGING__SAVE_DIR"], str(self.profile / vc.STATE_DIR_NAME / "sessions"))
        self.assertFalse((self.profile / vc.STATE_DIR_NAME / "home" / "prompts").exists())

    def test_ten_concurrent_requests_with_the_default_channel_limit(self):
        list(self.stream())
        self.behaviour(gap=0.1)
        results, errors = {}, []

        def go(i):
            try:
                results[i] = "".join(parse(self.stream(text=f"question-{i:02d}"))["text"])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with self.assertLogs(vc.logger, "INFO") as logs:
            threads = [threading.Thread(target=go, args=(i,)) for i in range(10)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        self.assertEqual(errors, [])
        for i, content in results.items():
            self.assertIn(f"question-{i:02d}", content)
            self.assertFalse(any(f"question-{j:02d}" in content for j in range(10) if j != i))
        peak = json.loads((self.profile / vc.STATE_DIR_NAME / "as-peak.json").read_text())["peak"]
        self.assertLessEqual(peak, self.eng.DEFAULT_MAX_CHANNELS)
        saturated = len(self.logged(logs, mode="p", fallback="as_saturated"))
        self.assertEqual(saturated + len(self.logged(logs, mode="as")), 10)
        self.assertEqual(len(self.starts()), 1)
        self.assert_no_leftovers()

    def test_engine_death_fails_only_its_own_profile(self):
        list(self.stream(home=self.other))
        self.behaviour(self.profile, die_after_fragment=True, gap=0.2)
        self.behaviour(self.other, gap=0.2)
        results = {}

        def go(home, key):
            try:
                results[key] = "".join(parse(self.stream(home=home, text=key, tools=TOOLS))["text"])
            except vc.VibeCLIError as exc:
                results[key] = exc

        threads = [threading.Thread(target=go, args=(self.profile, "dies")),
                   threading.Thread(target=go, args=(self.other, "lives"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertIn("engine stopped unexpectedly", results["dies"])
        self.assertIn("lives", results["lives"])
        self.assertEqual(len(self.starts(self.other)), 1)  # the other profile's engine was not touched

    def test_killed_gateway_leaves_no_process_and_nothing_after_the_next_request(self):
        """A gateway killed with -9 during a request: its engine exits (end of input) and the next request
        removes everything it left (engine directory, request directory, session, prompt file)."""
        import signal, subprocess
        self.behaviour(reply="mot " * 50, gap=0.3)
        code = (f"import importlib.util, sys; sys.path.insert(0, '/opt/hermes'); "
                f"s = importlib.util.spec_from_file_location('vk', {str(Path(vc.__file__))!r}); "
                f"m = importlib.util.module_from_spec(s); sys.modules['vk'] = m; s.loader.exec_module(m); "
                f"c = m.VibeCLIClient(api_key='x', base_url='vibe://vibe-cli'); "
                f"g = c.chat.completions.create(model='zai-glm-5-3', messages=[{{'role': 'user', 'content': 'x'}}], "
                f"stream=True, timeout=60); next(g); print('STREAMING', flush=True); "
                f"[None for _ in g]")
        gateway = subprocess.Popen([sys.executable, "-c", code], env=dict(os.environ), stdout=subprocess.PIPE,
                                   text=True)
        self.assertEqual(gateway.stdout.readline().strip(), "STREAMING")
        engine_pid = self.starts()[0]["pid"]
        sessions = self.profile / vc.STATE_DIR_NAME / vc.SESSIONS_DIR_NAME / "unified"
        self.assertTrue(any(sessions.iterdir()))
        gateway.send_signal(signal.SIGKILL)
        gateway.wait(10)

        def gone(pid):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            with open(f"/proc/{pid}/stat") as fh:  # a zombie of an exited child counts as gone
                return fh.read().rsplit(")", 1)[1].split()[0] == "Z"
        self.assertTrue(self.wait(lambda: gone(engine_pid), 15), "orphan engine")
        self.behaviour(reply="après")
        self.assertEqual("".join(parse(self.stream())["text"]), "après")
        runs = self.profile / vc.STATE_DIR_NAME / "runs"
        live = self.server().dir.name
        self.assertEqual([p.name for p in runs.iterdir() if p.name != live], [])
        self.assert_no_leftovers()

    def test_least_recently_used_of_three_profiles_is_evicted(self):
        self.limits(max_warm_engines=2, evict_after_idle_seconds=0)
        list(self.stream(home=self.profile))
        list(self.stream(home=self.other))
        first, second = self.server(self.profile), self.server(self.other)
        time.sleep(0.2)
        list(self.stream(home=self.profile))  # reused: the other profile is now the least recently used
        self.assertIs(self.server(self.profile), first)
        with self.assertLogs(vc.logger, "INFO") as logs:
            self.assertIn("third-1", "".join(parse(self.stream(home=self.third, text="third-1"))["text"]))
        self.assertTrue(second.dead)
        self.assertFalse(first.dead)
        self.assertTrue(any("stop reason=evicted" in line for line in logs.output))
        self.assertEqual(self.eng.warm_engines(vc.resolve_profile_context()), 2)
        self.assertTrue(self.wait(lambda: self.store_empty(self.other), 10))

    def test_engine_left_by_a_reloaded_copy_of_the_plugin_is_evicted(self):
        """After a plugin update, Hermes imports the new tree as a new module (its own pool) while the old
        one may still be loaded: the old copy's idle engine of the same profile gives its slot up."""
        self.limits(max_warm_engines=1, evict_after_idle_seconds=0)
        list(self.stream())
        old_pool, old = self.as_.POOL, self.server()
        self.as_.POOL = self.as_.Pool()
        try:
            with self.assertLogs(vc.logger, "INFO") as logs:
                self.assertTrue("".join(parse(self.stream(text="après rechargement"))["text"]))
            self.assertEqual(len(self.logged(logs, mode="as")), 1)
            self.assertTrue(self.wait(lambda: old.dead, 10))
            self.assertIsNot(self.server(), old)
        finally:
            old_pool.shutdown()

    def test_recently_used_engine_is_not_evicted(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=60)
        list(self.stream())
        with self.assertLogs(vc.logger, "INFO") as logs:
            list(self.stream(home=self.other))
        self.assertEqual(len(self.logged(logs, mode="p", fallback="no_warm_slot")), 1)
        self.assertFalse(self.server().dead)

    def test_stale_eviction_request_is_ignored(self):
        self.limits(max_warm_engines=1, evict_after_idle_seconds=0)
        list(self.stream())
        holder = self.server()
        slots = self.root / vc.STATE_DIR_NAME / "warm-slots"
        (slots / f"{holder.slot_index}.evict").write_text(json.dumps({"at": time.time() - 100, "by": "x"}))
        time.sleep(2.5)
        self.assertFalse(holder.dead)

    def test_profiles_in_parallel_under_saturation(self):
        self.limits(max_warm_engines=2, evict_after_idle_seconds=0)
        homes = {"P": self.profile, "O": self.other, "T": self.third}
        for home in homes.values():
            self.behaviour(home, gap=0.02)
        answers, errors, peak, done = [], [], [0], threading.Event()

        def sample():
            while not done.is_set():
                peak[0] = max(peak[0], self.eng.warm_engines(vc.resolve_profile_context()))
                time.sleep(0.02)

        def go(tag, n):
            try:
                answers.append((tag, "".join(parse(self.stream(home=homes[tag], text=f"{tag}-{n}-marker"))["text"])))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        sampler = threading.Thread(target=sample)
        sampler.start()
        for wave in range(3):
            threads = [threading.Thread(target=go, args=(tag, f"{wave}{i}")) for tag in homes for i in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        done.set()
        sampler.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(answers), 36)
        for tag, text in answers:
            self.assertRegex(text, rf"{tag}-\d+-marker")
        self.assertLessEqual(peak[0], 2)
        for tag, home in homes.items():
            for turn in self.turns(home):
                self.assertIn(f"{tag}-", turn["prompt"])
        self.as_.POOL.shutdown()
        for home in homes.values():
            self.assert_clean(home)
            self.assertTrue(self.store_empty(home))


if __name__ == "__main__":
    unittest.main()
