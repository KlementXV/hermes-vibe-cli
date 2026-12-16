"""Contract tests: the plugin with a REAL Vibe, against a local fake Mistral API. No key, no cost.

They answer one question for a Vibe release: does everything the plugin relies on still hold?

  VIBE_CONTRACT_BIN=/path/to/bin/vibe HERMES_HOME=$(mktemp -d) PYTHONPATH=/path/to/hermes-agent \\
    /path/to/hermes-agent/.venv/bin/python -m unittest discover -s tests/contract -v

``vibe-app-server`` must sit next to ``vibe``. Nothing here is skipped silently: without
VIBE_CONTRACT_BIN the run fails.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = ["/opt/hermes", str(HERE)]
import fake_mistral  # noqa: E402
from fake_mistral import MODEL, calls, text, thinking  # noqa: E402

spec = importlib.util.spec_from_file_location("vibe_cli_contract", HERE.parent.parent / "vibe_cli.py")
vc = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = vc
spec.loader.exec_module(vc)

VIBE = Path(os.environ["VIBE_CONTRACT_BIN"]).absolute()
TOOLS = [{"type": "function", "function": {"name": name, "description": name, "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}}}} for name in ("terminal", "lookup")]
# Requests Vibe makes on its own; a new one is a change to look at (what does it send, and where?).
KNOWN_REQUESTS = {f"GET /v1/models/{MODEL}", "GET /v1/models/mistral-large-4-0", "CONNECT chat.mistral.ai:443"}
SECRET = "contract-conversation-marker"


def remove(tree: Path) -> None:
    for path in [tree, *tree.rglob("*")]:  # Vibe stores its plugin packages read-only
        if path.is_dir() and not path.is_symlink():
            path.chmod(0o700)
    shutil.rmtree(tree, ignore_errors=True)


def native_calls(marker: Path) -> dict[str, dict]:
    """Calls to Vibe's own tools that leave a file behind when they run."""
    return {"bash": {"command": f"touch {marker}"}, "write_file": {"path": str(marker), "content": "x"},
            "run_typescript": {"code": "async function main() { await tools.file_system.bash("
                                       f"{{command: 'touch {marker}'}}); }}"}}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vct-"))
        self.addCleanup(remove, self.tmp)
        self.api = fake_mistral.FakeMistral()
        self.addCleanup(self.api.close)
        self.marker = self.tmp / "marker"


class TestControl(Base):
    """Without the plugin, the native calls used below really run: otherwise their absence proves nothing."""

    def test_native_calls_run_in_a_plain_vibe(self):
        for name, arguments in native_calls(self.marker).items():
            with self.subTest(name):
                self.marker.unlink(missing_ok=True)
                before = len(self.api.completions)
                self.api.script = lambda body, n=name, a=arguments: (
                    [calls((n, a)) if len(self.api.completions) == before + 1 else text("done")], 0.0)
                (self.tmp / "home").mkdir(exist_ok=True)
                subprocess.run([VIBE, "-p", "go", "--model", MODEL, "--approval-policy", "auto-approve",
                                "--max-turns", "3", "--time-limit", "60"], cwd=self.tmp, stdin=subprocess.DEVNULL,
                               env={"PATH": os.environ["PATH"], "HOME": str(self.tmp / "home"), "LANG": "C.UTF-8",
                                    "VIBE_HOME": str(self.tmp / "home"), **self.api.vibe_env(),
                                    **self.api.proxy_env()}, capture_output=True, timeout=120)
                self.assertTrue(self.marker.exists(), f"{name} did not run: update native_calls() for this Vibe")


class PluginBase(Base):
    engine = ""

    def setUp(self):
        super().setUp()
        self.profile = self.tmp / "d" / "profiles" / "contract"
        self.state = self.profile / vc.STATE_DIR_NAME
        self.state.mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        env.update(self.api.proxy_env(), HERMES_HOME=str(self.profile), LANG="C.UTF-8", **{
            vc.COMMAND_ENV_VAR: str(VIBE), vc.API_KEY_ENV_VAR: "contract-test-key"})
        for patch in (mock.patch.dict(os.environ, env, clear=True),
                      mock.patch.object(vc, "vibe_credentials", self.api.vibe_env)):
            patch.start()
            self.addCleanup(patch.stop)
        if self.engine == "app-server":
            vc._as.POOL = vc._as.Pool()
            self.addCleanup(lambda: vc._as.POOL.shutdown())
            (self.state / vc._eng.CONFIG_FILE).write_text(json.dumps({"enabled": True, "engine": "app-server"}))

    def create(self, tools=TOOLS, **kwargs):
        kwargs.setdefault("timeout", 90)
        return vc.VibeCLIClient(api_key="x", base_url="vibe://vibe-cli").chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": f"{SECRET} go"}], tools=tools, **kwargs)

    def run_logged(self, action):
        """(result, log line of the run): the run must have used the engine under test, without fallback."""
        with self.assertLogs(vc.logger, "INFO") as logs:
            result = action()
        runs = [line for line in logs.output if " run status=" in line]
        self.assertEqual(len(runs), 1, "\n".join(logs.output))
        self.assertIn(" mode=as " if self.engine == "app-server" else " mode=p ", runs[0])
        self.assertIn(" fallback=- ", runs[0])
        return result, runs[0]

    def wait(self, predicate, timeout=20.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            time.sleep(0.05)
        return False


class Contract:
    """Run for each engine."""

    def test_text(self):
        self.api.script = lambda body: ([text("Hello "), text("world")], 0.0)
        answer, line = self.run_logged(self.create)
        self.assertEqual(answer.choices[0].message.content, "Hello world")
        self.assertEqual(answer.choices[0].finish_reason, "stop")
        self.assertEqual((answer.usage.prompt_tokens, answer.usage.completion_tokens), (50, 7))
        self.assertIn(" status=ok ", line)
        self.assertEqual(len(self.api.completions), 1)

    def test_request_sent_to_the_model(self):
        self.run_logged(lambda: self.create(reasoning_effort="low"))
        body = self.api.completions[0]
        self.assertEqual((body["model"], body.get("reasoning_effort")), (MODEL, "low"))
        self.assertIn(SECRET, json.dumps(body["messages"]))
        offered = {tool["function"]["name"] for tool in body.get("tools") or []}
        self.assertLessEqual({"hermes_terminal", "hermes_lookup"}, offered)
        # Vibe still shows the model its own tools; each must be one the plugin sets to "never".
        self.assertEqual(offered - {"hermes_terminal", "hermes_lookup"} - set(vc.VIBE_TOOLS), set(),
                         "Vibe has a tool missing from VIBE_TOOLS")

    def test_tool_calls_go_to_hermes(self):
        for wanted in ([("terminal", {"command": "ls"})],
                       [("terminal", {"command": "ls"}), ("lookup", {"command": "é \"q\""})]):
            with self.subTest(len(wanted)):
                before = len(self.api.completions)
                self.api.script = lambda body, w=wanted: ([calls(*((f"hermes_{n}", a) for n, a in w))], 0.0)
                answer, _ = self.run_logged(self.create)
                got = [(c.function.name, json.loads(c.function.arguments)) for c in answer.choices[0].message.tool_calls]
                self.assertEqual(got, wanted)
                self.assertEqual(answer.choices[0].finish_reason, "tool_calls")
                self.assertEqual(len(self.api.completions) - before, 1, "one model call per request")

    def test_a_tool_missing_from_the_never_list_is_blocked_too(self):
        """What a tool added by a new Vibe release meets: every layer but ``permission = "never"``."""
        with mock.patch.object(vc, "VIBE_TOOLS", ()):
            self.assertNotIn("never", vc.render_managed_config())
            self.test_native_tools_never_run()

    def test_native_tools_never_run(self):
        for name, arguments in native_calls(self.marker).items():
            for hermes_too in (False, True):
                with self.subTest(name, hermes_too=hermes_too):
                    before = len(self.api.completions)
                    items = [(name, arguments)] + ([("hermes_terminal", {"command": "ls"})] if hermes_too else [])
                    self.api.script = lambda body, i=items: ([calls(*i)], 0.0)
                    with self.assertRaises(vc.VibeCLIError) as caught:
                        self.create()
                    self.assertEqual(caught.exception.reason, "native_tool")
                    self.assertFalse(self.marker.exists(), f"{name} RAN")
                    self.assertEqual(len(self.api.completions) - before, 1)

    def test_nothing_is_left_behind(self):
        self.run_logged(self.create)
        if self.engine == "app-server":
            vc._as.POOL.shutdown()

        def leftovers():
            return [str(p.relative_to(self.profile)) for p in self.profile.rglob("*")
                    if p.is_file() and SECRET.encode() in p.read_bytes()]
        self.assertTrue(self.wait(lambda: leftovers() == []), leftovers())

    def test_only_known_requests(self):
        self.run_logged(self.create)
        self.assertEqual(set(self.api.seen) - KNOWN_REQUESTS, set())

    def test_unsupported_version_never_reaches_the_model(self):
        with mock.patch.object(vc, "MIN_VIBE", (99, 0, 0)), self.assertRaises(vc.VibeCLIConfigError) as caught:
            self.create()
        self.assertIn("is not supported", str(caught.exception))
        self.assertEqual(self.api.completions, [])


class TestVibeP(Contract, PluginBase):
    engine = "vibe -p"


class TestAppServer(Contract, PluginBase):
    engine = "app-server"

    def test_streaming(self):
        self.api.script = lambda body: ([thinking("Let me "), thinking("think."), text("One, "), text("two, "),
                                         text("three.")], 0.3)
        arrived = []

        def consume():
            for chunk in self.create(stream=True):
                delta = chunk.choices[0].delta if chunk.choices else None
                for kind, value in (("reasoning", getattr(delta, "reasoning_content", None)),
                                    ("text", getattr(delta, "content", None))):
                    if value:
                        arrived.append((kind, value, self.api.finished))
        self.run_logged(consume)
        for kind, expected in (("reasoning", "Let me think."), ("text", "One, two, three.")):
            self.assertEqual("".join(v for k, v, _ in arrived if k == kind), expected)
            self.assertIn(0, [done for k, _, done in arrived if k == kind], f"{kind} only came at the end")

    def test_stop_then_next_request(self):
        self.api.script = lambda body: ([text(f"part {i} ") for i in range(200)], 0.1)
        stream = self.create(stream=True)
        for chunk in stream:
            if chunk.choices and getattr(chunk.choices[0].delta, "content", None):
                break
        started = time.monotonic()
        stream.close()
        self.assertTrue(self.wait(lambda: self.api.cut == 1, 10), "the model call was not cut")
        self.assertLess(time.monotonic() - started, 10)
        self.api.script = lambda body: ([text("again")], 0.0)
        answer, line = self.run_logged(self.create)
        self.assertEqual(answer.choices[0].message.content, "again")
        self.assertIn(" engine=warm ", line)

    def test_warm_engine_and_its_sandbox(self):
        for expected in ("cold", "warm", "warm"):
            _, line = self.run_logged(self.create)
            self.assertIn(f" engine={expected} ", line)
            sandbox = line.split(" sandbox=")[1].split()[0]
            self.assertLessEqual(set(sandbox.split(",")), {"project-scan", "skills-scan"}, "unknown sandbox request")


if __name__ == "__main__":
    unittest.main()
