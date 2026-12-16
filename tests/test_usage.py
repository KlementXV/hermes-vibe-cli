"""Tests for ``/usage`` (vibe_usage.py), through Hermes' own dispatch, against a fake billing API."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/opt/hermes")

from agent import account_usage  # noqa: E402
from providers import get_provider_profile  # noqa: E402

spec = importlib.util.spec_from_file_location("vibe_cli_plugin_under_test", PLUGIN_DIR / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
vc = plugin._impl

KEY = "vibe-key-FAKE"
BUDGET = {"vibe_budget": {"usage_percentage": 24.245, "initial_budget": 255.0, "currency": "EUR",
                          "reset_at": "2099-01-01T00:00:00Z", "payg_enabled": False, "windows": []},
          "api_budget": {"usage_percentage": 90.0, "initial_budget": 25.5}}
SUBSCRIPTION = {"plan_name": "INDIVIDUAL", "vibe_payg_enabled": False}


class TestUsage(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.answers = {"budget": (200, BUDGET), "subscription": (200, SUBSCRIPTION)}
        for patch in (mock.patch.dict(os.environ, {vc.API_KEY_ENV_VAR: KEY, vc.API_BASE_ENV_VAR: ""}),
                      mock.patch.object(httpx, "get", self.get)):
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, url, *, headers, timeout, follow_redirects):
        self.assertFalse(follow_redirects)
        self.calls.append((url, headers["Authorization"]))
        answer = self.answers[url.rsplit("/", 1)[1]]
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        request = httpx.Request("GET", url)
        if isinstance(body, str):
            return httpx.Response(status, text=body, request=request)
        return httpx.Response(status, json=body, request=request)

    def usage(self):
        return account_usage.fetch_account_usage(vc.PROVIDER_NAME, base_url="vibe://vibe-cli", api_key="vibe-cli")

    def assert_unavailable(self, text):
        snapshot = self.usage()
        self.assertFalse(snapshot.available)
        self.assertEqual(snapshot.windows, ())
        self.assertIn(text, snapshot.unavailable_reason)
        self.assertNotIn(KEY, "\n".join(account_usage.render_account_usage_lines(snapshot)))

    def test_shown_by_hermes(self):
        self.assertIs(get_provider_profile(vc.PROVIDER_NAME), plugin.profile)
        lines = account_usage.render_account_usage_lines(self.usage())
        self.assertIn("Mistral Vibe plan", lines[0])
        self.assertEqual(lines[1], "Provider: vibe-cli (Pro)")
        self.assertTrue(lines[2].startswith("Vibe Code (monthly): 76% remaining (24% used)"), lines[2])
        self.assertIn("resets in", lines[2])
        self.assertEqual(lines[3:], ["Spent: 61.82 of 255.00 EUR", "Pay-as-you-go: off (Vibe Code pauses at 100%)"])
        self.assertEqual(self.calls, [(f"https://api.mistral.ai/v1/billing/{p}", f"Bearer {KEY}")
                                      for p in ("budget", "subscription")])

    def test_configured_endpoint_only(self):
        self.answers["budget"] = (404, {})
        with mock.patch.dict(os.environ, {vc.API_BASE_ENV_VAR: "https://api.eu.mistral.ai/v1"}):
            self.assert_unavailable("does not serve plan usage")
        self.assertEqual([url for url, _ in self.calls], ["https://api.eu.mistral.ai/v1/billing/budget"])

    def test_http_errors(self):
        for status, text in ((401, "refused the key"), (403, "may not read"), (302, "HTTP 302"), (500, "HTTP 500")):
            with self.subTest(status):
                self.answers["budget"] = (status, f"echo {KEY}")
                self.assert_unavailable(text)

    def test_unreachable(self):
        self.answers["budget"] = httpx.ConnectError(f"boom {KEY}")
        self.assert_unavailable("cannot reach the Mistral API (ConnectError)")

    def test_unexpected_bodies(self):
        for body in ("not json", [], {}, {"vibe_budget": None}, {"vibe_budget": []},
                     {"vibe_budget": {"initial_budget": 0, "usage_percentage": 0}},
                     {"vibe_budget": {"initial_budget": 10}},
                     {"vibe_budget": {"initial_budget": 10, "usage_percentage": "5"}},
                     {"vibe_budget": {"initial_budget": 10, "usage_percentage": True}}):
            with self.subTest(body):
                self.answers["budget"] = (200, body)
                self.assert_unavailable("")

    def test_subscription_is_optional(self):
        self.answers["subscription"] = httpx.ReadTimeout("slow")
        snapshot = self.usage()
        self.assertTrue(snapshot.available)
        self.assertIsNone(snapshot.plan)

    def test_over_the_allowance_with_payg(self):
        self.answers["budget"] = (200, {"vibe_budget": {"usage_percentage": 130, "initial_budget": 100,
                                                        "reset_at": "soon"}})
        self.answers["subscription"] = (200, {"plan_name": "NEW", "vibe_payg_enabled": True})
        snapshot = self.usage()
        self.assertEqual(snapshot.windows[0].used_percent, 130)
        self.assertIsNone(snapshot.windows[0].reset_at)
        self.assertIsNone(snapshot.plan)
        self.assertEqual(snapshot.details, ("Pay-as-you-go: on (usage past 100% is billed)",))

    def test_no_request_without_a_valid_key_and_endpoint(self):
        for env, text in (({vc.API_KEY_ENV_VAR: ""}, "is not set"), ({vc.API_KEY_ENV_VAR: "clé"}, "not ASCII"),
                          ({vc.API_BASE_ENV_VAR: "https://evil.example/v1"}, "must look like")):
            with self.subTest(env), mock.patch.dict(os.environ, env):
                self.assert_unavailable(text)
        self.assertEqual(self.calls, [])

    def test_profile_secret_scope(self):
        from agent import secret_scope

        token = secret_scope.set_secret_scope({vc.API_KEY_ENV_VAR: "other-profile-key"})
        try:
            self.assertTrue(self.usage().available)
        finally:
            secret_scope.reset_secret_scope(token)
        self.assertEqual({auth for _, auth in self.calls}, {"Bearer other-profile-key"})


if __name__ == "__main__":
    unittest.main()
