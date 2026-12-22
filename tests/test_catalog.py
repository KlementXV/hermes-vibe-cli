"""Tests for live model discovery (vibe_catalog.py), through Hermes' own dispatch, against a fake catalog."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

PLUGIN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/opt/hermes")

from hermes_cli.models import provider_model_ids  # noqa: E402

spec = importlib.util.spec_from_file_location("vibe_cli_plugin_catalog_test", PLUGIN_DIR / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
vc, profile = plugin._impl, plugin.profile


def entry(model, **extra):
    return {"id": model, "max_context_length": 1000, "capabilities": {"function_calling": True},
            "parameters": {"reasoning": ["none", "max"]}, "requires": None, "provider": None, **extra}


class TestCatalog(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.answer = (200, {"models": [
            entry("brand-new"), entry("no-tools", capabilities={}), entry("locked", requires={"plan": "x"}),
            entry("elsewhere", provider="other")]})
        for patch in (mock.patch.dict(os.environ, {"HERMES_HOME": home.name, vc.API_KEY_ENV_VAR: "vibe-key-FAKE",
                                                   vc.API_BASE_ENV_VAR: ""}),
                      mock.patch.object(httpx, "get", self.get)):
            patch.start()
            self.addCleanup(patch.stop)

    def get(self, url, **kwargs):
        self.assertEqual(url, "https://api.mistral.ai/v1/model-catalog?surface=vibe-code")
        status, body = self.answer
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    def test_static_list_until_first_discovery(self):
        self.assertEqual(profile.fallback_models, plugin.FALLBACK_MODELS)
        self.assertIsNone(profile.get_model_context_length("brand-new"))

    def test_discovered_models_context_and_levels(self):
        with mock.patch("providers.get_provider_profile", return_value=profile):
            self.assertEqual(provider_model_ids(vc.PROVIDER_NAME), ["brand-new"])
        self.assertEqual(profile.fallback_models, ("brand-new",))
        self.assertEqual(profile.get_model_context_length("brand-new"), 1000)
        self.assertEqual(vc.load_levels(vc.resolve_profile_context())["brand-new"], ["off", "max"])

    def test_catalog_levels_beat_exported_ones(self):
        profile.fetch_models()
        ctx = vc.resolve_profile_context()
        vc.save_levels(ctx, {"config": {"models": {"brand-new": {"thinking_levels": ["low", "medium"]}}}})
        self.assertEqual(vc.load_levels(ctx)["brand-new"], ["off", "max"])

    def test_unreachable_keeps_last_catalog(self):
        profile.fetch_models()
        self.answer = (500, {})
        self.assertEqual(profile.fetch_models(), ["brand-new"])


if __name__ == "__main__":
    unittest.main()
