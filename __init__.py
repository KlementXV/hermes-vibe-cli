"""Hermes model provider ``vibe-cli``: Mistral Vibe in programmatic mode (see vibe_cli.py)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from providers import register_provider
from providers.base import ProviderProfile


def _load_impl():
    # Loaded by path: Hermes imports each profile's copy of the plugin under its own module name.
    name = f"{__name__}._vibe_cli_impl"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("vibe_cli.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_impl = _load_impl()

# Only until the live catalog was read once (vibe_catalog.py): models Vibe 3.2.1 offered on 2026-12-04.
FALLBACK_MODELS = (
    "zai-glm-5-3", "zai-glm-5-3-flash", "mistral-large-4-0", "mistral-medium-latest", "deepseek-v4-1-flash-1017",
)


class VibeCLIProfile(ProviderProfile):
    # Hermes reads ``fallback_models`` directly (typed model names, validation): serve the last
    # discovered catalog there too, and the static list only before the first discovery.
    @property
    def fallback_models(self):
        return tuple(_impl._catalog.cached()) or self._seed_models

    @fallback_models.setter
    def fallback_models(self, value):
        self._seed_models = tuple(value)

    def create_client(self, **client_kwargs):
        return _impl.VibeCLIClient(**client_kwargs)

    def build_api_kwargs_extras(self, *, reasoning_config=None, **context):
        # The client turns this into ``vibe -p --thinking <level>``.
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        return {}, ({"reasoning_effort": effort} if effort else {})

    def fetch_models(self, **kwargs):
        return list(_impl._catalog.fetch()) or None

    def get_model_context_length(self, model):
        return (_impl._catalog.cached().get(model) or {}).get("context")

    def live_context_length(self, model, **kwargs):
        return (_impl._catalog.fetch().get(model) or {}).get("context")

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        # Both arguments are this provider's placeholders: the key and endpoint come from the profile's secrets.
        return _impl._usage.fetch(self.name)


profile = VibeCLIProfile(
    name=_impl.PROVIDER_NAME,
    display_name="Mistral Vibe (CLI)",
    description="Mistral Vibe in programmatic mode (Vibe plan); Hermes owns tools and the agent loop",
    api_mode="chat_completions",
    auth_type="external_process",
    supports_health_check=False,
    env_vars=(),
    # Not acp://: Hermes never streams an acp:// route (agent/turn_api_call.py _should_stream).
    base_url="vibe://vibe-cli",
    process_command=_impl.DEFAULT_COMMAND,
    process_args=(),
    process_command_env_vars=(_impl.COMMAND_ENV_VAR,),
    fallback_models=FALLBACK_MODELS,
    classify_api_error=_impl.classify_api_error,
)
# Real streaming in app-server mode; vibe -p and run-server answer streamed calls with one final block.
profile.supports_streaming = True
register_provider(profile)
