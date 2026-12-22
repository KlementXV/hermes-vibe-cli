"""Live model discovery: the Mistral model catalog the Vibe CLI itself reads.

``GET <api base>/model-catalog?surface=vibe-code`` with the Vibe key lists the account's models with their
context windows and reasoning levels. No model call, no Vibe process. The last good answer is kept in the
profile's state folder, for calls that must not touch the network and for when the endpoint is unreachable.
"""

from __future__ import annotations

import contextlib
import json
from typing import Any

CATALOG_PATH = "/model-catalog?surface=vibe-code"  # as Vibe 3.2.1, vibe/core/model_catalog/_constants.py
CATALOG_FILE = "model-catalog.json"
TIMEOUT_S = 5.0

vc: Any = None  # the vibe_cli module, set by setup()
usage: Any = None  # vibe_usage, for the authenticated GET


def setup(module: Any, usage_module: Any) -> None:
    global vc, usage
    vc, usage = module, usage_module


def _parse(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{model id: {context, levels}}`` of the entries Vibe can run, in catalog order."""
    models: dict[str, dict[str, Any]] = {}
    entries = body.get("models")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
            continue
        # Same filters as Vibe: tool calling, served by Mistral. Models locked behind a plan are left out.
        if not (entry.get("capabilities") or {}).get("function_calling") or entry.get("requires") is not None \
                or entry.get("provider") not in (None, "mistral"):
            continue
        context, levels = entry.get("max_context_length"), (entry.get("parameters") or {}).get("reasoning")
        models[entry["id"]] = {
            "context": context if isinstance(context, int) and context > 0 else None,
            "levels": ["off" if x == "none" else x for x in levels if isinstance(x, str) and x]
            if isinstance(levels, list) else [],
        }
    return models


def cached(ctx: Any = None) -> dict[str, dict[str, Any]]:
    """The last catalog fetched for this profile, without any network call; ``{}`` when there is none."""
    try:
        ctx = ctx or vc.resolve_profile_context()
        stored = json.loads((ctx.state_dir / CATALOG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, vc.VibeCLIConfigError):
        return {}
    return stored if isinstance(stored, dict) else {}


def fetch() -> dict[str, dict[str, Any]]:
    """The live catalog of the active profile's key, else the cached one."""
    try:
        ctx = vc.resolve_profile_context()
        credentials = vc.vibe_credentials()
        base = usage.DEFAULT_API_BASE
        if "VIBE_PROVIDERS" in credentials:
            base = json.loads(credentials["VIBE_PROVIDERS"])[0]["api_base"]
        key = credentials["MISTRAL_API_KEY"]
        key.encode("ascii")
        models = _parse(usage._get(base + CATALOG_PATH, key, TIMEOUT_S))
    except (vc.VibeCLIConfigError, usage.Unavailable, UnicodeEncodeError) as exc:
        vc.logger.debug("%s: model catalog not read: %s", vc.LABEL, exc)
        return cached()
    if not models:
        return cached(ctx)
    with contextlib.suppress(OSError):
        ctx.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        vc._write_atomic(ctx.state_dir / CATALOG_FILE, json.dumps(models))
    return models
