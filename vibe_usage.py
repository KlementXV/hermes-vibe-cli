"""Plan usage for Hermes' ``/usage``: the monthly Vibe Code allowance, read from Mistral's billing API.

The same two reads as Vibe's own usage gauge (Vibe 3.2.1, ``vibe/app_server/_billing.py``):
``GET <api base>/billing/budget`` and ``GET <api base>/billing/subscription``, with the Vibe key. No model
call, no Vibe process. The allowance belongs to the Mistral organization, not to one Hermes profile.
Nothing here raises for a failed read: ``/usage`` shows why the numbers are missing.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any

DEFAULT_API_BASE = "https://api.mistral.ai/v1"
# Hermes gives the whole hook 10 s. httpx applies a timeout to each phase (connect, read), hence the margin.
BUDGET_TIMEOUT_S = 3.0
SUBSCRIPTION_TIMEOUT_S = 1.5  # only names the plan
PLAN_TITLES = {"FREE": "Free", "INDIVIDUAL": "Pro", "EDU": "Student", "TEAM": "Team"}  # as Vibe shows them
REASONS = {
    401: "Mistral refused the key (HTTP 401)",
    403: "this key may not read the organization's usage (HTTP 403)",
    404: "this Mistral endpoint does not serve plan usage (HTTP 404)",
}

vc: Any = None  # the vibe_cli module, set by setup()


def setup(module: Any) -> None:
    global vc
    vc = module


class Unavailable(Exception):
    """Why the usage cannot be shown: fixed text, safe to display."""


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _date(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        date = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return date if date.tzinfo else date.replace(tzinfo=timezone.utc)


def _get(url: str, key: str, timeout: float) -> dict[str, Any]:
    import httpx

    try:
        # Redirects are not followed (httpx's default): the key only goes to the configured endpoint.
        response = httpx.get(url, headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
                             timeout=timeout, follow_redirects=False)
    except httpx.HTTPError as exc:
        raise Unavailable(f"cannot reach the Mistral API ({type(exc).__name__})") from None
    if response.status_code != 200:
        raise Unavailable(REASONS.get(response.status_code)
                          or f"the Mistral API answered HTTP {response.status_code}")
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise Unavailable("unexpected answer from the Mistral API")
    return body


def _read() -> tuple[dict[str, Any], dict[str, Any]]:
    """(Vibe budget, subscription); the subscription is optional and reads as ``{}`` when it fails."""
    try:
        credentials = vc.vibe_credentials()
    except vc.VibeCLIConfigError as exc:
        raise Unavailable(str(exc)) from None
    key, base = credentials["MISTRAL_API_KEY"], DEFAULT_API_BASE
    if "VIBE_PROVIDERS" in credentials:
        base = json.loads(credentials["VIBE_PROVIDERS"])[0]["api_base"]
    try:
        key.encode("ascii")
    except UnicodeEncodeError:
        raise Unavailable(f"{vc.API_KEY_ENV_VAR} holds a character that is not ASCII") from None
    budget = _get(f"{base}/billing/budget", key, BUDGET_TIMEOUT_S).get("vibe_budget")
    if not isinstance(budget, dict) or not (_number(budget.get("initial_budget")) or 0) > 0:
        raise Unavailable("this key has no Vibe Code allowance (not a Vibe plan key?)")
    if _number(budget.get("usage_percentage")) is None:
        raise Unavailable("unexpected answer from the Mistral API")
    try:
        subscription = _get(f"{base}/billing/subscription", key, SUBSCRIPTION_TIMEOUT_S)
    except Unavailable:
        subscription = {}
    return budget, subscription


def fetch(provider: str) -> Any:
    """The ``AccountUsageSnapshot`` of the active profile's Vibe key."""
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

    common = {"provider": provider, "source": "mistral_billing_api", "fetched_at": datetime.now(timezone.utc),
              "title": "Mistral Vibe plan"}
    try:
        budget, subscription = _read()
    except Unavailable as exc:
        return AccountUsageSnapshot(**common, unavailable_reason=str(exc))
    used, total = max(0.0, _number(budget["usage_percentage"])), _number(budget["initial_budget"])
    payg = budget.get("payg_enabled")
    if payg is None:
        payg = subscription.get("vibe_payg_enabled")
    details = []
    currency = budget.get("currency")
    if isinstance(currency, str) and currency.isalpha():
        details.append(f"Spent: {used * total / 100:.2f} of {total:.2f} {currency}")
    if payg is True:
        details.append("Pay-as-you-go: on (usage past 100% is billed)")
    elif payg is False:
        details.append("Pay-as-you-go: off (Vibe Code pauses at 100%)")
    plan = subscription.get("plan_name")
    return AccountUsageSnapshot(
        **common, plan=PLAN_TITLES.get(plan.strip().upper()) if isinstance(plan, str) else None,
        windows=(AccountUsageWindow(label="Vibe Code (monthly)", used_percent=used,
                                    reset_at=_date(budget.get("reset_at"))),),
        details=tuple(details))
