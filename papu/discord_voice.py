"""Papu's concise Discord briefing and persistent one-time introduction."""
from __future__ import annotations

import logging
import os
from collections.abc import Mapping

import httpx

LOGGER = logging.getLogger(__name__)
INTRO_LINE = "Hello, this is Papu and your trading partner from now onward."
MAX_DISCORD_CHARS = 1900
ALLOWED_TRIGGERS = {
    "new weekly/1–2 day script opened",
    "active script invalidated",
    "closed window finished grading",
    "first introduction",
}


def _secret_value(secrets: Mapping | None, key: str) -> str:
    if not secrets:
        return ""
    value = str(secrets.get(key) or "").strip()
    if value:
        return value
    for section in secrets.values():
        if hasattr(section, "get"):
            value = str(section.get(key) or "").strip()
            if value:
                return value
    return ""


def resolve_discord_webhook(secrets: Mapping | None = None) -> str | None:
    """Prefer Papu's dedicated webhook, falling back to the existing shared webhook."""
    for name in ("PAPU_DISCORD_WEBHOOK_URL", "DISCORD_WEBHOOK_URL"):
        configured = os.environ.get(name, "").strip()
        if configured:
            return configured
        if secrets is not None:
            configured = _secret_value(secrets, name)
            if configured:
                return configured
    if secrets is None:
        try:
            import streamlit as st
            return resolve_discord_webhook(st.secrets)
        except Exception:
            return None
    return None


def _price(value) -> str:
    return "unavailable" if value is None else f"${float(value):,.2f}"


def format_papu_brief(scripts: list[dict], trigger: str) -> str:
    lines = ["Papu market brief", f"Trigger: {trigger}"]
    by_mode = {script.get("horizon_mode"): script for script in scripts}
    for mode, title in (("WEEKLY_1W", "Weekly 1W"),
                        ("SWING_1_2D", "Swing 1–2D"),
                        ("INTRADAY", "Intraday")):
        script = by_mode.get(mode)
        if script is None:
            lines.extend((
                "",
                title,
                "Bias: UNAVAILABLE",
                "Phase 1 Trap: No directional script is available.",
                "Phase 2 Trigger: Not applicable.",
                "Phase 3 Landing: Not applicable.",
                "Upper/Lower Bounds: unavailable / unavailable",
                "Hard Invalidation: unavailable",
            ))
            continue
        lines.extend((
            "",
            title,
            f"Bias: {script.get('primary_bias', 'UNAVAILABLE')} · {script.get('archetype', 'N/A')}",
            f"Path: {script.get('script_summary', 'N/A')}",
            f"Phase 1 Trap: {script.get('phase_1_trap', 'N/A')}",
            f"Phase 2 Trigger: {script.get('phase_2_trigger', 'N/A')}",
            f"Phase 3 Landing: {script.get('phase_3_landing', 'N/A')}",
            (f"Upper/Lower Bounds: {_price(script.get('upper_bound'))} / "
             f"{_price(script.get('lower_bound'))}"),
            f"Hard Invalidation: {_price(script.get('invalidation_level'))}",
        ))
        conflict = script.get("conflict_note")
        if conflict:
            lines.append(f"Two-Message Conflict: {conflict}")
        structure = (script.get("confluence") or {}).get("structure_summary")
        if structure:
            lines.append(str(structure))
        outcome = script.get("outcome") or {}
        if outcome:
            verdict = str(outcome.get("verdict") or "GRADED")
            lines.append(f"Closed-window grade: {verdict}")
            if verdict == "MISSED":
                lines.append(f"Went wrong: {outcome.get('mistake') or 'the prior path did not hold.'}")
            lesson = outcome.get("lesson")
            if lesson:
                lines.append(f"Lesson: {lesson}")
    return "\n".join(lines)


def dispatch_papu_brief(memory, scripts: list[dict], trigger: str,
                        webhook_url: str | None = None,
                        secrets: Mapping | None = None,
                        client: httpx.Client | None = None) -> dict:
    """Send a brief, including Papu's intro exactly once after Discord accepts it."""
    webhook = webhook_url or resolve_discord_webhook(secrets)
    if not webhook:
        return {"sent": False, "reason": "Discord webhook is not configured"}
    trigger_events = {part.strip() for part in str(trigger).split(";") if part.strip()}
    if not trigger_events or not trigger_events.issubset(ALLOWED_TRIGGERS):
        return {"sent": False, "reason": "Discord trigger is not an allowed Papu event"}
    if memory.get_state("intro_sent") == "1" and "first introduction" in trigger_events:
        return {"sent": False, "reason": "Papu's introduction has already been sent"}

    intro_claimed = memory.claim_intro()
    if not intro_claimed and memory.get_state("intro_sent") != "1":
        return {"sent": False, "reason": "Papu's first Discord message is already in progress"}

    content = format_papu_brief(scripts, trigger)
    if intro_claimed:
        content = INTRO_LINE + "\n\n" + content
    if len(content) > MAX_DISCORD_CHARS:
        content = content[:MAX_DISCORD_CHARS - 1].rstrip() + "…"

    owned_client = client is None
    http = client or httpx.Client(timeout=10.0)
    try:
        response = http.post(webhook, json={"content": content})
        if response.status_code >= 400:
            if intro_claimed:
                memory.set_state("intro_sent", "0")
            LOGGER.warning("Papu Discord webhook returned HTTP %s", response.status_code)
            return {"sent": False, "reason": f"Discord returned HTTP {response.status_code}"}
        if intro_claimed:
            memory.set_state("intro_sent", "1")
        return {"sent": True, "intro_included": intro_claimed}
    except httpx.RequestError as exc:
        if intro_claimed:
            memory.set_state("intro_sent", "0")
        LOGGER.warning("Papu Discord webhook request failed: %s", type(exc).__name__)
        return {"sent": False, "reason": f"Discord request failed: {type(exc).__name__}"}
    finally:
        if owned_client:
            http.close()
