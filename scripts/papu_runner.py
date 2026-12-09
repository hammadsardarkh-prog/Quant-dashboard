"""Headless one-cycle Papu desk runner."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data.market import load_market
from core.store import Store
from papu.analyst_brain import build_scripts, polish_summary
from papu.audit_bridge import (
    compare_observations,
    compact_market_fingerprint,
    grade_due_calls,
    qf_audit_advisory,
)
from papu.confluence_puzzle import synthesize
from papu.discord_voice import dispatch_papu_brief, resolve_discord_webhook
from papu.memory import PapuMemory, resolve_turso_settings
from papu.quant_reader import read_quant_context
from papu.self_trainer import run_if_due

LOGGER = logging.getLogger("papu.runner")
MARK_TIMES_UTC = ((0, 0), (2, 0), (4, 0), (6, 0), (8, 0), (10, 0),
                  (12, 0), (13, 30), (14, 0), (16, 0), (18, 0), (20, 0), (22, 0))
MARK_LABELS_UTC = {
    (0, 0): "05:00 PKT daily and 4H close",
    (4, 0): "09:00 PKT Asia/Europe handoff",
    (8, 0): "13:00 PKT London session",
    (13, 30): "18:30 PKT New York open",
    (16, 0): "21:00 PKT US momentum",
    (20, 0): "01:00 PKT late US close",
}


def mark_timing_checkpoint(now_ms: int, tolerance_minutes: int = 30) -> tuple[str, str] | None:
    """Return the expected UTC checkpoint key and its human label, allowing scheduler delay."""
    now = datetime.fromtimestamp(int(now_ms) / 1000, timezone.utc)
    candidates = []
    for day_offset in (0, -1):
        day = (now + timedelta(days=day_offset)).date()
        for hour, minute in MARK_TIMES_UTC:
            target = datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc)
            delay = (now - target).total_seconds()
            if 0 <= delay <= tolerance_minutes * 60:
                candidates.append(target)
    if not candidates:
        return None
    target = max(candidates)
    stamp = target.strftime("%Y-%m-%dT%H:%MZ")
    label = MARK_LABELS_UTC.get((target.hour, target.minute), "two-hour market checkpoint")
    pkt = target + timedelta(hours=5)
    return stamp, f"mark timing checkpoint: {label} ({target:%H:%M} UTC / {pkt:%H:%M} PKT)"


def watchdog_snapshot(quant: dict, puzzles: dict) -> dict:
    forecasts = quant.get("forecasts") or {}
    daily = forecasts.get("1d") or forecasts.get("4h") or {}
    puzzle = puzzles.get("SWING_1_2D") or puzzles.get("INTRADAY") or {}
    return {
        "spot": (quant.get("live_market") or {}).get("spot_price"),
        "bias": puzzle.get("bias"),
        "velocity_side": (daily.get("raw") or {}).get("velocity_side"),
        "matched_playbook": puzzle.get("matched_playbook"),
        "sigma_tests": {
            horizon: (forecast.get("quantitative_shape") or {}).get("current_sigma_test")
            for horizon, forecast in forecasts.items()
        },
    }


def watchdog_triggers(previous: dict | None, current: dict,
                      active_calls: list[dict] | None = None) -> list[str]:
    """Detect only newly crossed sigma, trap, momentum, and active-call invalidation states."""
    if not previous:
        return []
    triggers = []
    old_sigma = previous.get("sigma_tests") or {}
    for horizon, test in (current.get("sigma_tests") or {}).items():
        old = old_sigma.get(horizon) or {}
        level = str((test or {}).get("level") or "")
        old_level = str(old.get("level") or "")
        if level != old_level and level not in ("", "unavailable", "inside ±1σ"):
            triggers.append("sigma band hit")
            break

    playbook = str(current.get("matched_playbook") or "")
    if (playbook and playbook != str(previous.get("matched_playbook") or "")
            and any(token in playbook.upper() for token in ("TRAP", "SWEEP", "FLUSH"))):
        triggers.append("trap sweep")

    if ((current.get("bias") and current.get("bias") != previous.get("bias"))
            or (current.get("velocity_side")
                and current.get("velocity_side") != previous.get("velocity_side"))):
        triggers.append("momentum shift")

    old_spot, spot = previous.get("spot"), current.get("spot")
    if old_spot is not None and spot is not None:
        for call in active_calls or []:
            level = call.get("invalidation_level")
            if level is None:
                continue
            bias = str(call.get("primary_bias") or "").upper()
            crossed_before = float(old_spot) <= float(level) if bias == "BULLISH" else float(old_spot) >= float(level)
            crossed_now = float(spot) <= float(level) if bias == "BULLISH" else float(spot) >= float(level)
            if crossed_now and not crossed_before:
                triggers.append("invalidation breach")
                break
    return list(dict.fromkeys(triggers))


class _UnavailableReadOnlyQFStore:
    """Empty, read-only interface used when no local QF database is available."""

    readonly = True
    backend = "unavailable"

    @staticmethod
    def qf_horizon_plan(horizon: str, window_open_ms: int):
        return None

    @staticmethod
    def qf_horizon_plans(*args, **kwargs):
        return []

    @staticmethod
    def qf_selfaudits(*args, **kwargs):
        return []


def hydrate_turso_credentials() -> str:
    """Resolve environment-only credentials and hydrate Papu's preferred env pair."""
    papu_url = os.environ.get("PAPU_TURSO_DATABASE_URL", "").strip()
    papu_token = os.environ.get("PAPU_TURSO_AUTH_TOKEN", "").strip()
    if papu_url and papu_token:
        return "papu_turso"

    settings = resolve_turso_settings(secrets={})
    if settings is None:
        return "local_sqlite"
    url, token = settings
    os.environ["PAPU_TURSO_DATABASE_URL"] = url
    os.environ["PAPU_TURSO_AUTH_TOKEN"] = token
    return "turso"


def _read_only_qf_store():
    try:
        store = Store(readonly=True)
    except (OSError, sqlite3.Error) as exc:
        LOGGER.warning(
            "QF persisted plans/audits unavailable; computing from live snapshot only "
            "(%s: %s)", type(exc).__name__, exc)
        return _UnavailableReadOnlyQFStore(), False
    note = getattr(store, "turso_note", None)
    if note:
        LOGGER.warning("QF store connection note: %s", note)
    return store, True


def run_cycle(now_ms: int | None = None, market=None, memory=None,
              qf_store=None) -> dict:
    """Run one data, forecast, confluence, grading, and observation cycle."""
    credential_source = hydrate_turso_credentials()
    owned_memory = memory is None
    if memory is None:
        memory = PapuMemory(secrets={})
    owned_qf_store = qf_store is None
    if qf_store is None:
        qf_store, owned_qf_store = _read_only_qf_store()

    try:
        current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        snapshot = market if market is not None else load_market()
        if hasattr(qf_store, "sync"):
            qf_store.sync(min_gap_s=120)
        quant = read_quant_context(snapshot, current_ms, qf_store=qf_store)
        forecasts = quant["forecasts"]
        self_study = run_if_due(memory, now_ms=current_ms)
        if self_study.get("due"):
            LOGGER.info(
                "Papu self-study: topic=%s studied=%s kept=%s discarded=%s errors=%s",
                self_study.get("topic"), self_study.get("studied"),
                len(self_study.get("kept", [])), len(self_study.get("discarded", [])),
                self_study.get("errors", []),
            )
        puzzles = {
            "WEEKLY_1W": synthesize(
                snapshot, forecasts, "WEEKLY", current_ms, quant.get("raw_order_book")),
            "SWING_1_2D": synthesize(
                snapshot, forecasts, "SWING", current_ms, quant.get("raw_order_book")),
            "INTRADAY": synthesize(
                snapshot, forecasts, "INTRADAY", current_ms, quant.get("raw_order_book")),
        }

        fingerprint = {
            mode: compact_market_fingerprint(snapshot, forecasts, puzzle)
            for mode, puzzle in puzzles.items()
        }
        fingerprint["qf_audit_advisory"] = qf_audit_advisory(quant)
        fingerprint["graded_call_ids"] = []
        fingerprint["watchdog"] = watchdog_snapshot(quant, puzzles)
        previous = memory.observations(limit=1)
        current_watchdog = fingerprint["watchdog"]
        try:
            previous_watchdog = json.loads(memory.get_state("watchdog_snapshot", "{}") or "{}")
        except (TypeError, json.JSONDecodeError):
            previous_watchdog = {}
        watchdog_events = watchdog_triggers(
            previous_watchdog, current_watchdog,
            memory.calls(limit=500, status="ACTIVE"),
        )

        frames = getattr(getattr(snapshot, "spot", None), "frames", {}) or {}
        graded = grade_due_calls(memory, frames, current_ms)
        fingerprint["graded_call_ids"] = [row["id"] for row in graded]
        scripts = build_scripts(current_ms, forecasts, puzzles)
        study_card_ids = [
            str(card["id"]) for card in memory.study_cards(limit=500)
            if card.get("status") == "APPROVED"
        ]
        existing_calls = memory.calls(limit=500)
        existing = {
            (row["horizon_mode"], int(row["window_open_ms"]))
            for row in existing_calls
        }
        existing_ids = {row["id"] for row in existing_calls}
        created_ids = []
        gemini_key = (os.environ.get("PAPU_GEMINI_API_KEY", "").strip()
                      or os.environ.get("GEMINI_API_KEY", "").strip())
        for script in scripts:
            key = (script["horizon_mode"], int(script["window_open_ms"]))
            if key in existing:
                continue
            script["confluence"]["study_card_ids"] = study_card_ids
            if gemini_key:
                script, warning = polish_summary(script, api_key=gemini_key)
                if warning:
                    LOGGER.warning("%s", warning)
            call_id = memory.add_call(script)
            if call_id not in existing_ids:
                created_ids.append(call_id)
                existing_ids.add(call_id)
            existing.add(key)

        advisory = qf_audit_advisory(quant)
        invalidated_calls = [
            row for row in graded if not row["outcome"].get("invalidation_held", True)
        ]
        dispatch_result = {"sent": False, "reason": "No Discord dispatch trigger"}
        checkpoint = mark_timing_checkpoint(current_ms)
        if checkpoint and memory.get_state("last_mark_checkpoint") == checkpoint[0]:
            checkpoint = None
        if created_ids or graded or checkpoint or watchdog_events:
            trigger_parts = []
            if created_ids:
                trigger_parts.append("new 24-hour or intraday window opened")
            if invalidated_calls:
                trigger_parts.append("active script invalidated")
            elif graded:
                trigger_parts.append("closed window finished grading")
            if checkpoint:
                trigger_parts.append(checkpoint[1])
            trigger_parts.extend(watchdog_events)
            dispatch_result = dispatch_papu_brief(
                memory, scripts, trigger="; ".join(trigger_parts),
                spot_price=getattr(getattr(snapshot, "spot", None), "last", None))
            if dispatch_result.get("sent"):
                if checkpoint:
                    memory.set_state("last_mark_checkpoint", checkpoint[0])
                LOGGER.info("Papu Discord brief delivered (intro=%s)",
                            dispatch_result.get("intro_included", False))
            else:
                LOGGER.info("Papu Discord brief not delivered: %s",
                            dispatch_result.get("reason"))
        changes = compare_observations(previous[0] if previous else None, fingerprint)
        observation_type = "ACTIVE_CALL" if created_ids else "SILENT_HOLD"
        summary = (
            f"{observation_type}: created {len(created_ids)} new script(s), "
            f"graded {len(graded)} call(s); QF audit advisory {advisory['status']}."
        )
        observation_id = memory.add_observation(
            current_ms, observation_type, summary, changes)
        memory.set_state("watchdog_snapshot", json.dumps(current_watchdog, sort_keys=True))
        result = {
            "status": observation_type,
            "created_call_ids": created_ids,
            "graded_call_ids": [row["id"] for row in graded],
            "discord_dispatch": dispatch_result,
            "observation_id": observation_id,
            "qf_audit_advisory": advisory,
            "self_study": self_study,
            "papu_memory_backend": getattr(memory, "backend", "injected"),
            "qf_store_backend": getattr(qf_store, "backend", "injected"),
            "credential_source": credential_source,
            "intro_sent_state": memory.get_state("intro_sent") or "0",
            "watchdog_triggers": watchdog_events,
            "mark_timing_checkpoint": checkpoint[0] if checkpoint else None,
        }
        LOGGER.info("%s", json.dumps(result, sort_keys=True, default=str))
        return result
    finally:
        if owned_qf_store and hasattr(qf_store, "close"):
            qf_store.close()
        if owned_memory:
            memory.close()


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("PAPU_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        webhook = resolve_discord_webhook()
        print(f"Papu Discord webhook configured: {bool(webhook)}")
        result = run_cycle()
        dispatch = result.get("discord_dispatch") or {}
        print(f"intro_sent state: {result.get('intro_sent_state') or '0'}")
        print("Discord HTTP status / dispatch result: "
              f"{dispatch.get('reason', 'completed')}")
    except Exception:
        LOGGER.exception("Papu cycle failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
