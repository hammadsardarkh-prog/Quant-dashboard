"""Headless one-cycle Papu desk runner."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import time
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
            "WEEKLY_1W": synthesize(snapshot, forecasts, "WEEKLY", current_ms),
            "SWING_1_2D": synthesize(snapshot, forecasts, "SWING", current_ms),
            "INTRADAY": synthesize(snapshot, forecasts, "INTRADAY", current_ms),
        }

        frames = getattr(getattr(snapshot, "spot", None), "frames", {}) or {}
        graded = grade_due_calls(memory, frames, current_ms)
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
        created_scripts = []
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
                created_scripts.append(script)
                existing_ids.add(call_id)
            existing.add(key)

        advisory = qf_audit_advisory(quant)
        invalidated_calls = [
            row for row in graded if not row["outcome"].get("invalidation_held", True)
        ]
        dispatch_result = {"sent": False, "reason": "No Discord dispatch trigger"}
        intro_pending = memory.get_state("intro_sent") != "1"
        opened_keys = {
            (script["horizon_mode"], int(script["window_open_ms"]))
            for script in created_scripts
        }
        opened_ids = {
            row["id"] for row in memory.calls(limit=500)
            if (row["horizon_mode"], int(row["window_open_ms"])) in opened_keys
            and row["id"] in created_ids
        }
        graded_ids = {row["id"] for row in graded}
        call_rows = {row["id"]: row for row in memory.calls(limit=500)}
        message_ids = opened_ids | graded_ids
        if message_ids or intro_pending:
            trigger_parts = []
            if opened_ids:
                trigger_parts.append("new 24-hour or intraday window opened")
            if invalidated_calls:
                trigger_parts.append("active script invalidated")
            elif graded:
                trigger_parts.append("closed window finished grading")
            if not trigger_parts:
                trigger_parts.append("first introduction")
            outcomes = {row["id"]: row for row in graded}
            brief_scripts = []
            for call_id in sorted(message_ids):
                row = call_rows.get(call_id)
                if not row:
                    continue
                script = {
                    **row,
                    "conflict_note": (row.get("confluence") or {}).get("conflict_note"),
                }
                if call_id in outcomes:
                    script["outcome"] = outcomes[call_id]["outcome"]
                brief_scripts.append(script)
            dispatch_result = dispatch_papu_brief(
                memory, brief_scripts, trigger="; ".join(trigger_parts))
            if dispatch_result.get("sent"):
                LOGGER.info("Papu Discord brief delivered (intro=%s)",
                            dispatch_result.get("intro_included", False))
            else:
                LOGGER.info("Papu Discord brief not delivered: %s",
                            dispatch_result.get("reason"))
        fingerprint = {
            mode: compact_market_fingerprint(
                snapshot, forecasts, puzzle)
            for mode, puzzle in puzzles.items()
        }
        fingerprint["qf_audit_advisory"] = advisory
        fingerprint["graded_call_ids"] = [row["id"] for row in graded]
        previous = memory.observations(limit=1)
        changes = compare_observations(previous[0] if previous else None, fingerprint)
        observation_type = "ACTIVE_CALL" if created_ids else "SILENT_HOLD"
        summary = (
            f"{observation_type}: created {len(created_ids)} new script(s), "
            f"graded {len(graded)} call(s); QF audit advisory {advisory['status']}."
        )
        observation_id = memory.add_observation(
            current_ms, observation_type, summary, changes)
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
