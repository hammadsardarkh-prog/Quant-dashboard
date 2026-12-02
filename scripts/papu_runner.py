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
from papu.discord_voice import dispatch_papu_brief
from papu.memory import PapuMemory, resolve_turso_settings
from papu.quant_reader import read_quant_context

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
        puzzles = {
            "SWING_1_2D": synthesize(snapshot, forecasts, "SWING", current_ms),
            "INTRADAY": synthesize(snapshot, forecasts, "INTRADAY", current_ms),
        }

        frames = getattr(getattr(snapshot, "spot", None), "frames", {}) or {}
        graded = grade_due_calls(memory, frames, current_ms)
        scripts = build_scripts(current_ms, forecasts, puzzles)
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
        active_trap = sorted({
            str(puzzle["matched_playbook"])
            for puzzle in puzzles.values()
            if puzzle.get("matched_playbook") == "BULL_TRAP_LIQUIDATION_FLUSH_V_RECOVERY"
        })
        trap_signature = "|".join(active_trap)
        previous_trap = memory.get_state("active_trap", "") or ""
        trap_triggered = bool(trap_signature and trap_signature != previous_trap)
        if not trap_signature and previous_trap:
            memory.set_state("active_trap", "")
        dispatch_result = {"sent": False, "reason": "No Discord dispatch trigger"}
        intro_pending = memory.get_state("intro_sent") != "1"
        if created_ids or invalidated_calls or trap_triggered or intro_pending:
            if created_ids:
                trigger = "new active Papu call"
                brief_scripts = scripts
            elif invalidated_calls:
                trigger = "Papu call invalidation"
                invalidated_ids = {row["id"] for row in invalidated_calls}
                brief_scripts = [
                    row for row in existing_calls
                    if row["id"] in invalidated_ids
                ]
                brief_scripts = [
                    {
                        **row,
                        "conflict_note": (row.get("confluence") or {}).get("conflict_note"),
                    }
                    for row in brief_scripts
                ]
            elif trap_triggered:
                trigger = "new bull-trap/liquidation-flush playbook trigger"
                brief_scripts = scripts
            else:
                trigger = "first introduction"
                brief_scripts = scripts
            dispatch_result = dispatch_papu_brief(
                memory, brief_scripts, trigger=trigger)
            if dispatch_result.get("sent"):
                if trap_triggered:
                    memory.set_state("active_trap", trap_signature)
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
            "papu_memory_backend": getattr(memory, "backend", "injected"),
            "qf_store_backend": getattr(qf_store, "backend", "injected"),
            "credential_source": credential_source,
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
        run_cycle()
    except Exception:
        LOGGER.exception("Papu cycle failed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
