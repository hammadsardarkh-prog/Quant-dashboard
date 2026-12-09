"""Papu's isolated persistent memory; this module never uses core.store.Store."""
from __future__ import annotations

import json
import logging
import os
import pathlib
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping

try:
    import libsql
except ImportError:  # SQLite remains a supported local-only backend.
    libsql = None

LOGGER = logging.getLogger(__name__)


PLAYBOOKS = (
    ("BULL_TRAP_LIQUIDATION_FLUSH_V_RECOVERY",
     "Call-wall sweep, liquidation flush, and V-shaped buyer recovery",
     "Sweep above the call wall with crowded longs, flush into a put wall or liquidation pool, then recover on buyer absorption.",
     "Price reclaims the flush zone and taker delta turns positive while the recovery structure holds.",
     "Price accepts below the recovery level or the put-wall/liquidation zone fails."),
    ("PRE_EVENT_RANGE_COMPRESSION",
     "Pre-event range compression",
     "Within 5–10 days of FOMC or CPI, low-velocity mean reversion between dealer walls; fade range extremes.",
     "Price rejects a range extreme and returns inside the dealer-wall range with subdued velocity.",
     "Velocity expands through a wall and holds beyond it."),
    ("FRIDAY_WEEKEND_LIQUIDITY_DRIFT",
     "Friday/weekend liquidity drift",
     "Late-week stop-hunt flush followed by thin-liquidity weekend stabilization or drift.",
     "A sweep is reclaimed and weekend tape stabilizes inside the prior range.",
     "Weekday liquidity returns and confirms a sustained break."),
    ("HIGH_VELOCITY_SIGMA_BREAKOUT",
     "High-velocity sigma breakout",
     "Velocity at or above 1.35x with aligned open interest and taker delta pierces a dealer wall; favor continuation, not a fade.",
     "A directional close beyond the wall is accompanied by rising OI and same-side taker delta.",
     "Price returns through the broken wall or flow/OI alignment reverses."),
    ("CROWDED_FUNDING_OI_SQUEEZE",
     "Crowded funding and OI squeeze",
     "Extreme funding and OI buildup against the 1W/1M bias can force a violent unwind.",
     "Crowded-side positioning remains extended while price confirms the higher-timeframe opposite direction.",
     "Funding normalizes or price reclaims the higher-timeframe bias.")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS papu_playbooks (
    playbook_id TEXT PRIMARY KEY, title TEXT NOT NULL, setup_rule TEXT NOT NULL,
    confirmation TEXT NOT NULL, failure_mode TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS papu_calls (
    id TEXT PRIMARY KEY, horizon_mode TEXT NOT NULL, window_open_ms INTEGER NOT NULL,
    window_close_ms INTEGER NOT NULL, regime TEXT NOT NULL, archetype TEXT NOT NULL,
    primary_bias TEXT NOT NULL, script_summary TEXT NOT NULL, phase_1_trap TEXT NOT NULL,
    phase_2_trigger TEXT NOT NULL, phase_3_landing TEXT NOT NULL,
    upper_bound REAL, lower_bound REAL, invalidation_level REAL,
    confluence_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE',
    outcome_json TEXT, created_ms INTEGER NOT NULL, scored_ms INTEGER,
    UNIQUE(horizon_mode, window_open_ms)
);
CREATE TABLE IF NOT EXISTS papu_observations (
    id TEXT PRIMARY KEY, observed_ms INTEGER NOT NULL, observation_type TEXT NOT NULL,
    summary TEXT NOT NULL, changes_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS papu_lessons (
    id TEXT PRIMARY KEY, call_id TEXT NOT NULL, regime TEXT NOT NULL,
    miss_reason TEXT NOT NULL, lesson_text TEXT NOT NULL,
    weight_delta REAL NOT NULL CHECK(weight_delta >= 0.50 AND weight_delta <= 1.50),
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS papu_study_cards (
    id TEXT PRIMARY KEY, source_type TEXT NOT NULL, source_ref TEXT NOT NULL,
    title TEXT NOT NULL, regime TEXT NOT NULL, setup_rule TEXT NOT NULL,
    confirmation TEXT NOT NULL, failure_mode TEXT NOT NULL,
    confidence REAL NOT NULL, status TEXT NOT NULL, created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS papu_study_grades (
    card_id TEXT NOT NULL, call_id TEXT NOT NULL, passed INTEGER NOT NULL,
    graded_ms INTEGER NOT NULL, PRIMARY KEY(card_id, call_id)
);
CREATE TABLE IF NOT EXISTS papu_state (
    state_key TEXT PRIMARY KEY, state_value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS papu_calls_due ON papu_calls(status, window_close_ms);
CREATE INDEX IF NOT EXISTS papu_calls_regime ON papu_calls(regime, scored_ms);
CREATE INDEX IF NOT EXISTS papu_observations_time ON papu_observations(observed_ms);
CREATE INDEX IF NOT EXISTS papu_lessons_regime ON papu_lessons(regime, created_ms);
CREATE INDEX IF NOT EXISTS papu_study_status ON papu_study_cards(status, created_ms);
CREATE TRIGGER IF NOT EXISTS papu_call_script_immutable
BEFORE UPDATE OF id, horizon_mode, window_open_ms, window_close_ms, regime, archetype,
                 primary_bias, script_summary, phase_1_trap, phase_2_trigger,
                 phase_3_landing, upper_bound, lower_bound, invalidation_level,
                 confluence_json, created_ms ON papu_calls
BEGIN
    SELECT RAISE(ABORT, 'Papu call scripts are immutable');
END;
CREATE TRIGGER IF NOT EXISTS papu_call_no_delete
BEFORE DELETE ON papu_calls
BEGIN
    SELECT RAISE(ABORT, 'Papu calls are immutable');
END;
"""


def _secret_value(secrets: Mapping | None, key: str) -> str:
    if not secrets:
        return ""
    value = secrets.get(key)
    if str(value or "").strip():
        return str(value).strip()
    for section in secrets.values():
        if hasattr(section, "get"):
            value = section.get(key)
            if str(value or "").strip():
                return str(value).strip()
    return ""


def resolve_turso_settings(secrets: Mapping | None = None) -> tuple[str, str] | None:
    """Prefer Papu credentials; otherwise use the shared URL with Papu-only table names."""
    if secrets is None:
        try:
            import streamlit as st
            secrets = st.secrets
        except Exception:  # Missing Streamlit secrets is normal for local development.
            secrets = {}
    for prefix in ("PAPU_TURSO", "TURSO"):
        url = os.environ.get(f"{prefix}_DATABASE_URL", "").strip()
        token = os.environ.get(f"{prefix}_AUTH_TOKEN", "").strip()
        if not url:
            url = _secret_value(secrets, f"{prefix}_DATABASE_URL")
        if not token:
            token = _secret_value(secrets, f"{prefix}_AUTH_TOKEN")
        if url and token:
            return url, token
    return None


def _default_path() -> pathlib.Path:
    configured = os.environ.get("PAPU_MEMORY_PATH", "").strip()
    return (pathlib.Path(configured) if configured else
            pathlib.Path(__file__).resolve().parents[1] / "papu_memory" / "papu.sqlite")


class _PapuTursoConnection:
    """Reconnect Papu's direct Hrana connection once after an expired stream."""

    def __init__(self, url: str, token: str):
        self.url = url
        self.token = token
        self._conn = libsql.connect(url, auth_token=token)

    def execute(self, sql, params=()):
        try:
            return self._conn.execute(sql, params)
        except Exception as exc:
            message = str(exc).lower()
            if "stream not found" not in message and "404" not in message:
                raise
            LOGGER.warning("Papu Turso Hrana stream expired; reconnecting and retrying once")
            old_conn = self._conn
            self._conn = libsql.connect(self.url, auth_token=self.token)
            try:
                old_conn.close()
            except Exception:
                LOGGER.debug("Could not close expired Papu Turso connection", exc_info=True)
            return self._conn.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._conn, name)


class PapuMemory:
    """A small SQLite/libsql adapter whose schema is exclusively `papu_*`."""

    def __init__(self, path: str | os.PathLike | None = None,
                 secrets: Mapping | None = None):
        settings = resolve_turso_settings(secrets) if path is None else None
        self._lock = threading.RLock()
        if settings:
            if libsql is None:
                raise RuntimeError("Papu Turso credentials are configured but libsql is not installed")
            url, token = settings
            self._conn = _PapuTursoConnection(url, token)
            self.backend = "turso"
            self.path = "turso"
        else:
            self.path = str(path) if path == ":memory:" else str(
                pathlib.Path(path) if path is not None else _default_path())
            if self.path != ":memory:":
                pathlib.Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self.backend = "sqlite"
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        self._seed_playbooks()

    def _seed_playbooks(self) -> None:
        with self._lock:
            for key, title, setup, confirmation, failure in PLAYBOOKS:
                self._conn.execute(
                    "INSERT OR IGNORE INTO papu_playbooks "
                    "(playbook_id,title,setup_rule,confirmation,failure_mode) VALUES (?,?,?,?,?)",
                    (key, title, setup, confirmation, failure))
            self._conn.commit()

    def _rows(self, cursor) -> list[dict]:
        names = [str(column[0]).lower() for column in (cursor.description or ())]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    @staticmethod
    def _json(value) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)

    @staticmethod
    def _decode(row: dict, *keys: str) -> dict:
        for key in keys:
            raw = row.get(key)
            if raw:
                row[key.removesuffix("_json")] = json.loads(raw)
        return row

    def list_playbooks(self) -> list[dict]:
        with self._lock:
            return self._rows(self._conn.execute(
                "SELECT * FROM papu_playbooks WHERE enabled=1 ORDER BY playbook_id"))

    def add_call(self, call: dict) -> str:
        call_id = str(call.get("id") or uuid.uuid4())
        fields = ("horizon_mode", "window_open_ms", "window_close_ms", "regime", "archetype",
                  "primary_bias", "script_summary", "phase_1_trap", "phase_2_trigger",
                  "phase_3_landing", "upper_bound", "lower_bound", "invalidation_level")
        values = [call.get(key) for key in fields]
        if any(value is None for value in values[:10]):
            raise ValueError("A Papu call requires its mode, window, regime, archetype, bias, and three phases.")
        if int(values[2]) <= int(values[1]):
            raise ValueError("Papu call close must be later than its open.")
        sql_fields = ",".join(fields)
        placeholders = ",".join("?" for _ in fields)
        confluence = {**(call.get("confluence") or {}),
                      "conflict_note": call.get("conflict_note")}
        with self._lock:
            self._conn.execute(
                f"INSERT OR IGNORE INTO papu_calls (id,{sql_fields},confluence_json,status,created_ms) "
                f"VALUES (?,{placeholders},?,'ACTIVE',?)",
                (call_id, *values, self._json(confluence),
                 int(call.get("created_ms") or 0)))
            self._conn.commit()
            row = self._conn.execute(
                "SELECT id FROM papu_calls WHERE horizon_mode=? AND window_open_ms=?",
                (call["horizon_mode"], int(call["window_open_ms"]))).fetchone()
        return str(row[0])

    def calls(self, limit: int = 20, status: str | None = None) -> list[dict]:
        query = "SELECT * FROM papu_calls"
        params: tuple = ()
        if status:
            query += " WHERE status=?"
            params = (status,)
        query += " ORDER BY created_ms DESC LIMIT ?"
        params += (max(1, min(int(limit), 500)),)
        with self._lock:
            rows = self._rows(self._conn.execute(query, params))
        return [self._decode(row, "confluence_json", "outcome_json") for row in rows]

    def due_calls(self, now_ms: int) -> list[dict]:
        with self._lock:
            rows = self._rows(self._conn.execute(
                "SELECT * FROM papu_calls WHERE status='ACTIVE' AND window_close_ms<=? "
                "ORDER BY window_close_ms", (int(now_ms),)))
        return [self._decode(row, "confluence_json") for row in rows]

    def record_grade(self, call_id: str, outcome: dict, scored_ms: int) -> bool:
        verdict = outcome.get("verdict")
        if verdict not in ("MET", "MISSED"):
            raise ValueError("Papu call outcomes must have a MET or MISSED verdict.")
        status = "GRADED_MET" if verdict == "MET" else "GRADED_MISSED"
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE papu_calls SET status=?,outcome_json=?,scored_ms=? "
                "WHERE id=? AND status='ACTIVE' AND outcome_json IS NULL",
                (status, self._json(outcome), int(scored_ms), str(call_id)))
            self._conn.commit()
            return cursor.rowcount == 1

    def graded_count(self, regime: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM papu_calls WHERE regime=? AND status IN ('GRADED_MET','GRADED_MISSED')",
                (regime,)).fetchone()
        return int(row[0])

    def add_lesson(self, call_id: str, regime: str, miss_reason: str,
                   lesson_text: str, requested_weight: float, created_ms: int) -> str | None:
        if self.graded_count(regime) < 5:
            return None
        weight = min(1.50, max(0.50, float(requested_weight)))
        lesson_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO papu_lessons "
                "(id,call_id,regime,miss_reason,lesson_text,weight_delta,created_ms) "
                "VALUES (?,?,?,?,?,?,?)",
                (lesson_id, str(call_id), regime, miss_reason, lesson_text, weight, int(created_ms)))
            self._conn.commit()
        return lesson_id

    def lessons(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return self._rows(self._conn.execute(
                "SELECT * FROM papu_lessons ORDER BY created_ms DESC LIMIT ?",
                (max(1, min(int(limit), 500)),)))

    def add_observation(self, observed_ms: int, observation_type: str,
                        summary: str, changes: dict) -> str:
        if observation_type not in ("SILENT_HOLD", "ACTIVE_CALL"):
            raise ValueError("Observation type must be SILENT_HOLD or ACTIVE_CALL.")
        observation_id = str(uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO papu_observations (id,observed_ms,observation_type,summary,changes_json) "
                "VALUES (?,?,?,?,?)",
                (observation_id, int(observed_ms), observation_type, summary, self._json(changes)))
            self._conn.commit()
        return observation_id

    def observations(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._rows(self._conn.execute(
                "SELECT * FROM papu_observations ORDER BY observed_ms DESC LIMIT ?",
                (max(1, min(int(limit), 500)),)))
        return [self._decode(row, "changes_json") for row in rows]

    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_value FROM papu_state WHERE state_key=?", (str(key),)
            ).fetchone()
        return str(row[0]) if row else default

    def set_state(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO papu_state(state_key,state_value) VALUES(?,?) "
                "ON CONFLICT(state_key) DO UPDATE SET state_value=excluded.state_value",
                (str(key), str(value)),
            )
            self._conn.commit()

    def claim_intro(self, now_ms: int | None = None) -> bool:
        """Atomically claim the one-time introduction, recovering abandoned claims."""
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO papu_state(state_key,state_value) VALUES('intro_sent','0')"
            )
            self._conn.commit()
            cursor = self._conn.execute(
                "UPDATE papu_state SET state_value=? WHERE state_key='intro_sent' AND ("
                "state_value='0' OR state_value='sending' OR "
                "(substr(state_value,1,8)='sending:' AND "
                "CAST(substr(state_value,9) AS INTEGER)<=?))",
                (f"sending:{now}", now - 120_000),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def add_study_card(self, card: dict) -> str:
        card_id = str(card.get("id") or uuid.uuid4())
        with self._lock:
            self._conn.execute(
                "INSERT INTO papu_study_cards "
                "(id,source_type,source_ref,title,regime,setup_rule,confirmation,failure_mode,"
                "confidence,status,created_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (card_id, card["source_type"], card["source_ref"], card["title"],
                 card.get("regime", "UNSPECIFIED"), card["setup_rule"], card["confirmation"],
                 card["failure_mode"], float(card["confidence"]), card.get("status", "PENDING"),
                 int(card.get("created_ms") or 0)))
            self._conn.commit()
        return card_id

    def update_study_card(self, card_id: str, **fields) -> bool:
        allowed = {"source_type", "source_ref", "title", "regime", "setup_rule",
                   "confirmation", "failure_mode", "confidence", "status"}
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return False
        assignments = ",".join(f"{key}=?" for key in updates)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE papu_study_cards SET {assignments} WHERE id=?",
                (*updates.values(), str(card_id)))
            self._conn.commit()
        return cursor.rowcount == 1

    def delete_study_card(self, card_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM papu_study_cards WHERE id=?", (str(card_id),))
            self._conn.commit()
        return cursor.rowcount == 1

    def study_cards(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return self._rows(self._conn.execute(
                "SELECT * FROM papu_study_cards ORDER BY created_ms DESC LIMIT ?",
                (max(1, min(int(limit), 500)),)))

    def record_study_grade(self, card_id: str, call_id: str, passed: bool,
                           graded_ms: int) -> dict:
        """Record one live-window outcome and remove a rule after five poor grades."""
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM papu_study_cards WHERE id=?", (str(card_id),)
            ).fetchone()
            if not exists:
                return {"recorded": False, "deleted": False, "grades": 0, "score": None}
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO papu_study_grades(card_id,call_id,passed,graded_ms) "
                "VALUES(?,?,?,?)",
                (str(card_id), str(call_id), int(bool(passed)), int(graded_ms)),
            )
            if cursor.rowcount != 1:
                row = self._conn.execute(
                    "SELECT COUNT(*), COALESCE(AVG(passed), 0) FROM papu_study_grades "
                    "WHERE card_id=?", (str(card_id),)
                ).fetchone()
                return {"recorded": False, "deleted": False,
                        "grades": int(row[0]), "score": float(row[1])}
            row = self._conn.execute(
                "SELECT COUNT(*), AVG(passed) FROM papu_study_grades WHERE card_id=?",
                (str(card_id),),
            ).fetchone()
            grades, score = int(row[0]), float(row[1])
            deleted = grades >= 5 and score < 0.40
            if deleted:
                self._conn.execute("DELETE FROM papu_study_cards WHERE id=?", (str(card_id),))
                self._conn.execute("DELETE FROM papu_study_grades WHERE card_id=?", (str(card_id),))
            self._conn.commit()
        return {"recorded": True, "deleted": deleted, "grades": grades, "score": score}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
