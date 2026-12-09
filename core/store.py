"""SQLite persistence for anchored verdicts, the Live Recon 4h anchor and its side notes, the anchor log,
accuracy calls/reports and signal history.

Standard SQL only so a Postgres backend can sit behind the same interface later.
Path comes from TI_DATA_DIR (default ./data). ":memory:" is supported for tests."""
from __future__ import annotations

import json
import logging
import os
import pathlib
import sqlite3
import threading
import time
from typing import Any, ClassVar

# Live Recon anchors were pinned before every category had a war room. They carry over as "live",
# and re-running this on every open is harmless: both statements skip rows already copied.
MIGRATE = """
INSERT OR IGNORE INTO recon_anchors (category, window_open_ms, window_close_ms, published_ms, bias, margin,
    confidence, trap, price, payload)
SELECT 'live', window_open_ms, window_close_ms, published_ms, bias, margin, confidence, trap, price, payload
FROM live_anchors;
INSERT INTO recon_side_notes (category, window_open_ms, ts_ms, kind, dedup_key, headline, detail, price)
SELECT 'live', l.window_open_ms, l.ts_ms, l.kind, l.dedup_key, l.headline, l.detail, l.price
FROM live_side_notes l
WHERE NOT EXISTS (SELECT 1 FROM recon_side_notes r WHERE r.category = 'live'
                  AND r.window_open_ms = l.window_open_ms AND r.dedup_key = l.dedup_key);
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS anchors (
    category TEXT PRIMARY KEY, payload TEXT NOT NULL, since_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS anchor_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, category TEXT NOT NULL,
    from_dir TEXT, to_dir TEXT NOT NULL, price REAL, triggers TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, category TEXT NOT NULL, direction TEXT NOT NULL,
    confidence REAL, price REAL NOT NULL, sigma_pct REAL, horizon_ms INTEGER NOT NULL,
    scored_ms INTEGER, realised_pct REAL, hit INTEGER);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT, report_id TEXT UNIQUE NOT NULL, ts_ms INTEGER NOT NULL,
    classification TEXT NOT NULL, price REAL NOT NULL, sigma24_pct REAL, majority_dir TEXT,
    move_24h_pct REAL, hit_24h INTEGER, move_7d_pct REAL, hit_7d INTEGER,
    mode TEXT NOT NULL DEFAULT '15-agent', snapshot_id TEXT, plan TEXT, plan_outcome TEXT, plan_scored_ms INTEGER,
    payload TEXT);
CREATE TABLE IF NOT EXISTS live_anchors (
    window_open_ms INTEGER PRIMARY KEY, window_close_ms INTEGER NOT NULL, published_ms INTEGER NOT NULL,
    bias TEXT NOT NULL, margin REAL, confidence REAL, trap TEXT, price REAL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS live_side_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, window_open_ms INTEGER NOT NULL, ts_ms INTEGER NOT NULL,
    kind TEXT NOT NULL, dedup_key TEXT NOT NULL, headline TEXT NOT NULL, detail TEXT, price REAL);
CREATE INDEX IF NOT EXISTS idx_side_notes_window ON live_side_notes (window_open_ms, ts_ms);
CREATE TABLE IF NOT EXISTS recon_anchors (
    category TEXT NOT NULL, window_open_ms INTEGER NOT NULL, window_close_ms INTEGER NOT NULL,
    published_ms INTEGER NOT NULL, bias TEXT NOT NULL, margin REAL, confidence REAL, trap TEXT, price REAL,
    payload TEXT NOT NULL, PRIMARY KEY (category, window_open_ms));
CREATE TABLE IF NOT EXISTS recon_side_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL, window_open_ms INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL, kind TEXT NOT NULL, dedup_key TEXT NOT NULL, headline TEXT NOT NULL,
    detail TEXT, price REAL);
CREATE INDEX IF NOT EXISTS idx_recon_notes ON recon_side_notes (category, window_open_ms, ts_ms);
CREATE TABLE IF NOT EXISTS traps (
    id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL, side TEXT NOT NULL,
    timeframe TEXT NOT NULL, level REAL NOT NULL, invalidation REAL NOT NULL, plays_out REAL NOT NULL,
    declared_ms INTEGER NOT NULL, score REAL, head_call TEXT, evidence TEXT NOT NULL, notes TEXT,
    status TEXT NOT NULL DEFAULT 'active', resolved_ms INTEGER, resolved_price REAL, detail TEXT);
CREATE INDEX IF NOT EXISTS idx_traps_open ON traps (status, category, level);
CREATE INDEX IF NOT EXISTS idx_traps_live ON traps (status, side, timeframe, level);
CREATE TABLE IF NOT EXISTS recon_scores (
    category TEXT NOT NULL, window_open_ms INTEGER NOT NULL, scored_ms INTEGER NOT NULL,
    open_price REAL NOT NULL, close_price REAL NOT NULL, move_pct REAL NOT NULL, realised TEXT NOT NULL,
    bias TEXT NOT NULL, direction_hit INTEGER NOT NULL, trap TEXT, trap_hit INTEGER,
    bull_brier REAL, bear_brier REAL, PRIMARY KEY (category, window_open_ms));
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT, opened_ms INTEGER NOT NULL, asset TEXT NOT NULL,
    side TEXT NOT NULL, entry REAL NOT NULL, stop REAL NOT NULL, given_stop REAL,
    stop_verdict TEXT NOT NULL, category TEXT NOT NULL, plan TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open', closed_ms INTEGER, closed_reason TEXT, closed_price REAL,
    refreshed_ms INTEGER);
CREATE INDEX IF NOT EXISTS idx_trades_open ON trades (status, opened_ms);
CREATE TABLE IF NOT EXISTS trade_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, trade_id INTEGER NOT NULL, ts_ms INTEGER NOT NULL,
    kind TEXT NOT NULL, dedup_key TEXT NOT NULL, headline TEXT NOT NULL, price REAL,
    notified INTEGER NOT NULL DEFAULT 0, claimed_ms INTEGER);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trade_events_once ON trade_events (trade_id, dedup_key);
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, category TEXT NOT NULL,
    squeeze_score INTEGER, price REAL);
CREATE TABLE IF NOT EXISTS futures_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, funding_rate REAL, open_interest_usd REAL);
CREATE INDEX IF NOT EXISTS idx_futures_samples_ts ON futures_samples (ts_ms);
CREATE TABLE IF NOT EXISTS dominance_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, btc_pct REAL, total_mcap_usd REAL);
CREATE INDEX IF NOT EXISTS idx_dominance_samples_ts ON dominance_samples (ts_ms);
CREATE TABLE IF NOT EXISTS market_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts_ms INTEGER NOT NULL, kind TEXT NOT NULL,
    dedup_key TEXT NOT NULL UNIQUE, headline TEXT NOT NULL, price REAL, notified INTEGER NOT NULL DEFAULT 0,
    claimed_ms INTEGER);
CREATE TABLE IF NOT EXISTS cascade_states (
    category TEXT PRIMARY KEY, state TEXT NOT NULL, ts_ms INTEGER NOT NULL, since_ms INTEGER, prior_state TEXT);
CREATE TABLE IF NOT EXISTS qf_weeks (
    week_ms INTEGER PRIMARY KEY, created_ms INTEGER NOT NULL, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS qf_plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT, day_ms INTEGER NOT NULL, version INTEGER NOT NULL,
    created_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, regime TEXT NOT NULL, payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', closed_ms INTEGER, closed_reason TEXT, scored_ms INTEGER,
    outcome TEXT, UNIQUE (day_ms, version));
CREATE TABLE IF NOT EXISTS qf_horizon_forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon TEXT NOT NULL,
    window_open_ms INTEGER NOT NULL,
    window_close_ms INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    payload TEXT NOT NULL,
    outcome TEXT,
    scored_ms INTEGER,
    UNIQUE (horizon, window_open_ms));
CREATE TABLE IF NOT EXISTS qf_horizon_plans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon TEXT NOT NULL,
    window_open_ms INTEGER NOT NULL,
    window_close_ms INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ON-TRACK',
    target_hit_ms INTEGER,
    payload TEXT NOT NULL,
    outcome TEXT,
    scored_ms INTEGER,
    UNIQUE (horizon, window_open_ms, version));
CREATE TABLE IF NOT EXISTS qf_selfaudit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    horizon TEXT NOT NULL,
    window_open_ms INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    created_ms INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    lesson TEXT NOT NULL,
    UNIQUE (source, horizon, window_open_ms, version));
CREATE TABLE IF NOT EXISTS qf_calibration_state (
    horizon TEXT PRIMARY KEY,
    factor_multipliers TEXT NOT NULL,
    sigma_multiplier REAL NOT NULL,
    drift_bias_adjustment REAL NOT NULL,
    velocity_elasticity REAL NOT NULL DEFAULT 1.0,
    updated_ms INTEGER NOT NULL,
    rectification_summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS qf_daily_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_open_ms INTEGER NOT NULL UNIQUE,
    window_close_ms INTEGER NOT NULL,
    created_ms INTEGER NOT NULL,
    predicted_direction TEXT NOT NULL,
    time_window TEXT NOT NULL,
    target_price REAL,
    invalidation_price REAL,
    confluences TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    scored_ms INTEGER,
    outcome TEXT);
CREATE INDEX IF NOT EXISTS idx_qf_daily_decisions_due
    ON qf_daily_decisions (status, window_close_ms);
CREATE TABLE IF NOT EXISTS book_reports (
    ts_ms INTEGER PRIMARY KEY, payload TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_calls_open ON calls (scored_ms, ts_ms);
CREATE INDEX IF NOT EXISTS idx_signals_cat ON signals (category, ts_ms);
CREATE INDEX IF NOT EXISTS idx_reports_ts ON reports (ts_ms);
CREATE INDEX IF NOT EXISTS idx_market_alerts_key ON market_alerts (dedup_key);
"""


def default_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("TI_DATA_DIR", "data")) / "trap_intel.sqlite"


def _rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def _qf_json(value: Any) -> str:
    from core.qf_horizons import json_safe_copy
    return json.dumps(json_safe_copy(value), allow_nan=False)


def _lower_row(cur, values) -> dict:
    """sqlite3's row factory, a dict with lower-cased column names. A Turso-created table names its `plan`
    column `PLAN` (see _TursoCursor); sqlite3.Row answered row["plan"] case-insensitively but dict(row) kept
    `PLAN`, so the MCP server, which reads the replica file through sqlite3, served every pinned trade with
    an empty plan (17 Nov). Every column in SCHEMA is lowercase, so this restores the names exactly."""
    return {str(d[0]).lower(): v for d, v in zip(cur.description, values)}


log = logging.getLogger(__name__)

_LOCAL_ENV_PATH = pathlib.Path("/workspaces/Quant-dashboard/.env")


def _load_local_env(path: str | os.PathLike = _LOCAL_ENV_PATH) -> None:
    """Load missing environment variables from the workspace .env without overriding process state."""
    env_path = pathlib.Path(path)
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key not in os.environ:
            os.environ[key] = value

try:                                # Turso's client; absent on a machine that only ever uses a local file
    import libsql
except ImportError:                 # pragma: no cover - depends on the environment
    libsql = None

DB_ERRORS: tuple[type[BaseException], ...] = (sqlite3.Error,) + ((libsql.Error,) if libsql else ())


def turso_settings() -> tuple[str, str] | None:
    """(url, token) when both are set in the environment: the dashboard and the worker then share one
    hosted database. Streamlit Cloud wipes a local file on every deploy, which is why the accuracy
    report never reached ten scored windows."""
    url, token = os.environ.get("TURSO_DATABASE_URL", "").strip(), os.environ.get("TURSO_AUTH_TOKEN", "").strip()
    return (url, token) if url and token else None


TURSO_KEYS = ("TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN")


def find_turso(secrets: dict) -> dict[str, str]:
    """TURSO_* from a secrets mapping, at the top level or one section down. Lines added at the bottom of
    a Streamlit secrets box that has a [section] above them belong to that section, so a top-level lookup
    missed them and the dashboard stayed on its local file (27 Oct). Returns only what was found."""
    found: dict[str, str] = {}
    for k in TURSO_KEYS:
        v = secrets.get(k)
        if not str(v or "").strip():
            v = next((sec.get(k) for sec in secrets.values()
                      if hasattr(sec, "get") and str(sec.get(k) or "").strip()), None)
        if str(v or "").strip():
            found[k] = str(v).strip()
    return found


class _TursoCursor:
    """libsql returns tuples; the store reads columns by name, as sqlite3.Row allowed. Rows come back as
    dicts built from the cursor's own column names, so not one query had to change.

    Names are lower-cased. Turso's server rewrites a column whose name is an SQL keyword: `plan` was
    stored and returned as `PLAN` (reports.plan and trades.plan, 27 Oct), so row["plan"] - every plan
    alert and every pinned trade - would have raised. Every column in SCHEMA is lowercase, so
    lower-casing restores the names exactly."""

    def __init__(self, cur):
        self._cur = cur

    def _names(self) -> list[str]:
        return [str(d[0]).lower() for d in self._cur.description] if self._cur.description else []

    def _row(self, values):
        return None if values is None else dict(zip(self._names(), values))

    def fetchone(self):
        return self._row(self._cur.fetchone())

    def fetchall(self):
        names = self._names()
        return [dict(zip(names, v)) for v in self._cur.fetchall()]

    def __iter__(self):
        return iter(self.fetchall())

    @property
    def rowcount(self):
        return self._cur.rowcount

    @property
    def lastrowid(self):
        return self._cur.lastrowid


class _TursoConnection:
    """An embedded replica: a local copy synced with Turso. Reads are local (well under a millisecond);
    writes go to Turso and are visible to this connection at once; another process's writes arrive on
    sync(). Measured from the worker VM 27 Oct: connect + sync 1.0 s, write 0.9 s cold, read 0.4 ms."""

    def __init__(self, path: str | None, url: str, token: str, direct: bool = False):
        """`direct`: no replica at all. Every statement is a round trip to Turso and is metered as rows
        read and written, never as syncs. Turso bills every page a replica pulls back (3 GB a month on the
        free plan): the worker's replica pulled 250-330 MB a day until 9 Nov and 40-75 MB a day after, and
        the account was blocked on 23 Nov. The worker runs direct; the dashboard keeps its replica, where a
        page load must read locally."""
        self.direct = bool(direct)
        self.path = path
        self.url = url
        self.token = token
        self._conn = self._open()

    def _open(self):
        if self.direct:
            return libsql.connect(self.url, auth_token=self.token)
        conn = libsql.connect(self.path, sync_url=self.url, auth_token=self.token)
        conn.sync()
        return conn

    @staticmethod
    def _is_expired_stream(exc: Exception) -> bool:
        message = str(exc).lower()
        return "stream not found" in message or "404" in message

    def _reconnect(self) -> None:
        old_conn = self._conn
        self._conn = self._open()
        try:
            old_conn.close()
        except Exception:
            log.debug("store: could not close expired Turso connection", exc_info=True)

    def execute(self, sql, params=()):
        try:
            cursor = self._conn.execute(sql, params)
        except Exception as exc:
            if not self._is_expired_stream(exc):
                raise
            log.warning("store: Turso Hrana stream expired; reconnecting and retrying once")
            self._reconnect()
            cursor = self._conn.execute(sql, params)
        return _TursoCursor(cursor)

    def executescript(self, script):
        self._conn.executescript(script)
        # the script ran on Turso; until a sync the local copy has not seen the tables it created, and the
        # column check right after it would read an empty or older table
        self.sync()

    def commit(self):
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()

    def sync(self):
        if not self.direct:
            self._conn.sync()

    def close(self):
        self._conn.close()


class Store:
    def __init__(self, path: str | os.PathLike | None = None, readonly: bool = False, direct: bool = False):
        """`readonly` (the MCP server): the schema is not created or migrated and a file store is opened
        with SQLite's mode=ro, so nothing can be written through it; on Turso the embedded replica is
        synced and read, and a write raises on the database side. `direct` (the worker): on Turso, no
        embedded replica, every statement a round trip (see _TursoConnection); on a local file it means
        nothing."""
        self.readonly = bool(readonly)
        self.direct = False
        _load_local_env()
        if path == ":memory:":
            self.path = ":memory:"
        else:
            p = pathlib.Path(path) if path else default_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(p)
        # Why the store is not on Turso, in words the page can show: on Streamlit Cloud nobody can read the
        # logs but the app's owner, so "it fell back to the local file" has to say why on screen.
        self.turso_note: str | None = None
        turso = turso_settings() if self.path != ":memory:" else None
        if self.path != ":memory:" and turso is None:
            missing = [k for k in ("TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN") if not os.environ.get(k, "").strip()]
            self.turso_note = "not set: " + ", ".join(missing)
        if turso and libsql is None:
            log.error("store: TURSO_* is set but the libsql package is missing; using the local file")
            self.turso_note = "TURSO_* is set but the libsql package is not installed"
            turso = None
        self.backend = "sqlite"
        self._last_sync: float | None = None
        if turso:
            # the replica lives beside the old file, under its own name: the two formats never mix
            replica = str(pathlib.Path(self.path).with_suffix(".turso.db"))
            try:
                self._conn = _TursoConnection(None if direct else replica, *turso, direct=direct)
                self.path, self.backend, self.direct = ("turso" if direct else replica), "turso", bool(direct)
            except Exception as e:  # noqa: BLE001 - a bad token or a network failure falls back, said so
                log.error("store: Turso connection failed (%s: %s); using the local file", type(e).__name__, e)
                # the message names the URL at most, never the token (libsql does not echo it)
                self.turso_note = f"could not connect to Turso: {type(e).__name__}: {str(e)[:160]}"
        if self.backend != "turso":
            if self.readonly and self.path != ":memory:":
                self._conn = sqlite3.connect(f"file:{pathlib.Path(self.path).as_posix()}?mode=ro", uri=True,
                                             check_same_thread=False)
            else:
                self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.row_factory = _lower_row
            self.backend = "sqlite"
        self._lock = threading.Lock()
        if self.readonly:
            return
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._add_missing_columns()
            self._conn.executescript(MIGRATE)
            self._conn.commit()

    # ---- anchors ----
    # CREATE TABLE IF NOT EXISTS adds a missing table but never a missing column, so a database written
    # by an older revision opened without complaint and then failed at the first write: touch_trade - the
    # Refresh button - and the whole alert dispatch died with "no such column". Streamlit Cloud wipes the
    # file on reboot so it would not show there, but any persistent volume keeps it.
    EXPECTED_COLUMNS: ClassVar[dict[str, dict[str, str]]] = {
        "trades": {"refreshed_ms": "INTEGER", "closed_ms": "INTEGER", "closed_reason": "TEXT",
                   "closed_price": "REAL", "given_stop": "REAL"},
        "trade_events": {"notified": "INTEGER NOT NULL DEFAULT 0", "price": "REAL", "claimed_ms": "INTEGER"},
        "traps": {"resolved_ms": "INTEGER", "resolved_price": "REAL", "notes": "TEXT", "score": "REAL",
                  "head_call": "TEXT", "detail": "TEXT"},
        # which pipeline wrote a report, the snapshot it read, and its plan as numbers with how it ended
        "market_alerts": {"claimed_ms": "INTEGER"},
        "cascade_states": {"since_ms": "INTEGER", "prior_state": "TEXT"},
        "reports": {"mode": "TEXT NOT NULL DEFAULT '15-agent'", "snapshot_id": "TEXT", "plan": "TEXT",
                    "plan_outcome": "TEXT", "plan_scored_ms": "INTEGER", "payload": "TEXT"},
        "qf_horizon_plans": {"target_hit_ms": "INTEGER"},
        "qf_calibration_state": {"velocity_elasticity": "REAL NOT NULL DEFAULT 1.0"},
    }

    def _add_missing_columns(self) -> None:
        """Bring an older file's columns up to what the code expects. Caller holds the lock."""
        for table, columns in self.EXPECTED_COLUMNS.items():
            try:
                # SQLite column names are case-insensitive, and Turso stores some upper-cased (PLAN)
                have = {str(r["name"]).lower() for r in self._conn.execute(f"PRAGMA table_info({table})")}
            except DB_ERRORS:
                continue
            if not have:
                continue                 # the table does not exist; SCHEMA has just created it
            for name, decl in columns.items():
                if name in have:
                    continue
                try:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    log.warning("store: added missing column %s.%s", table, name)
                except (*DB_ERRORS, ValueError) as e:  # noqa: PERF203 - one per column, and rare; Turso raises ValueError
                    log.error("store: could not add %s.%s (%s)", table, name, e)
        self._conn.commit()

    def get_anchor(self, category: str) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT payload, since_ms FROM anchors WHERE category=?", (category,)).fetchone()
        return {"payload": json.loads(r["payload"]), "since_ms": int(r["since_ms"])} if r else None

    def set_anchor(self, category: str, payload: dict, since_ms: int) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO anchors (category, payload, since_ms) VALUES (?,?,?) "
                               "ON CONFLICT(category) DO UPDATE SET payload=excluded.payload, since_ms=excluded.since_ms",
                               (category, json.dumps(payload, default=str), int(since_ms)))
            self._conn.commit()

    def log_anchor_change(self, ts_ms: int, category: str, from_dir: str | None, to_dir: str, price: float | None, triggers: list[str]) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO anchor_log (ts_ms, category, from_dir, to_dir, price, triggers) VALUES (?,?,?,?,?,?)",
                               (int(ts_ms), category, from_dir, to_dir, price, json.dumps(triggers)))
            self._conn.commit()

    def anchor_log(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = _rows(self._conn.execute("SELECT * FROM anchor_log ORDER BY ts_ms DESC, id DESC LIMIT ?", (int(limit),)))
        for r in rows:
            r["triggers"] = json.loads(r["triggers"])
        return rows

    # ---- calls ----
    def add_call(self, ts_ms: int, category: str, direction: str, confidence: float | None, price: float,
                 sigma_pct: float | None, horizon_ms: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO calls (ts_ms, category, direction, confidence, price, sigma_pct, horizon_ms) VALUES (?,?,?,?,?,?,?)",
                (int(ts_ms), category, direction, confidence, float(price), sigma_pct, int(horizon_ms)))
            self._conn.commit()
            return int(cur.lastrowid)

    def last_call(self, category: str) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM calls WHERE category=? ORDER BY ts_ms DESC, id DESC LIMIT 1",
                                   (category,)).fetchone()
        return dict(r) if r else None

    def due_calls(self, now_ms: int) -> list[dict]:
        with self._lock:
            return _rows(self._conn.execute("SELECT * FROM calls WHERE scored_ms IS NULL AND ts_ms + horizon_ms <= ? ORDER BY ts_ms", (int(now_ms),)))

    def score_call(self, call_id: int, scored_ms: int, realised_pct: float, hit: bool) -> None:
        with self._lock:
            self._conn.execute("UPDATE calls SET scored_ms=?, realised_pct=?, hit=? WHERE id=?", (int(scored_ms), float(realised_pct), 1 if hit else 0, int(call_id)))
            self._conn.commit()

    def calls(self, limit: int = 200, scored_only: bool = False) -> list[dict]:
        q = "SELECT * FROM calls" + (" WHERE scored_ms IS NOT NULL" if scored_only else "") + " ORDER BY ts_ms DESC LIMIT ?"
        with self._lock:
            return _rows(self._conn.execute(q, (int(limit),)))

    # ---- reports ----
    def add_report(self, report_id: str, ts_ms: int, classification: str, price: float, sigma24_pct: float | None,
                   majority_dir: str | None, mode: str = "15-agent", snapshot_id: str | None = None,
                   plan: str | None = None, payload: str | None = None) -> bool:
        """`payload` is the whole report as JSON, so a report run in one browser can be read in another.
        Without it the row carries only what the worker needs to alert on and score the report."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO reports (report_id, ts_ms, classification, price, sigma24_pct, majority_dir, "
                "mode, snapshot_id, plan, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (report_id, int(ts_ms), classification, float(price), sigma24_pct, majority_dir, mode, snapshot_id,
                 plan, payload))
            self._conn.commit()
            return cur.rowcount == 1

    def reports(self, limit: int = 50) -> list[dict]:
        """Newest first, without the report bodies: a body can run to 100 KB, and the callers here read the
        summary columns only."""
        with self._lock:
            return _rows(self._conn.execute(
                "SELECT id, report_id, ts_ms, classification, price, sigma24_pct, majority_dir, move_24h_pct, hit_24h, "
                "move_7d_pct, hit_7d, mode, snapshot_id, plan, plan_outcome, plan_scored_ms FROM reports "
                "ORDER BY ts_ms DESC LIMIT ?", (int(limit),)))

    def report_body(self, report_id: str | None = None, mode: str | None = None) -> dict | None:
        """One report with its body parsed: the one named, or the newest saved whole (of `mode` when given).
        None when there is no such report or it was saved without a body."""
        where, args = ["payload IS NOT NULL"], []
        if report_id:
            where.append("report_id=?")
            args.append(str(report_id))
        if mode:
            where.append("mode=?")
            args.append(str(mode))
        with self._lock:
            r = self._conn.execute("SELECT * FROM reports WHERE " + " AND ".join(where) +
                                   " ORDER BY ts_ms DESC LIMIT 1", tuple(args)).fetchone()
        if not r:
            return None
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"])
        except (TypeError, ValueError):
            return None
        return d

    def latest_report_payloads(self) -> dict[str, dict]:
        """The newest report of each pipeline that was saved whole: {mode: {report_id, ts_ms, mode, payload}}.
        Reports from before bodies were kept have no payload and are not here."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT report_id, ts_ms, mode, payload FROM reports WHERE payload IS NOT NULL "
                "ORDER BY ts_ms DESC LIMIT 20"))
        out: dict[str, dict] = {}
        for r in rows:
            out.setdefault(str(r["mode"]), r)
        return out

    def set_plan_outcome(self, row_id: int, outcome: str, scored_ms: int | None) -> None:
        """`open` keeps a plan live (scored_ms None); anything else is final."""
        with self._lock:
            self._conn.execute("UPDATE reports SET plan_outcome=?, plan_scored_ms=? WHERE id=?",
                               (outcome, scored_ms, int(row_id)))
            self._conn.commit()

    def score_report(self, row_id: int, horizon: str, move_pct: float, hit: bool) -> None:
        col_move, col_hit = ("move_24h_pct", "hit_24h") if horizon == "24h" else ("move_7d_pct", "hit_7d")
        with self._lock:
            self._conn.execute(f"UPDATE reports SET {col_move}=?, {col_hit}=? WHERE id=?", (float(move_pct), 1 if hit else 0, int(row_id)))
            self._conn.commit()

    # ---- signals ----
    def add_signal(self, ts_ms: int, category: str, squeeze_score: int | None, price: float | None) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO signals (ts_ms, category, squeeze_score, price) VALUES (?,?,?,?)", (int(ts_ms), category, squeeze_score, price))
            self._conn.commit()

    def last_signal(self, category: str, before_ms: int | None = None) -> dict | None:
        q = "SELECT * FROM signals WHERE category=?" + (" AND ts_ms < ?" if before_ms is not None else "") + " ORDER BY ts_ms DESC, id DESC LIMIT 1"
        args = (category, int(before_ms)) if before_ms is not None else (category,)
        with self._lock:
            r = self._conn.execute(q, args).fetchone()
        return dict(r) if r else None

    # ---- futures samples (for derived OI change / funding mean) ----
    def add_futures_sample(self, ts_ms: int, funding_rate: float | None, open_interest_usd: float | None) -> None:
        with self._lock:
            last = self._conn.execute("SELECT ts_ms FROM futures_samples ORDER BY ts_ms DESC LIMIT 1").fetchone()
            if last and int(ts_ms) - int(last["ts_ms"]) < 60_000:
                return  # at most one sample per minute
            self._conn.execute("INSERT INTO futures_samples (ts_ms, funding_rate, open_interest_usd) VALUES (?,?,?)",
                               (int(ts_ms), funding_rate, open_interest_usd))
            self._conn.execute("DELETE FROM futures_samples WHERE ts_ms < ?", (int(ts_ms) - 8 * 86_400_000,))
            self._conn.commit()

    def futures_sample_at_or_before(self, ts_ms: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM futures_samples WHERE ts_ms <= ? ORDER BY ts_ms DESC LIMIT 1", (int(ts_ms),)).fetchone()
        return dict(r) if r else None

    def oldest_futures_sample(self) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM futures_samples ORDER BY ts_ms ASC LIMIT 1").fetchone()
        return dict(r) if r else None

    def futures_samples_since(self, ts_ms: int) -> list[dict]:
        with self._lock:
            return _rows(self._conn.execute("SELECT * FROM futures_samples WHERE ts_ms >= ? ORDER BY ts_ms ASC", (int(ts_ms),)))

    # ---- BTC dominance samples (roadmap item 10): one every ten minutes at most, a month kept ----
    def add_dominance_sample(self, ts_ms: int, btc_pct: float | None, total_mcap_usd: float | None) -> None:
        with self._lock:
            last = self._conn.execute("SELECT ts_ms FROM dominance_samples ORDER BY ts_ms DESC LIMIT 1").fetchone()
            if last and int(ts_ms) - int(last["ts_ms"]) < 600_000:
                return
            self._conn.execute("INSERT INTO dominance_samples (ts_ms, btc_pct, total_mcap_usd) VALUES (?,?,?)",
                               (int(ts_ms), btc_pct, total_mcap_usd))
            self._conn.execute("DELETE FROM dominance_samples WHERE ts_ms < ?", (int(ts_ms) - 31 * 86_400_000,))
            self._conn.commit()

    def dominance_sample_at_or_before(self, ts_ms: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM dominance_samples WHERE ts_ms <= ? ORDER BY ts_ms DESC LIMIT 1",
                                   (int(ts_ms),)).fetchone()
        return dict(r) if r else None

    def oldest_dominance_sample(self) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM dominance_samples ORDER BY ts_ms ASC LIMIT 1").fetchone()
        return dict(r) if r else None

    # ---- war rooms: one anchored summary per category per window, insert-once, never updated ----
    def put_live_anchor(self, window_open_ms: int, window_close_ms: int, published_ms: int, bias: str,
                        margin: float | None, confidence: float | None, trap: str | None, price: float | None,
                        payload: dict, category: str = "live") -> bool:
        """Publish the anchor for a window. Returns False when one already exists: the client's rule
        that a summary must never be overwritten mid-candle is enforced here, not in the caller."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO recon_anchors (category, window_open_ms, window_close_ms, published_ms, bias, "
                "margin, confidence, trap, price, payload) VALUES (?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(category, window_open_ms) DO NOTHING",
                (category, window_open_ms, window_close_ms, published_ms, bias, margin, confidence, trap,
                 price, json.dumps(payload)))
            self._conn.commit()
        return cur.rowcount > 0

    def get_live_anchor(self, window_open_ms: int | None = None, category: str = "live") -> dict | None:
        sql = "SELECT * FROM recon_anchors WHERE category=? "
        args: tuple = (category,)
        if window_open_ms is None:
            sql += "ORDER BY window_open_ms DESC LIMIT 1"
        else:
            sql += "AND window_open_ms=?"
            args = (category, window_open_ms)
        with self._lock:
            r = self._conn.execute(sql, args).fetchone()
        if not r:
            return None
        d = dict(r)
        d["payload"] = json.loads(d["payload"])
        return d

    def live_anchors(self, limit: int = 20, category: str = "live") -> list[dict]:
        with self._lock:
            return _rows(self._conn.execute(
                "SELECT category, window_open_ms, window_close_ms, published_ms, bias, margin, confidence, "
                "trap, price FROM recon_anchors WHERE category=? ORDER BY window_open_ms DESC LIMIT ?",
                (category, limit)))

    def add_side_note(self, window_open_ms: int, ts_ms: int, kind: str, dedup_key: str, headline: str,
                      detail: str | None = None, price: float | None = None, category: str = "live") -> bool:
        """Append-only. Returns False when the same change was already noted in this window."""
        with self._lock:
            seen = self._conn.execute(
                "SELECT 1 FROM recon_side_notes WHERE category=? AND window_open_ms=? AND dedup_key=?",
                (category, window_open_ms, dedup_key)).fetchone()
            if seen:
                return False
            self._conn.execute(
                "INSERT INTO recon_side_notes (category, window_open_ms, ts_ms, kind, dedup_key, headline, "
                "detail, price) VALUES (?,?,?,?,?,?,?,?)",
                (category, window_open_ms, ts_ms, kind, dedup_key, headline, detail, price))
            self._conn.commit()
        return True

    def side_notes(self, window_open_ms: int, category: str = "live") -> list[dict]:
        with self._lock:
            return _rows(self._conn.execute(
                "SELECT * FROM recon_side_notes WHERE category=? AND window_open_ms=? ORDER BY ts_ms, id",
                (category, window_open_ms)))

    # ---- war-room accuracy: each closed window scored once against the price at its close ----
    def put_recon_score(self, category: str, window_open_ms: int, scored_ms: int, open_price: float,
                        close_price: float, move_pct: float, realised: str, bias: str, direction_hit: bool,
                        trap: str | None, trap_hit: bool | None, bull_brier: float | None,
                        bear_brier: float | None) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO recon_scores (category, window_open_ms, scored_ms, open_price, close_price, move_pct, "
                "realised, bias, direction_hit, trap, trap_hit, bull_brier, bear_brier) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(category, window_open_ms) DO NOTHING",
                (category, window_open_ms, scored_ms, open_price, close_price, move_pct, realised, bias,
                 int(direction_hit), trap, None if trap_hit is None else int(trap_hit), bull_brier, bear_brier))
            self._conn.commit()
        return cur.rowcount > 0

    def recon_scores(self, category: str = "live", limit: int = 50) -> list[dict]:
        with self._lock:
            return _rows(self._conn.execute(
                "SELECT * FROM recon_scores WHERE category=? ORDER BY window_open_ms DESC LIMIT ?",
                (category, limit)))

    def anchors_due(self, now_ms: int, category: str = "live") -> list[dict]:
        """Pinned anchors whose candle has closed and which have not been scored yet."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT a.* FROM recon_anchors a LEFT JOIN recon_scores s "
                "ON s.category = a.category AND s.window_open_ms = a.window_open_ms "
                "WHERE a.category=? AND a.window_close_ms <= ? AND s.window_open_ms IS NULL "
                "ORDER BY a.window_open_ms", (category, now_ms)))
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    def scored_windows(self, category: str = "live", limit: int = 50) -> list[dict]:
        """Scores joined with the anchor they graded, newest first."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT s.*, a.payload FROM recon_scores s JOIN recon_anchors a "
                "ON a.category = s.category AND a.window_open_ms = s.window_open_ms "
                "WHERE s.category=? ORDER BY s.window_open_ms DESC LIMIT ?", (category, limit)))
        for r in rows:
            r["payload"] = json.loads(r["payload"])
        return rows

    # ---- TRAP desk: a declared trap is anchored until price settles it ----
    def put_trap(self, category: str, side: str, timeframe: str, level: float, invalidation: float,
                 plays_out: float, declared_ms: int, score: float | None, head_call: str,
                 evidence: list[str], notes: list[str] | None = None, detail: dict | None = None) -> int:
        """Declare a trap, or return the id of the live one it repeats.

        A trap is a market event, not a desk's opinion of one: the same 4h raid is the same raid whether
        the Live or the Weekly desk found it, so identity is side, timeframe and level. `category` records
        which desk declared it, for provenance, and does not take part in the match.

        The level is matched on the trap's own scale rather than to the cent. `invalidation` sits half an
        ATR from `level`, so that distance *is* the volatility of this timeframe; half of it - a quarter
        ATR - absorbs the drift in a recomputed level while keeping genuinely separate levels apart. This
        matters on real data: a value-area edge moved $14.79 across five consecutive 1h refreshes, 1,476
        times the one-cent window this used to allow, so one raid anchored twice.

        The read and the insert share one IMMEDIATE transaction, because the lock above is per-Store and
        two Store objects on the same file would otherwise both pass the read and both insert."""
        tolerance = max(abs(invalidation - level) / 2.0, 0.01)
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                existing = self._conn.execute(
                    "SELECT id FROM traps WHERE status='active' AND side=? AND timeframe=? "
                    "AND abs(level - ?) <= ?", (side, timeframe, level, tolerance)).fetchone()
                if existing:
                    self._conn.commit()
                    return int(existing["id"])
                cur = self._conn.execute(
                    "INSERT INTO traps (category, side, timeframe, level, invalidation, plays_out, "
                    "declared_ms, score, head_call, evidence, notes, status, detail) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,'active',?)",
                    (category, side, timeframe, level, invalidation, plays_out, declared_ms, score,
                     head_call, json.dumps(evidence), json.dumps(notes or []),
                     json.dumps(detail) if detail else None))
                self._conn.commit()
                return int(cur.lastrowid)
            except BaseException:
                self._conn.rollback()
                raise

    def traps(self, category: str | None = None, status: str | None = None, limit: int = 100,
              timeframes: tuple[str, ...] | list[str] | None = None) -> list[dict]:
        """Traps, newest first. `timeframes` is how a desk asks for the traps it can actually see: a 4h
        trap belongs on every desk that reads the 4h, not only on the one that happened to declare it."""
        sql = "SELECT * FROM traps"
        where, args = [], []
        if category:
            where.append("category=?")
            args.append(category)
        if timeframes:
            where.append("timeframe IN (%s)" % ",".join("?" * len(timeframes)))
            args.extend(timeframes)
        if status:
            where.append("status=?")
            args.append(status)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY declared_ms DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return _rows(self._conn.execute(sql, tuple(args)))

    def resolve_trap(self, trap_id: int, status: str, price: float, now_ms: int) -> bool:
        """Settle a trap once. Returns False if it was already settled, so a refresh cannot double-report."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE traps SET status=?, resolved_price=?, resolved_ms=? WHERE id=? AND status='active'",
                (status, price, now_ms, trap_id))
            self._conn.commit()
        return cur.rowcount > 0


    # ---------- active trades (spec sections 3 and 4) ----------
    def open_trade(self, *, opened_ms: int, asset: str, side: str, entry: float, stop: float,
                   given_stop: float | None, stop_verdict: str, category: str, plan: dict) -> int:
        """Pin a trade. The plan is written once here and never rewritten, so Refresh cannot quietly
        change the thesis a trader is holding against."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO trades (opened_ms, asset, side, entry, stop, given_stop, stop_verdict, "
                "category, plan, status) VALUES (?,?,?,?,?,?,?,?,?,'open')",
                (opened_ms, asset, side, float(entry), float(stop),
                 None if given_stop is None else float(given_stop), stop_verdict, category,
                 # default=str, as set_anchor already does: a value the plan picked up from numpy or
                 # datetime should not be able to make opening a trade fail
                 json.dumps(plan, default=str)))
            self._conn.commit()
            return int(cur.lastrowid)

    def trades(self, status: str | None = "open", limit: int = 20) -> list[dict]:
        sql = "SELECT * FROM trades"
        args: list = []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY opened_ms DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = _rows(self._conn.execute(sql, tuple(args)))
        for r in rows:
            r["plan"] = json.loads(r["plan"]) if r.get("plan") else {}
        return rows

    def trade(self, trade_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM trades WHERE id=?", (trade_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["plan"] = json.loads(d["plan"]) if d.get("plan") else {}
        return d

    def touch_trade(self, trade_id: int, now_ms: int) -> None:
        """Record a Refresh. The plan is untouched; only the fact that it was looked at is stored."""
        with self._lock:
            self._conn.execute("UPDATE trades SET refreshed_ms=? WHERE id=?", (now_ms, trade_id))
            self._conn.commit()

    def close_trade(self, trade_id: int, reason: str, price: float | None, now_ms: int) -> bool:
        """The KILL button, and anything else that ends tracking. Once only, so a rerun cannot re-close
        a trade and overwrite why it ended."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE trades SET status='closed', closed_reason=?, closed_price=?, closed_ms=? "
                "WHERE id=? AND status='open'", (reason, price, now_ms, trade_id))
            self._conn.commit()
        return cur.rowcount > 0

    def rejudge_trade(self, old_id: int, *, opened_ms: int, asset: str, side: str, entry: float,
                      stop: float, given_stop: float | None, stop_verdict: str, category: str,
                      plan: dict) -> int:
        """Replace a pinned trade's plan: open its successor and close it, in one transaction.

        As two separate calls, a failure between them left two rows with status 'open' for one real
        position - two pinned cards, two alert streams, and the stop alerted twice. Either both happen
        or neither does. Returns the new trade id, and raises if the old trade was not open."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                cur = self._conn.execute(
                    "INSERT INTO trades (opened_ms, asset, side, entry, stop, given_stop, stop_verdict, "
                    "category, plan, status) VALUES (?,?,?,?,?,?,?,?,?,'open')",
                    (opened_ms, asset, side, float(entry), float(stop),
                     None if given_stop is None else float(given_stop), stop_verdict, category,
                     json.dumps(plan, default=str)))
                new_id = int(cur.lastrowid)
                closed = self._conn.execute(
                    "UPDATE trades SET status='closed', closed_reason=?, closed_price=?, closed_ms=? "
                    "WHERE id=? AND status='open'",
                    (f"re-judged as #{new_id}", None, opened_ms, old_id))
                if closed.rowcount == 0:
                    raise ValueError(f"trade #{old_id} was not open, so it was not replaced")
                self._conn.commit()
                return new_id
            except BaseException:
                self._conn.rollback()
                raise

    def add_trade_event(self, trade_id: int, ts_ms: int, kind: str, dedup_key: str, headline: str,
                        price: float | None) -> int | None:
        """Log something that happened to a trade, once. Returns the row id, or None if already logged.

        The unique index is what makes an alert fire once rather than on every refresh: the same target
        being hit is the same event however many times the page reloads."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO trade_events (trade_id, ts_ms, kind, dedup_key, headline, price) "
                "VALUES (?,?,?,?,?,?)", (trade_id, ts_ms, kind, dedup_key, headline, price))
            self._conn.commit()
            return int(cur.lastrowid) if cur.rowcount else None

    def trade_events(self, trade_id: int | None = None, unnotified_only: bool = False,
                     limit: int = 100) -> list[dict]:
        sql = "SELECT * FROM trade_events"
        where, args = [], []
        if trade_id is not None:
            where.append("trade_id=?")
            args.append(trade_id)
        if unnotified_only:
            where.append("notified=0")
        if where:
            sql += " WHERE " + " AND ".join(where)
        # Pending events oldest-first, everything else newest-first. Newest-first with a limit meant a
        # backlog larger than the limit permanently hid the OLDEST unsent alerts - a stop among them -
        # and oldest-first is also the order they should be delivered in. The id breaks ties, because a
        # whole pass of events is written with the same ts_ms.
        sql += (" ORDER BY ts_ms ASC, id ASC LIMIT ?" if unnotified_only
                else " ORDER BY ts_ms DESC, id DESC LIMIT ?")
        args.append(limit)
        with self._lock:
            return _rows(self._conn.execute(sql, tuple(args)))

    # ---- market alerts (cascade changes, TRAP calls) ----
    def swap_cascade_state(self, category: str, state: str, ts_ms: int) -> str | None:
        """Record a desk's cascade state and return the one it replaces (None the first time)."""
        with self._lock:
            row = self._conn.execute("SELECT state FROM cascade_states WHERE category=?", (category,)).fetchone()
            self._conn.execute(
                "INSERT INTO cascade_states (category, state, ts_ms) VALUES (?,?,?) "
                "ON CONFLICT(category) DO UPDATE SET state=excluded.state, ts_ms=excluded.ts_ms",
                (category, state, ts_ms))
            self._conn.commit()
        return row["state"] if row else None

    def track_cascade(self, category: str, state: str, now_ms: int) -> dict:
        """Record a desk's cascade state and say how long it has held and what it replaced.

        Returns {state, since_ms, prior_state, first}: `since_ms` moves only when the state changes, so a
        state read on every refresh keeps the time it began - which is what lets an alert wait until a
        change has held, instead of firing on a half-built candle that flips back four minutes later."""
        with self._lock:
            row = self._conn.execute("SELECT state, since_ms, prior_state FROM cascade_states WHERE category=?",
                                     (category,)).fetchone()
            if row is None:
                since, prior, first = now_ms, None, True
            elif row["state"] != state:
                since, prior, first = now_ms, row["state"], False
            else:
                since, prior, first = (row["since_ms"] or now_ms), row["prior_state"], False
                if row["since_ms"]:
                    # unchanged: nothing to write. Rewriting ts_ms for four desks every pass was a quarter
                    # of the replica pages Turso synced back each minute (sync budget, 9 Nov).
                    return {"state": state, "since_ms": int(since), "prior_state": prior, "first": first}
            self._conn.execute(
                "INSERT INTO cascade_states (category, state, ts_ms, since_ms, prior_state) VALUES (?,?,?,?,?) "
                "ON CONFLICT(category) DO UPDATE SET state=excluded.state, ts_ms=excluded.ts_ms, "
                "since_ms=excluded.since_ms, prior_state=excluded.prior_state",
                (category, state, now_ms, since, prior))
            self._conn.commit()
        return {"state": state, "since_ms": int(since), "prior_state": prior, "first": first}

    def add_market_alert(self, ts_ms: int, kind: str, dedup_key: str, headline: str,
                         price: float | None = None) -> int | None:
        """Log a market alert once; the unique key makes a refresh a no-op. Returns the id or None."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO market_alerts (ts_ms, kind, dedup_key, headline, price) VALUES (?,?,?,?,?)",
                (ts_ms, kind, dedup_key, headline, price))
            self._conn.commit()
            return int(cur.lastrowid) if cur.rowcount else None

    def market_alerts(self, unnotified_only: bool = False, limit: int = 100) -> list[dict]:
        """Oldest first, so a backlog goes out in the order it happened."""
        sql = "SELECT * FROM market_alerts" + (" WHERE notified=0" if unnotified_only else "") + \
              " ORDER BY ts_ms, id LIMIT ?"
        with self._lock:
            return _rows(self._conn.execute(sql, (limit,)))

    # ---- the order-book report (core.book_metrics), written by the worker, read by the dashboard ----
    BOOK_REPORTS_KEPT = 48

    def put_book_report(self, ts_ms: int, payload: dict) -> None:
        """Keep the latest scoop/sweep report, and the last BOOK_REPORTS_KEPT before it."""
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO book_reports (ts_ms, payload) VALUES (?, ?)",
                               (int(ts_ms), json.dumps(payload)))
            self._conn.execute("DELETE FROM book_reports WHERE ts_ms NOT IN (SELECT ts_ms FROM book_reports "
                               "ORDER BY ts_ms DESC LIMIT ?)", (self.BOOK_REPORTS_KEPT,))
            self._conn.commit()

    def book_report(self) -> dict | None:
        """The latest report, with its `ts_ms`; None before the worker has written one."""
        with self._lock:
            r = self._conn.execute("SELECT ts_ms, payload FROM book_reports ORDER BY ts_ms DESC LIMIT 1").fetchone()
        return {**json.loads(r["payload"]), "ts_ms": int(r["ts_ms"])} if r else None

    def market_alerts_recent(self, limit: int = 20) -> list[dict]:
        """The newest alerts first, whether or not they were sent (the MCP server's recent_alerts)."""
        with self._lock:
            return _rows(self._conn.execute("SELECT * FROM market_alerts ORDER BY ts_ms DESC, id DESC LIMIT ?",
                                            (int(limit),)))

    def market_alerts_keyed(self, prefix: str, limit: int = 20) -> list[dict]:
        """The alerts whose key starts with `prefix`, newest first (one Quant Forecast day's, say). A key
        range on the dedup_key index: substr() scanned the whole table, four times a pass (23 Nov)."""
        with self._lock:
            return _rows(self._conn.execute(
                "SELECT * FROM market_alerts WHERE dedup_key >= ? AND dedup_key < ? ORDER BY ts_ms DESC, id DESC LIMIT ?",
                (prefix, prefix + "\U0010ffff", limit)))

    # notified: 0 waiting, 2 claimed by a page that is sending it now, 1 delivered.
    CLAIM_TIMEOUT_MS = 10 * 60_000

    def claim_market_alerts(self, now_ms: int, limit: int = 100) -> list[dict]:
        """Take the waiting alerts for this page to send, oldest first, in one locked step.

        Two pages open at once used to read the same waiting alerts before either marked them sent, so
        both posted them - the doubled Discord messages of 20 Oct. A claim is taken under the lock, so the
        second page finds nothing to send. A claim older than CLAIM_TIMEOUT_MS (the page died mid-send) is
        released for the next pass.

        The claim is ONE statement that returns exactly the rows it flipped. The lock only covers this
        process; with the dashboard and the 24/7 worker sharing Turso, a read-then-mark claim let both
        read the same waiting alerts from their own copies. UPDATE ... RETURNING runs on the database
        itself, so a second claimer gets nothing (measured on Turso 27 Oct: a stale replica claimed 0 of
        the 5 rows the first had taken)."""
        with self._lock:
            self._conn.execute("UPDATE market_alerts SET notified=0 WHERE notified=2 AND claimed_ms < ?",
                               (int(now_ms) - self.CLAIM_TIMEOUT_MS,))
            rows = _rows(self._conn.execute(
                "UPDATE market_alerts SET notified=2, claimed_ms=? WHERE notified=0 AND id IN "
                "(SELECT id FROM market_alerts WHERE notified=0 ORDER BY ts_ms, id LIMIT ?) RETURNING *",
                (int(now_ms), int(limit))))
            self._conn.commit()
        return sorted(rows, key=lambda r: (r["ts_ms"], r["id"]))

    def claim_trade_events(self, trade_id: int, now_ms: int, limit: int = 500) -> list[dict]:
        """The same one-statement claim for a pinned trade's waiting alerts (a stop, a target). Reading
        the pending events and marking them after the send let two senders both post a stop."""
        with self._lock:
            self._conn.execute("UPDATE trade_events SET notified=0 WHERE notified=2 AND claimed_ms < ?",
                               (int(now_ms) - self.CLAIM_TIMEOUT_MS,))
            rows = _rows(self._conn.execute(
                "UPDATE trade_events SET notified=2, claimed_ms=? WHERE notified=0 AND trade_id=? AND id IN "
                "(SELECT id FROM trade_events WHERE notified=0 AND trade_id=? ORDER BY ts_ms, id LIMIT ?) "
                "RETURNING *", (int(now_ms), int(trade_id), int(trade_id), int(limit))))
            self._conn.commit()
        return sorted(rows, key=lambda r: (r["ts_ms"], r["id"]))

    def release_trade_events(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock:
            self._conn.execute("UPDATE trade_events SET notified=0 WHERE notified=2 AND id IN (%s)"
                               % ",".join("?" * len(ids)), tuple(ids))
            self._conn.commit()

    SIGNAL_KEEP_MS = 7 * 86_400_000

    def prune(self, now_ms: int) -> dict:
        """Drop what nothing reads any more: signals older than a week (last_signal reads newest-first only;
        79,000 of 81,000 rows were older than a week on 23 Nov, a third of the file every full replica pull
        paid for). Returns the rows removed per table."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM signals WHERE ts_ms < ?", (int(now_ms) - self.SIGNAL_KEEP_MS,))
            n = cur.rowcount
            self._conn.commit()
        return {"signals": int(n if n is not None and n >= 0 else 0)}

    def sync(self, min_gap_s: float = 0.0) -> None:
        """Pull what the other process wrote (the worker, or the dashboard). A no-op on a local file.

        `min_gap_s` skips the pull when the last one is more recent than that. Turso meters every page an
        embedded replica pulls (3 GB a month on the free plan, 9 Nov); a dashboard that re-runs on every
        click would pull the same pages several times a minute. The worker passes no gap."""
        if self.backend != "turso" or self.direct:
            return
        with self._lock:
            now = time.monotonic()
            if min_gap_s and self._last_sync is not None and now - self._last_sync < min_gap_s:
                return
            self._conn.sync()
            self._last_sync = now

    def release_market_alerts(self, ids: list[int]) -> None:
        """Hand back what a channel refused, so the next pass tries it again."""
        if not ids:
            return
        with self._lock:
            self._conn.execute("UPDATE market_alerts SET notified=0 WHERE notified=2 AND id IN (%s)"
                               % ",".join("?" * len(ids)), tuple(ids))
            self._conn.commit()

    def set_market_alert_headline(self, alert_id: int, headline: str, notified: int | None = None) -> bool:
        """Rewrite one alert's text: a scheduled agent run claims its row first and writes the result into it
        when the run has finished (core.scheduled_runs). `notified` also sets the send state: 0 puts a row
        marked sent back in the queue (a run that failed after its claim announces that), 1 keeps it out."""
        with self._lock:
            if notified is None:
                cur = self._conn.execute("UPDATE market_alerts SET headline=? WHERE id=?", (headline, int(alert_id)))
            else:
                cur = self._conn.execute("UPDATE market_alerts SET headline=?, notified=? WHERE id=?",
                                         (headline, int(notified), int(alert_id)))
            self._conn.commit()
            return cur.rowcount == 1

    def mark_market_notified(self, ids: list[int]) -> int:
        if not ids:
            return 0
        with self._lock:
            cur = self._conn.execute("UPDATE market_alerts SET notified=1 WHERE notified IN (0, 2) AND id IN (%s)"
                                     % ",".join("?" * len(ids)), tuple(ids))
            self._conn.commit()
        return cur.rowcount

    def mark_notified(self, event_ids: list[int]) -> int:
        """Whatever the dispatcher actually delivered. Nothing is marked until a channel confirms it."""
        if not event_ids:
            return 0
        with self._lock:
            cur = self._conn.execute(
                "UPDATE trade_events SET notified=1 WHERE notified IN (0, 2) AND id IN (%s)"
                % ",".join("?" * len(event_ids)), tuple(event_ids))
            self._conn.commit()
        return cur.rowcount

    # ---- Quant Forecast plans: one row per plan, version 0 the morning plan, each re-forecast the next ----
    @staticmethod
    def _qf_row(r: dict) -> dict:
        out = dict(r)
        out["payload"] = json.loads(out["payload"]) if out.get("payload") else {}
        out["outcome"] = json.loads(out["outcome"]) if out.get("outcome") else None
        return out

    def put_qf_week(self, plan: dict) -> bool:
        """The week's master plan, once: the first writer's stands for the week."""
        with self._lock:
            cur = self._conn.execute("INSERT OR IGNORE INTO qf_weeks (week_ms, created_ms, payload) VALUES (?,?,?)",
                                     (int(plan["week_ms"]), int(plan["created_ms"]), json.dumps(plan)))
            self._conn.commit()
            return cur.rowcount == 1

    def qf_week(self, week_ms: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM qf_weeks WHERE week_ms=?", (int(week_ms),)).fetchone()
        if not r:
            return None
        out = dict(r)
        out["payload"] = json.loads(out["payload"])
        return out

    def put_qf_plan(self, plan: dict) -> int | None:
        """Insert a plan once per (day, version). Returns its id, or None when another process has
        already written that version - the caller then reads theirs instead of sending a second one."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "INSERT OR IGNORE INTO qf_plans (day_ms, version, created_ms, end_ms, regime, payload) "
                "VALUES (?,?,?,?,?,?) RETURNING id",
                (int(plan["day_ms"]), int(plan["version"]), int(plan["created_ms"]), int(plan["end_ms"]),
                 str(plan["regime"]), json.dumps(plan))))
            self._conn.commit()
        return int(rows[0]["id"]) if rows else None

    def set_qf_payload(self, plan_id: int, plan: dict) -> None:
        """Rewrite a plan's payload (the AI's write-up is added after the row exists, so a second process
        finds the row and does not build or write the plan again)."""
        with self._lock:
            self._conn.execute("UPDATE qf_plans SET payload=? WHERE id=?", (json.dumps(plan), int(plan_id)))
            self._conn.commit()

    def qf_plans(self, day_ms: int | None = None, limit: int = 60) -> list[dict]:
        """One day's plans in version order, or the latest plans across days, newest first."""
        with self._lock:
            if day_ms is not None:
                rows = _rows(self._conn.execute("SELECT * FROM qf_plans WHERE day_ms=? ORDER BY version",
                                                (int(day_ms),)))
            else:
                rows = _rows(self._conn.execute("SELECT * FROM qf_plans ORDER BY day_ms DESC, version DESC LIMIT ?",
                                                (int(limit),)))
        return [self._qf_row(r) for r in rows]

    def close_qf_plan(self, plan_id: int, status: str, reason: str, now_ms: int) -> bool:
        """Mark an active plan invalidated, in one statement: True for the one process that flipped it."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "UPDATE qf_plans SET status=?, closed_ms=?, closed_reason=? WHERE id=? AND status='active' "
                "RETURNING id", (status, int(now_ms), reason, int(plan_id))))
            self._conn.commit()
        return bool(rows)

    def put_qf_horizon_forecast(self, horizon: str, window_open_ms: int, window_close_ms: int,
                                created_ms: int, payload: dict) -> int | None:
        """Persist once per horizon window; no automatic replacement/spam."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "INSERT OR IGNORE INTO qf_horizon_forecasts "
                "(horizon, window_open_ms, window_close_ms, created_ms, payload) "
                "VALUES (?,?,?,?,?) RETURNING id",
                (str(horizon), int(window_open_ms), int(window_close_ms), int(created_ms), _qf_json(payload))))
            self._conn.commit()
        return int(rows[0]["id"]) if rows else None

    def put_qf_horizon_plan(self, horizon: str, window_open_ms: int, window_close_ms: int,
                            created_ms: int, version: int, payload: dict,
                            status: str = "ON-TRACK") -> int | None:
        """Insert one immutable anchored plan version for a horizon window."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "INSERT OR IGNORE INTO qf_horizon_plans "
                "(horizon, window_open_ms, window_close_ms, created_ms, version, status, payload) "
                "VALUES (?,?,?,?,?,?,?) RETURNING id",
                (str(horizon), int(window_open_ms), int(window_close_ms), int(created_ms),
                 int(version), str(status), _qf_json(payload))))
            self._conn.commit()
        return int(rows[0]["id"]) if rows else None

    def qf_horizon_plan(self, horizon: str, window_open_ms: int) -> dict | None:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_horizon_plans WHERE horizon=? AND window_open_ms=? "
                "ORDER BY version DESC LIMIT 1", (str(horizon), int(window_open_ms))))
        if not rows:
            return None
        row = dict(rows[0])
        row["payload"] = json.loads(row["payload"]) if row.get("payload") else {}
        row["outcome"] = json.loads(row["outcome"]) if row.get("outcome") else None
        return row

    def qf_horizon_plans(self, horizon: str | None = None, limit: int = 100) -> list[dict]:
        with self._lock:
            if horizon:
                rows = _rows(self._conn.execute(
                    "SELECT * FROM qf_horizon_plans WHERE horizon=? "
                    "ORDER BY window_open_ms DESC, version DESC LIMIT ?", (str(horizon), int(limit))))
            else:
                rows = _rows(self._conn.execute(
                    "SELECT * FROM qf_horizon_plans "
                    "ORDER BY window_open_ms DESC, horizon, version DESC LIMIT ?", (int(limit),)))
        for row in rows:
            row["payload"] = json.loads(row["payload"]) if row.get("payload") else {}
            row["outcome"] = json.loads(row["outcome"]) if row.get("outcome") else None
        return rows

    def qf_horizon_plan_due(self, now_ms: int) -> list[dict]:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_horizon_plans WHERE window_close_ms<=? AND scored_ms IS NULL "
                "ORDER BY window_close_ms, horizon, version", (int(now_ms),)))
        for row in rows:
            row["payload"] = json.loads(row["payload"]) if row.get("payload") else {}
            row["outcome"] = json.loads(row["outcome"]) if row.get("outcome") else None
        return rows

    def update_qf_horizon_plan(self, plan_id: int, status: str, now_ms: int,
                               outcome: dict | None = None, score: bool = False,
                               target_hit_ms: int | None = None) -> bool:
        with self._lock:
            encoded_outcome = None
            if outcome is not None:
                existing_rows = _rows(self._conn.execute(
                    "SELECT outcome FROM qf_horizon_plans WHERE id=?", (int(plan_id),)))
                existing_outcome = (
                    json.loads(existing_rows[0]["outcome"])
                    if existing_rows and existing_rows[0].get("outcome") else {})
                if not isinstance(existing_outcome, dict):
                    existing_outcome = {}
                merged_outcome = {**existing_outcome, **outcome}
                for key in ("scenario_b_activated_ms", "scenario_a_breach_ms"):
                    if (existing_outcome.get(key) is not None
                            and outcome.get(key) is None):
                        merged_outcome[key] = existing_outcome[key]
                encoded_outcome = _qf_json(merged_outcome)
            rows = _rows(self._conn.execute(
                "UPDATE qf_horizon_plans SET status=CASE "
                "WHEN (target_hit_ms IS NOT NULL OR status='TARGET HIT') AND ?='ON-TRACK' "
                "THEN status ELSE ? END, "
                "target_hit_ms=COALESCE(target_hit_ms, ?), "
                "outcome=COALESCE(?, outcome), scored_ms=CASE WHEN ? THEN ? ELSE scored_ms END "
                "WHERE id=? RETURNING id",
                (str(status), str(status), int(target_hit_ms) if target_hit_ms is not None else None,
                 encoded_outcome,
                 int(score), int(now_ms), int(plan_id))))
            self._conn.commit()
        return bool(rows)

    def put_qf_selfaudit(self, source: str, horizon: str, window_open_ms: int,
                         version: int, created_ms: int, outcome: dict, lesson: str) -> bool:
        with self._lock:
            rows = _rows(self._conn.execute(
                "INSERT OR IGNORE INTO qf_selfaudit "
                "(source, horizon, window_open_ms, version, created_ms, outcome, lesson) "
                "VALUES (?,?,?,?,?,?,?) RETURNING id",
                (str(source), str(horizon), int(window_open_ms), int(version), int(created_ms),
                 _qf_json(outcome), str(lesson))))
            self._conn.commit()
        return bool(rows)

    def qf_selfaudit_exists(self, source: str, horizon: str,
                            window_open_ms: int, version: int) -> bool:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT 1 FROM qf_selfaudit WHERE source=? AND horizon=? "
                "AND window_open_ms=? AND version=? LIMIT 1",
                (str(source), str(horizon), int(window_open_ms), int(version))))
        return bool(rows)

    def qf_selfaudits(self, horizon: str | None = None, limit: int = 100) -> list[dict]:
        query = "SELECT * FROM qf_selfaudit"
        args: tuple = ()
        if horizon is not None:
            query += " WHERE horizon=?"
            args = (str(horizon),)
        query += " ORDER BY window_open_ms DESC, version DESC LIMIT ?"
        args += (int(limit),)
        with self._lock:
            rows = _rows(self._conn.execute(query, args))
        for row in rows:
            row["outcome"] = json.loads(row["outcome"]) if row.get("outcome") else {}
        return rows

    def qf_calibration_state(self, horizon: str) -> dict | None:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_calibration_state WHERE horizon=?", (str(horizon),)))
        if not rows:
            return None
        row = dict(rows[0])
        row["factor_multipliers"] = (
            json.loads(row["factor_multipliers"]) if row.get("factor_multipliers") else {})
        return row

    def put_qf_calibration_state(self, horizon: str, factor_multipliers: dict,
                                 sigma_multiplier: float, drift_bias_adjustment: float,
                                 updated_ms: int, rectification_summary: str,
                                 velocity_elasticity: float = 1.0) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO qf_calibration_state "
                "(horizon, factor_multipliers, sigma_multiplier, drift_bias_adjustment, "
                "velocity_elasticity, updated_ms, rectification_summary) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(horizon) DO UPDATE SET "
                "factor_multipliers=excluded.factor_multipliers, "
                "sigma_multiplier=excluded.sigma_multiplier, "
                "drift_bias_adjustment=excluded.drift_bias_adjustment, "
                "velocity_elasticity=excluded.velocity_elasticity, "
                "updated_ms=excluded.updated_ms, "
                "rectification_summary=excluded.rectification_summary",
                (str(horizon), _qf_json(factor_multipliers), float(sigma_multiplier),
                 float(drift_bias_adjustment), float(velocity_elasticity),
                 int(updated_ms), str(rectification_summary)))
            self._conn.commit()

    def put_qf_daily_decision(self, window_open_ms: int, window_close_ms: int,
                              created_ms: int, payload: dict) -> bool:
        active = payload.get("active_levels") or {}
        invalidation = active.get("invalidation") or {}
        invalidation_price = next(
            (float(value) for value in invalidation.values() if value is not None), None)
        with self._lock:
            rows = _rows(self._conn.execute(
                "INSERT OR IGNORE INTO qf_daily_decisions "
                "(window_open_ms, window_close_ms, created_ms, predicted_direction, "
                "time_window, target_price, invalidation_price, confluences, payload) "
                "VALUES (?,?,?,?,?,?,?,?,?) RETURNING id",
                (int(window_open_ms), int(window_close_ms), int(created_ms),
                 str(payload.get("predicted_direction") or "range-bound"),
                 str(payload.get("time_window") or ""),
                 float(active["target_price"]) if active.get("target_price") is not None else None,
                 invalidation_price, _qf_json(payload.get("confluences") or []),
                 _qf_json(payload))))
            self._conn.commit()
        return bool(rows)

    def qf_daily_decision(self, window_open_ms: int) -> dict | None:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_daily_decisions WHERE window_open_ms=?",
                (int(window_open_ms),)))
        return self._decode_qf_daily_decision(rows[0]) if rows else None

    def qf_daily_decisions(self, limit: int = 100, scored_only: bool = False) -> list[dict]:
        query = "SELECT * FROM qf_daily_decisions"
        if scored_only:
            query += " WHERE scored_ms IS NOT NULL"
        query += " ORDER BY window_open_ms DESC LIMIT ?"
        with self._lock:
            rows = _rows(self._conn.execute(query, (int(limit),)))
        return [self._decode_qf_daily_decision(row) for row in rows]

    def qf_daily_decisions_due(self, now_ms: int) -> list[dict]:
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_daily_decisions WHERE status='OPEN' "
                "AND window_close_ms<=? AND scored_ms IS NULL "
                "ORDER BY window_close_ms", (int(now_ms),)))
        return [self._decode_qf_daily_decision(row) for row in rows]

    @staticmethod
    def _decode_qf_daily_decision(row: dict) -> dict:
        decoded = dict(row)
        for key in ("payload", "outcome", "confluences"):
            raw = decoded.get(key)
            decoded[key] = json.loads(raw) if raw else (None if key == "outcome" else {})
        return decoded

    def score_qf_daily_decision(self, decision_id: int, outcome: dict,
                                scored_ms: int) -> bool:
        with self._lock:
            rows = _rows(self._conn.execute(
                "UPDATE qf_daily_decisions SET status='GRADED', scored_ms=?, outcome=? "
                "WHERE id=? AND scored_ms IS NULL RETURNING id",
                (int(scored_ms), _qf_json(outcome), int(decision_id))))
            self._conn.commit()
        return bool(rows)

    def qf_horizon_forecasts(self, horizon: str | None = None, limit: int = 100) -> list[dict]:
        with self._lock:
            if horizon:
                rows = _rows(self._conn.execute(
                    "SELECT * FROM qf_horizon_forecasts WHERE horizon=? "
                    "ORDER BY window_open_ms DESC LIMIT ?", (str(horizon), int(limit))))
            else:
                rows = _rows(self._conn.execute(
                    "SELECT * FROM qf_horizon_forecasts "
                    "ORDER BY window_open_ms DESC, horizon LIMIT ?", (int(limit),)))
        out = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"]) if item.get("payload") else {}
            item["outcome"] = json.loads(item["outcome"]) if item.get("outcome") else None
            out.append(item)
        return out

    def score_qf_horizon_forecast(self, forecast_id: int, outcome: dict, now_ms: int) -> bool:
        with self._lock:
            rows = _rows(self._conn.execute(
                "UPDATE qf_horizon_forecasts SET outcome=?, scored_ms=? "
                "WHERE id=? AND scored_ms IS NULL RETURNING id",
                (_qf_json(outcome), int(now_ms), int(forecast_id))))
            self._conn.commit()
        return bool(rows)

    def qf_horizon_due(self, now_ms: int, horizon: str | None = None) -> list[dict]:
        where = "WHERE window_close_ms <= ? AND scored_ms IS NULL"
        args: list[Any] = [int(now_ms)]
        if horizon:
            where += " AND horizon=?"
            args.append(str(horizon))
        with self._lock:
            rows = _rows(self._conn.execute(
                f"SELECT * FROM qf_horizon_forecasts {where} "
                "ORDER BY window_close_ms", tuple(args)))
        out = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"]) if item.get("payload") else {}
            out.append(item)
        return out

    def qf_due(self, now_ms: int) -> list[dict]:
        """Plans whose window has ended and that have not been scored yet."""
        with self._lock:
            rows = _rows(self._conn.execute(
                "SELECT * FROM qf_plans WHERE scored_ms IS NULL AND end_ms <= ? ORDER BY day_ms, version",
                (int(now_ms),)))
        return [self._qf_row(r) for r in rows]

    def score_qf_plan(self, plan_id: int, outcome: dict, now_ms: int) -> bool:
        with self._lock:
            rows = _rows(self._conn.execute(
                "UPDATE qf_plans SET scored_ms=?, outcome=?, "
                "status=CASE WHEN status='active' THEN 'GRADED' ELSE status END "
                "WHERE id=? AND scored_ms IS NULL RETURNING id",
                (int(now_ms), json.dumps(outcome), int(plan_id))))
            self._conn.commit()
        return bool(rows)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
