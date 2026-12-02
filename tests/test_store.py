from types import SimpleNamespace as NS

from core import store as store_module
from core.store import Store, _TursoConnection


def test_turso_connection_reopens_and_retries_an_expired_stream(monkeypatch):
    class Cursor:
        description = [("answer",)]
        rowcount = 1
        lastrowid = None

        def fetchone(self):
            return (42,)

    class Connection:
        def __init__(self, fail=False):
            self.fail = fail
            self.closed = False
            self.calls = []

        def execute(self, sql, params):
            self.calls.append((sql, params))
            if self.fail:
                self.fail = False
                raise RuntimeError("HTTP 404: stream not found")
            return Cursor()

        def close(self):
            self.closed = True

    first, replacement = Connection(fail=True), Connection()
    opened = iter((first, replacement))
    connect_args = []

    def connect(*args, **kwargs):
        connect_args.append((args, kwargs))
        return next(opened)

    monkeypatch.setattr(store_module, "libsql", NS(connect=connect))
    connection = _TursoConnection(None, "libsql://db.test", "secret", direct=True)
    row = connection.execute("SELECT ?", (42,)).fetchone()

    assert row == {"answer": 42}
    assert first.closed
    assert first.calls == [("SELECT ?", (42,))]
    assert replacement.calls == [("SELECT ?", (42,))]
    assert connect_args == [
        (("libsql://db.test",), {"auth_token": "secret"}),
        (("libsql://db.test",), {"auth_token": "secret"}),
    ]


def test_a_replica_sync_can_be_throttled_but_never_on_the_worker():
    """Turso meters every page an embedded replica pulls (3 GB a month free, 9 Nov): a dashboard that re-runs on
    every click must not pull the same pages several times a minute; the worker's once-a-minute pull is unthrottled."""
    s = Store(":memory:")
    calls, real = [], s._conn
    s.backend, s._conn = "turso", NS(sync=lambda: calls.append(1))
    s.sync(min_gap_s=30)
    s.sync(min_gap_s=30)
    assert calls == [1], "a second pull inside the gap is skipped"
    s.sync()
    assert calls == [1, 1], "no gap given: always pulls"
    s.backend, s._conn = "sqlite", real
    s.sync(min_gap_s=30)
    assert calls == [1, 1], "a local file never syncs"
    s.close()


def test_anchor_round_trip_and_log(tmp_path):
    s = Store(tmp_path / "t.sqlite")
    assert s.get_anchor("live") is None
    s.set_anchor("live", {"direction": "BULLISH", "levels": [1.5, 2]}, since_ms=1000)
    a = s.get_anchor("live")
    assert a["payload"]["direction"] == "BULLISH" and a["since_ms"] == 1000
    s.set_anchor("live", {"direction": "BEARISH"}, since_ms=2000)
    assert s.get_anchor("live")["payload"]["direction"] == "BEARISH"
    s.log_anchor_change(2000, "live", "BULLISH", "BEARISH", 100.0, ["funding_flip", "oi_shift"])
    log = s.anchor_log()
    assert len(log) == 1 and log[0]["triggers"] == ["funding_flip", "oi_shift"] and log[0]["to_dir"] == "BEARISH"


def test_calls_due_and_scoring():
    s = Store(":memory:")
    cid = s.add_call(ts_ms=0, category="live", direction="BULLISH", confidence=0.6, price=100.0, sigma_pct=1.0, horizon_ms=60_000)
    assert s.due_calls(now_ms=59_999) == []
    due = s.due_calls(now_ms=60_000)
    assert len(due) == 1 and due[0]["id"] == cid
    s.score_call(cid, scored_ms=60_000, realised_pct=0.8, hit=True)
    assert s.due_calls(now_ms=100_000) == []
    scored = s.calls(scored_only=True)
    assert scored[0]["hit"] == 1 and scored[0]["realised_pct"] == 0.8


def test_reports_dedup_and_score():
    s = Store(":memory:")
    assert s.add_report("TIR-1", 0, "BULL_TRAP", 100.0, 1.2, "BEARISH") is True
    assert s.add_report("TIR-1", 5, "NO_TRAP", 101.0, 1.2, "BEARISH") is False
    row = s.reports()[0]
    assert row["classification"] == "BULL_TRAP" and row["hit_24h"] is None
    s.score_report(row["id"], "24h", -1.5, True)
    s.score_report(row["id"], "7d", 2.0, False)
    row = s.reports()[0]
    assert row["hit_24h"] == 1 and row["move_24h_pct"] == -1.5 and row["hit_7d"] == 0


def test_signals_last_before():
    s = Store(":memory:")
    s.add_signal(100, "weekly", 45, 1.0)
    s.add_signal(200, "weekly", 55, 1.0)
    s.add_signal(150, "live", 10, 1.0)
    assert s.last_signal("weekly")["squeeze_score"] == 55
    assert s.last_signal("weekly", before_ms=200)["squeeze_score"] == 45
    assert s.last_signal("monthly") is None


def test_a_report_body_is_kept_and_the_newest_of_each_pipeline_comes_back():
    """A report run in one browser was only ever in that browser's session: the other reader saw 'No report
    yet' and ran another. The body is kept on the row now."""
    s = Store(":memory:")
    assert s.add_report("TIR1-A", 10, "NO_TRAP", 1.0, 1.0, "NEUTRAL", mode="1-agent", payload='{"a": 1}')
    assert s.add_report("TIR1-B", 20, "NO_TRAP", 1.0, 1.0, "NEUTRAL", mode="1-agent", payload='{"b": 2}')
    assert s.add_report("TIR-C", 30, "NO_TRAP", 1.0, 1.0, "NEUTRAL", mode="15-agent", payload='{"c": 3}')
    assert s.add_report("TIR-OLD", 40, "NO_TRAP", 1.0, 1.0, "NEUTRAL")             # before bodies were kept
    latest = s.latest_report_payloads()
    assert {k: v["report_id"] for k, v in latest.items()} == {"1-agent": "TIR1-B", "15-agent": "TIR-C"}
    assert latest["1-agent"]["payload"] == '{"b": 2}'
    assert "payload" not in s.reports()[0], "the summary rows stay light"
    assert Store(":memory:").latest_report_payloads() == {}
