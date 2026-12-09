from dataclasses import replace
from datetime import datetime, timezone

from core.anchors import AnchorContext, anchor_step, evaluate_triggers, horizon_ms_for, macro_within
from core.config import CATEGORIES
from core.data.offline import fixture_market
from core.data.types import FuturesSnapshot
from core.indicators.category import analyze_category
from core.store import Store

H = horizon_ms_for("live")


def _ctx(**kw) -> AnchorContext:
    base = dict(direction="BULLISH", confidence=0.5, anchor=100.0, invalidation=99.0, price=101.0, ts_ms=0,
                funding_sign=1, oi_change_24h_pct=1.0, long_short_ratio=1.2, squeeze_score=30, classification="NO_TRAP",
                macro_within_24h=False, sigma_pct=1.0)
    base.update(kw)
    return AnchorContext(**base)


def test_no_trigger_when_nothing_changed():
    p = _ctx()
    assert evaluate_triggers(p, replace(p, ts_ms=1000), H) == []


def test_each_trigger_fires_alone():
    p = _ctx()
    assert evaluate_triggers(p, replace(p, funding_sign=-1), H) == ["funding_flip"]
    assert evaluate_triggers(p, replace(p, funding_sign=0), H) == [], "fading to the dead band is not a flip"
    assert evaluate_triggers(_ctx(funding_sign=0), replace(p, funding_sign=-1), H) == [], "nor is leaving it"
    assert evaluate_triggers(p, replace(p, long_short_ratio=0.99), H) == [], "1.2 to 0.99 is a wobble about 1.0"
    assert evaluate_triggers(p, replace(p, oi_change_24h_pct=6.5), H) == ["oi_shift"]
    assert evaluate_triggers(p, replace(p, long_short_ratio=0.9), H) == ["long_short_cross"]
    assert evaluate_triggers(p, replace(p, squeeze_score=65), H) == ["squeeze"]
    assert evaluate_triggers(p, replace(p, price=98.5), H) == ["invalidation"]
    assert evaluate_triggers(p, replace(p, classification="BULL_TRAP"), H) == ["trap_change"]
    assert evaluate_triggers(p, replace(p, macro_within_24h=True), H) == ["macro_window"]
    assert evaluate_triggers(p, replace(p, ts_ms=4 * H + 1), H) == ["stale"]
    bear = _ctx(direction="BEARISH", invalidation=103.0)
    assert evaluate_triggers(bear, replace(bear, price=104.0), H) == ["invalidation"]
    assert evaluate_triggers(bear, replace(bear, price=102.0), H) == []


def test_missing_data_never_fires_data_triggers():
    p = _ctx(funding_sign=None, oi_change_24h_pct=None, long_short_ratio=None, squeeze_score=None, classification=None)
    assert evaluate_triggers(p, replace(p, ts_ms=10), H) == []


def test_macro_within_window():
    ev = [{"title": "x", "date_utc": "2026-09-17", "impact": "HIGH", "note": ""}]
    d = lambda s: int(datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).timestamp() * 1000)  # noqa: E731
    assert macro_within(d("2026-09-16 12:00"), ev) is True
    assert macro_within(d("2026-09-17 20:00"), ev) is True
    assert macro_within(d("2026-09-15 12:00"), ev) is False
    assert macro_within(d("2026-09-18 00:01"), ev) is False


def test_anchor_step_initial_then_hold_then_reanchor():
    m = fixture_market()
    a = analyze_category(CATEGORIES["live"], m.spot.frames, m.futures)
    s = Store(":memory:")
    v1 = anchor_step(s, "live", a, m, None, now_ms=1_000)
    assert v1.changed and v1.triggers_fired == ["initial"] and s.anchor_log()[0]["to_dir"] == a.direction.direction
    assert len(s.calls()) == 1
    # same market a moment later: anchored verdict held, nothing logged
    v2 = anchor_step(s, "live", a, m, None, now_ms=2_000)
    assert not v2.changed and v2.since_ms == 1_000 and v2.unconfirmed is False and len(s.anchor_log()) == 1
    # funding flips sign → re-anchor
    m2 = m.model_copy(update={"futures": FuturesSnapshot(source="x", funding_rate=-0.0001, oi_change_24h_pct=m.futures.oi_change_24h_pct,
                                                          long_short_ratio=m.futures.long_short_ratio, funding_7d_mean=0.0)})
    a2 = analyze_category(CATEGORIES["live"], m2.spot.frames, m2.futures)
    v3 = anchor_step(s, "live", a2, m2, None, now_ms=3_000)
    assert v3.changed and "funding_flip" in v3.triggers_fired and v3.since_ms == 3_000
    assert len(s.anchor_log()) == 2 and s.last_signal("live")["ts_ms"] == 3_000
    same_dir = a2.direction.direction == a.direction.direction
    assert len(s.calls()) == (1 if same_dir else 2), "a re-anchor that keeps the direction is not a new call"


def test_ledger_instantiates_context_from_legacy_anchor_payload(monkeypatch):
    from core import pipeline

    market = fixture_market()
    analysis = analyze_category(CATEGORIES["live"], market.spot.frames, market.futures)
    store = Store(":memory:")
    store.set_anchor("live", {
        "direction": analysis.direction.direction,
        "confidence": float(analysis.direction.confidence),
        "anchor": analysis.direction.anchor,
    }, 1_000)
    from core import accuracy, live_accuracy
    from core.agents import trap_desk
    from core.agents.recon_profiles import PROFILES

    monkeypatch.setattr(accuracy, "score_due_calls", lambda *args, **kwargs: None)
    monkeypatch.setattr(accuracy, "score_reports", lambda *args, **kwargs: None)
    monkeypatch.setattr(accuracy, "score_plans", lambda *args, **kwargs: None)
    monkeypatch.setattr(trap_desk, "settle", lambda *args, **kwargs: [])
    monkeypatch.setattr(live_accuracy, "score_due", lambda *args, **kwargs: None)
    from core import qf_selfaudit
    monkeypatch.setattr(qf_selfaudit, "persist_and_grade", lambda *args, **kwargs: {})

    class NoopReconMemory:
        def audit_and_calibrate(self, *args, **kwargs):
            return None

    monkeypatch.setattr(
        "core.agents.live_recon.ReconMemoryStore", NoopReconMemory)
    result = pipeline.ledger(store, market, {"live": analysis}, 2_000)

    assert "live" in result.verdicts
    assert not any(problem.startswith("ledger:") for problem in result.problems)
    store.close()


def test_a_held_pass_writes_no_signal_row_only_a_change_a_refire_or_an_hour_does():
    """Turso meters every replica page pulled back (3 GB a month free): four desks writing a signals row every
    minute were most of that budget (9 Nov)."""
    from core.anchors import SIGNAL_HEARTBEAT_MS
    m = fixture_market()
    a = analyze_category(CATEGORIES["live"], m.spot.frames, m.futures)
    s = Store(":memory:")

    def rows():
        return s._conn.execute("SELECT COUNT(*) AS n FROM signals").fetchone()["n"]
    anchor_step(s, "live", a, m, None, now_ms=1_000)
    anchor_step(s, "live", a, m, None, now_ms=61_000)
    anchor_step(s, "live", a, m, None, now_ms=121_000)
    assert rows() == 1, "a held score is not re-recorded every minute"
    anchor_step(s, "live", a, m, None, now_ms=1_000 + SIGNAL_HEARTBEAT_MS)
    assert rows() == 2 and s.last_signal("live")["ts_ms"] == 1_000 + SIGNAL_HEARTBEAT_MS, "once an hour the series gets a heartbeat"
    anchor_step(s, "live", a, m, None, now_ms=2_000 + SIGNAL_HEARTBEAT_MS)
    assert rows() == 2


def test_a_signal_row_needs_a_real_move_a_refire_or_an_hour():
    """After the first fix the score still flickered 38 / 39 every minute on every desk (9 Nov, 17:30 UTC), so
    every pass still wrote a row: a move smaller than the dead band is not a change."""
    from types import SimpleNamespace as NS
    from core.anchors import SIGNAL_DEAD_BAND, SIGNAL_HEARTBEAT_MS, _record_signal
    rows = []
    store = NS(last_signal=lambda key: rows[-1] if rows else None,
               add_signal=lambda ts, key, score, price: rows.append({"ts_ms": ts, "category": key, "squeeze_score": score, "price": price}))

    def cur(score):
        return NS(squeeze_score=score, price=1.0)
    _record_signal(store, "live", cur(38), 0, False)
    assert len(rows) == 1
    _record_signal(store, "live", cur(39), 60_000, False)
    _record_signal(store, "live", cur(38), 120_000, False)
    assert len(rows) == 1, "38 to 39 and back every minute is flicker, not a change"
    _record_signal(store, "live", cur(38 + SIGNAL_DEAD_BAND), 180_000, False)
    assert len(rows) == 2 and rows[-1]["squeeze_score"] == 38 + SIGNAL_DEAD_BAND
    _record_signal(store, "live", cur(38 + SIGNAL_DEAD_BAND), 240_000, True)
    assert len(rows) == 3, "a re-anchor always records"
    _record_signal(store, "live", cur(38 + SIGNAL_DEAD_BAND), 240_000 + SIGNAL_HEARTBEAT_MS, False)
    assert len(rows) == 4, "and so does the hourly heartbeat"
    _record_signal(store, "live", cur(None), 300_000 + SIGNAL_HEARTBEAT_MS, False)
    assert len(rows) == 5, "a score vanishing (or appearing) is a change"


def test_funding_near_zero_has_no_sign_and_a_held_direction_is_scored_once_per_horizon():
    """29 Oct: funding at +0.002% wobbled through zero; nine funding_flip re-anchors in 33 minutes each
    added a scored call for the same bullish view. The dead band nulls the sign, and a held direction
    gets one call per horizon however many triggers fire."""
    from core.anchors import FUNDING_DEADBAND, _sign, call_due
    assert _sign(0.000021, FUNDING_DEADBAND) == 0 and _sign(-0.000021, FUNDING_DEADBAND) == 0
    assert _sign(0.0001, FUNDING_DEADBAND) == 1 and _sign(-0.00005, FUNDING_DEADBAND) == -1
    assert _sign(None, FUNDING_DEADBAND) is None
    s = Store(":memory:")
    s.add_call(1_000, "live", "BULLISH", 0.5, 100.0, 1.0, H)
    assert call_due(s, "live", "BULLISH", "BULLISH", 1_000 + 5 * 60_000, H) is False
    assert call_due(s, "live", "BULLISH", "BULLISH", 1_000 + H, H) is True, "once per horizon"
    assert call_due(s, "live", "BEARISH", "BULLISH", 1_000 + 5 * 60_000, H) is True, "a change of view is a new call"
    assert call_due(s, "intraday", "BULLISH", "BULLISH", 2_000, H) is True, "a desk with no call yet"
