import math
from datetime import datetime, timezone

import pandas as pd

from core.accuracy import DAY_MS, WEEK_MS, HitRate, call_hit, report_hit, score_due_calls, score_reports, summary
from core.agents.schemas import DirectorReport, Scenario, TradePlan, TrapReport
from core.accuracy import record_report, stored_reports
from core.store import Store


def test_call_hit_rules_around_sigma():
    assert call_hit("BULLISH", 0.3, 1.0) and not call_hit("BULLISH", 0.2, 1.0)
    assert call_hit("BEARISH", -0.3, 1.0) and not call_hit("BEARISH", 0.1, 1.0)
    assert call_hit("NEUTRAL", 0.4, 1.0) and not call_hit("NEUTRAL", 0.6, 1.0)
    assert call_hit("BULLISH", 0.3, None)  # sigma fallback 1.0


def test_report_hit_rules():
    assert report_hit("BULL_TRAP", -0.1, 1.0, None, "24h") and not report_hit("BULL_TRAP", 0.1, 1.0, None, "24h")
    assert report_hit("BEAR_TRAP", 0.1, 1.0, None, "24h")
    assert report_hit("RANGE_TRAP", 0.9, 1.0, None, "24h") and not report_hit("RANGE_TRAP", 1.1, 1.0, None, "24h")
    assert report_hit("RANGE_TRAP", 2.0, 1.0, None, "7d") and not report_hit("RANGE_TRAP", math.sqrt(7) + 0.1, 1.0, None, "7d")
    assert report_hit("NO_TRAP", 0.5, 1.0, "BULLISH", "24h") and not report_hit("NO_TRAP", -0.5, 1.0, "BULLISH", "24h")
    assert report_hit("NO_TRAP", 0.2, 1.0, "NEUTRAL", "24h")


def test_the_chance_rate_is_what_a_coin_flip_scores_under_the_hit_rule():
    from core.accuracy import chance_rate
    assert round(chance_rate("BULLISH"), 3) == 0.401 and chance_rate("BEARISH") == chance_rate("BULLISH")
    assert round(chance_rate("NEUTRAL"), 3) == 0.383
    from core.anchors import horizon_ms_for
    H = horizon_ms_for("live")
    s = Store(":memory:")
    for d in ("BULLISH", "BULLISH", "NEUTRAL"):
        s.add_call(0, "live", d, 0.5, 100.0, 1.0, H)
    score_due_calls(s, now_ms=H, price=101.0)
    h = summary(s)["by_category"]["live"]
    assert h.n == 3 and h.hits == 2 and round(h.chance, 3) == round((2 * 0.401 + 0.383) / 3, 3)
    assert HitRate(3, 2).chance is None, "a report hit rate has no chance figure"


def test_score_due_calls_and_summary():
    from core.anchors import horizon_ms_for

    live_h = horizon_ms_for("live")
    s = Store(":memory:")
    s.add_call(0, "live", "BULLISH", 0.5, 100.0, 1.0, live_h)
    s.add_call(0, "live", "BEARISH", 0.5, 100.0, 1.0, live_h)
    s.add_call(0, "weekly", "NEUTRAL", 0.2, 100.0, 1.0, horizon_ms_for("weekly"))  # not due yet
    assert score_due_calls(s, now_ms=live_h, price=101.0) == 2
    sm = summary(s)
    assert sm["by_category"]["live"].n == 2 and sm["by_category"]["live"].hits == 1
    assert sm["by_category"]["live"].small is True and sm["open_calls"] == 1
    assert HitRate(0, 0).rate is None and HitRate(4, 3).rate == 0.75


def test_score_due_calls_uses_the_historical_close_at_the_window_end():
    hour = 3_600_000
    s = Store(":memory:")
    s.add_call(0, "live", "BULLISH", 0.5, 100.0, 1.0, 4 * hour)
    frame = pd.DataFrame({
        "timestamp": [0, hour, 2 * hour, 3 * hour, 4 * hour],
        "close": [100.0, 101.0, 102.0, 104.0, 50.0],
    })

    assert score_due_calls(s, now_ms=4 * hour, price=50.0, frames={"1h": frame}) == 1
    call = s.calls(limit=1)[0]
    assert math.isclose(call["realised_pct"], 4.0)
    assert call["hit"] == 1


def test_a_call_made_over_a_retired_horizon_is_not_blended_into_the_hit_rate():
    """A direction call is a claim about a specific window. When a category's horizon changes - the Live
    desk went from one hour to four so its chart would match its own war room - averaging the old calls
    with the new ones would put two different questions in one number. The horizon is stored per call,
    so the old history is retired rather than corrupted, and the count is reported."""
    from core.anchors import horizon_ms_for

    live_h = horizon_ms_for("live")
    s = Store(":memory:")
    s.add_call(0, "live", "BULLISH", 0.5, 100.0, 1.0, live_h)              # current horizon
    s.add_call(0, "live", "BULLISH", 0.5, 100.0, 1.0, live_h // 4)         # a retired one
    assert score_due_calls(s, now_ms=live_h, price=101.0) == 2

    sm = summary(s)
    assert sm["by_category"]["live"].n == 1, "only the call made over the current horizon counts"
    assert sm["stale_horizon_calls"] == 1, "and the excluded one is reported, not hidden"


def test_the_live_desk_horizon_matches_the_window_its_war_room_judges():
    """The chart forecast and expected range used to cover an hour while the verdict beside them covered
    four - the picture and the verdict answering different questions on the same tab."""
    from core.agents.recon_profiles import PROFILES
    from core.anchors import horizon_ms_for
    from core.config import CATEGORIES

    assert horizon_ms_for("live") == 4 * 3_600_000, "16 bars of 15m is four hours"
    assert PROFILES["live"].window == "4h", "which is the window its summary anchors to"
    assert PROFILES["live"].horizon == "four hours", "and the horizon its agents are asked about"
    assert "4h" in CATEGORIES["live"].horizon_label, "and what the screen says"


def _report(rid, cls):
    d = DirectorReport(executive_summary="e", trap_classification=cls, classification_rationale="r",
                       scenarios=[Scenario(name="a", probability=50, path="p", invalidation="i"), Scenario(name="b", probability=50, path="p", invalidation="i")],
                       trade_plan=TradePlan(existing_position_management="h", new_entry_conditions="n", position_sizing="s", stop_loss="l", max_leverage="3x"))
    return TrapReport(report_id=rid, generated_at=datetime.now(timezone.utc), window="w", provider="fake", director=d)


def test_record_and_score_reports_at_both_horizons():
    s = Store(":memory:")
    assert record_report(s, _report("TIR-A", "BULL_TRAP"), price=100.0, sigma24_pct=1.0, majority_dir="BEARISH", now_ms=0) is True
    assert record_report(s, _report("TIR-A", "BULL_TRAP"), price=100.0, sigma24_pct=1.0, majority_dir="BEARISH", now_ms=0) is False
    assert score_reports(s, now_ms=DAY_MS - 1, price=99.0) == 0
    assert score_reports(s, now_ms=DAY_MS, price=99.0) == 1
    assert score_reports(s, now_ms=WEEK_MS, price=102.0) == 1
    r = s.reports()[0]
    assert r["hit_24h"] == 1 and r["hit_7d"] == 0
    sm = summary(s)
    assert sm["by_classification_24h"]["BULL_TRAP"].hits == 1 and sm["by_classification_7d"]["BULL_TRAP"].hits == 0
    assert record_report(s, None, 1.0, 1.0, "NEUTRAL", 0) is False


def test_a_recorded_report_comes_back_whole_for_the_other_reader():
    s = Store(":memory:")
    r = _report("TIR1-SHARED", "RANGE_TRAP")
    r.mode = "1-agent"
    assert record_report(s, r, 100.0, 1.0, "NEUTRAL", 0)
    back = stored_reports(s)
    assert list(back) == ["1-agent"] and back["1-agent"] == r, "the same report, not a summary of it"
    assert back["1-agent"].generated_at.tzinfo is not None, "comparable with a report this session ran"
    # a body that no longer parses is skipped, not raised
    s.add_report("TIR-BAD", 5, "NO_TRAP", 1.0, 1.0, "NEUTRAL", mode="15-agent", payload="{not json")
    assert list(stored_reports(s)) == ["1-agent"]
