import math
import json

import numpy as np
import pandas as pd
import pytest

from core import qf_horizons
from core.data.types import (
    FuturesSnapshot,
    CalendarSnapshot,
    MarketSnapshot,
    OptionsSnapshot,
    SentimentSnapshot,
    SpotSnapshot,
    TakerFlowSnapshot,
)
from ui import panels
from ui.charts import build_qf_chart_html, qf_horizon_chart_payload


HOUR = 3_600_000
DAY = 24 * HOUR


def _frame(count: int, bar_ms: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    latest_open = 1_700_100_000_000 // bar_ms * bar_ms
    ts = latest_open - (count - 1 - np.arange(count, dtype=np.int64)) * bar_ms
    r = rng.normal(0.001, 0.006, count)
    close = 100_000.0 * np.exp(np.cumsum(r))
    high = close * (1.0 + rng.uniform(0.001, 0.008, count))
    low = close * (1.0 - rng.uniform(0.001, 0.008, count))
    return pd.DataFrame({
        "timestamp": ts,
        "open": close * (1 - rng.normal(0, 0.001, count)),
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.uniform(10, 100, count),
    })


def _market(iv: float | None = 55.0, skew: float | None = 3.0) -> MarketSnapshot:
    frames = {
        "15m": _frame(500, 900_000),
        "1h": _frame(500, HOUR),
        "4h": _frame(500, 4 * HOUR),
        "1d": _frame(400, DAY),
        "1w": _frame(120, 7 * DAY),
        "1M": _frame(40, 30 * DAY),
    }
    flow = {}
    for tf, bar_ms in (("15m", 900_000), ("1h", HOUR), ("4h", 4 * HOUR), ("1d", DAY), ("1w", 7 * DAY), ("1M", 30 * DAY)):
        if tf not in frames:
            continue
        n = len(frames[tf])
        df = frames[tf][["timestamp"]].copy()
        rng = np.random.default_rng(n)
        df["buy"] = rng.uniform(1, 10, n)
        df["sell"] = rng.uniform(1, 10, n)
        df["delta"] = df["buy"] - df["sell"]
        df["long_liq_usd"] = rng.uniform(0, 1000, n)
        df["short_liq_usd"] = rng.uniform(0, 1000, n)
        df["oi_btc"] = 50000.0 * (1.0 + np.linspace(-0.02, 0.03, n))
        df["funding_rate"] = np.full(n, 0.00012)
        flow[tf] = df

    gamma = {"available": True, "regime": "positive",
             "call_wall": 108000.0, "put_wall": 92000.0, "zero_gamma_level": 100000.0}
    options = OptionsSnapshot(
        available=True,
        source="deribit",
        iv_atm=iv,
        iv_skew=skew,
        gamma=gamma,
        gamma_by_desk={"live": gamma, "intraday": gamma, "weekly": gamma, "monthly": gamma},
    )
    return MarketSnapshot(
        spot=SpotSnapshot(available=True, source="fixture", last=float(frames["1h"]["close"].iloc[-1]), frames=frames),
        futures=FuturesSnapshot(available=True, source="fixture"),
        options=options,
        sentiment=SentimentSnapshot(available=True, source="fixture"),
        taker_flow=TakerFlowSnapshot(available=True, source="fixture", contract="BTC_USDT", frames=flow),
    )


def _daily_plan() -> dict:
    origin = 100000.0
    return {
        "available": True, "version": 0, "day_ms": 1_700_000_000_000,
        "created_ms": 1_700_000_000_000, "end_ms": 1_700_086_400_000,
        "origin": origin, "regime": "bullish", "score": 0.35,
        "parts": {"momentum": {"value": 0.4, "note": "test"},
                  "value": {"value": 0.2, "note": "test"}},
        "projected_high": {"price": 106000.0, "t_ms": 1_700_043_200_000},
        "projected_low": {"price": 98000.0, "t_ms": 1_700_020_000_000},
        "range_68": [97000.0, 107000.0],
        "invalidation": {"below": 96000.0},
        "hours": [],
        "levels": [
            {"label": "call wall", "price": 108000.0, "side": "above", "p_touch": 0.45},
            {"label": "put wall", "price": 92000.0, "side": "below", "p_touch": 0.22},
        ],
        "garch": {"alpha": 0.1, "beta": 0.85, "fit_hours": 500},
    }


def test_all_horizon_specs_and_paths():
    m = _market()
    for horizon in ("1h", "4h", "1w", "1M"):
        sim = qf_horizons.build_horizon(horizon, m, 1_700_100_000_000)
        assert sim["available"], sim
        assert sim["horizon"] == horizon
        assert len(sim["trajectory"]) == qf_horizons.HORIZONS[horizon].steps
        assert len(sim["band68_low"]) == len(sim["trajectory"])
        assert len(sim["band95_low"]) == len(sim["trajectory"])
        assert sim["iv_ann"] is not None
        assert sim["rv_ann"] is not None
        assert len(sim["factor_attribution"]["factors"]) == 9
        assert 0.0 <= sim["net_drift"] <= 1.0 or -1.0 <= sim["net_drift"] <= 0.0
        for lv in sim["level_odds"]:
            assert 0.0 <= lv["p_touch"] <= 1.0


def test_daily_horizon_uses_unified_simulation_without_replacing_store_plan():
    m = _market()
    plan = _daily_plan()
    sim = qf_horizons.build_horizon("1d", m, plan["created_ms"] + 1000, plan)
    assert sim["available"]
    assert not sim.get("delegated")
    window_open, _ = qf_horizons.window_bounds("1d", plan["created_ms"] + 1000)
    assert sim["origin"] == round(
        qf_horizons._window_open_price(m.spot.frames["1h"], window_open), 2)
    assert sim["projected_candle"] == "4h"
    assert len(sim["projected_candles"]) == 6
    assert plan["version"] == 0


def test_mid_window_recalibration_preserves_observed_window_open_origin():
    m = _market()
    now = 1_700_100_000_000
    opened, _ = qf_horizons.window_bounds("1d", now)
    frame = m.spot.frames["1h"]
    nearest_index = (frame["timestamp"] - opened).abs().idxmin()
    frame.loc[nearest_index, "timestamp"] = opened
    frame.loc[nearest_index, "open"] = 54_321.25
    m.spot.last = 54_639.0
    plan = _daily_plan()

    initial = qf_horizons.build_horizon("1d", m, opened + HOUR, plan)
    forward = qf_horizons.build_horizon("1d", m, opened + 12 * HOUR, plan)
    historical_origin = initial["origin"]
    locked_levels = {
        key: qf_horizons.json_safe_copy(initial.get(key))
        for key in ("origin", "invalidation", "exact_target_price", "range_68",
                    "range_95", "scenario_a", "scenario_b_plan", "trade_zones")
    }
    overlay = qf_horizons._live_forward_overlay(
        initial, forward, "1d", opened + 12 * HOUR, m.spot.last)

    assert historical_origin == 54_321.25
    assert forward["origin"] == 54_321.25
    assert overlay["origin"] == 54_321.25
    assert overlay["live_origin"] == 54_639.0
    assert {key: overlay.get(key) for key in locked_levels} == locked_levels


@pytest.mark.parametrize("direction", ["bearish", "bullish"])
def test_directional_forecasts_keep_independent_volatility_scaled_paths(
        monkeypatch, direction):
    score = 0.6 if direction == "bullish" else -0.6
    side = "UP" if direction == "bullish" else "DOWN"

    def fixed_factors(_df, _m, _spec, *_args):
        return {
            name: {"score": score, "contribution": score / len(qf_horizons.FACTOR_WEIGHTS)}
            for name in qf_horizons.FACTOR_WEIGHTS
        }

    def fixed_velocity(_df, _spec, *_args):
        return {
            "velocity_ratio": 1.4, "velocity_side": side,
            "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
            "active_sigma_band": "1.67σ", "velocity_expansion_factor": 1.2,
        }

    monkeypatch.setattr(qf_horizons, "_factor_scores", fixed_factors)
    monkeypatch.setattr(qf_horizons, "_velocity_metrics", fixed_velocity)
    bundle = qf_horizons.build_horizon_bundle(
        _market(), 1_700_100_000_000, _daily_plan())

    for horizon, expected_steps in (("4h", 4), ("1d", 6)):
        sim = bundle[horizon]
        candles = sim["projected_candles"]
        assert len(candles) == expected_steps
        sign = 1 if direction == "bullish" else -1
        assert sim["directional_regime"] == direction
        assert sim["primary_target_side"] == ("UP" if sign > 0 else "DOWN")
        assert sign * (sim["exact_target_price"] - sim["origin"]) > 0
        assert sim["exact_target_price"] == candles[-1]["close"]
        assert sim["projected_close"]["price"] == candles[-1]["close"]
        active_key = "below" if sign > 0 else "above"
        inactive_key = "above" if sign > 0 else "below"
        assert active_key in sim["invalidation"]
        assert inactive_key not in sim["invalidation"]
        assert candles[0]["open"] == round(sim["origin"], 2)
        assert all(candles[i]["open"] == candles[i - 1]["close"]
                   for i in range(1, len(candles)))
        for candle in candles:
            assert candle["high"] > candle["low"]
            min_wick = 0.35 * candle["step_sigma"] * abs(candle["close"])
            assert candle["high"] - max(
                candle["open"], candle["close"]) >= min_wick - 0.02
            assert min(candle["open"], candle["close"]) - candle["low"] >= \
                min_wick - 0.02


def test_monday_weekly_velocity_blocks_allocate_and_feed_active_daily_block():
    from core.qf_selfaudit import ensure_horizon_plan
    from core.store import Store

    m = _market()
    week_open, _ = qf_horizons.window_bounds("1w", 1_700_100_000_000)
    monday_0500_pkt = week_open
    assert qf_horizons.window_bounds("1d", monday_0500_pkt)[0] == week_open
    bundle = qf_horizons.build_horizon_bundle(m, monday_0500_pkt, _daily_plan())
    weekly = bundle["1w"]
    blocks = weekly["daily_velocity_blocks"]

    assert weekly["exact_level"] != weekly["exact_target_price"]
    assert weekly["exact_target_price"] == weekly["projected_candles"][-1]["close"]
    assert [block["day"] for block in blocks] == [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert sum(block["variance_weight"] for block in blocks) == pytest.approx(1.0)
    repeated = qf_horizons.build_horizon_bundle(m, monday_0500_pkt, _daily_plan())
    assert blocks == repeated["1w"]["daily_velocity_blocks"]
    assert bundle["1d"]["weekly_velocity_block"] == blocks[0]
    assert bundle["1d"]["weekly_velocity_confluence"]["allocated_level"] == blocks[0]["exact_level"]
    assert bundle["1d"]["weekly_velocity_confluence"]["daily_expected_step_sigma"] > 0
    sticky = panels.qf_monday_html(
        {"weekly_bias": "RANGE", "week_ms": week_open}, weekly)
    assert "Weekly Velocity Blocks" in sticky and "Pre-Allocated Velocity Level" in sticky
    tuesday_table = panels._weekly_velocity_blocks_table(
        blocks, now_ms=week_open + DAY)
    assert "<td>COMPLETE</td>" in tuesday_table
    assert "<td>ACTIVE</td>" in tuesday_table

    store = Store(":memory:")
    locked = ensure_horizon_plan(
        store, m, "1w", monday_0500_pkt, prebuilt_payload=weekly)
    changed = {**weekly, "daily_velocity_blocks": []}
    repeated_lock = ensure_horizon_plan(
        store, m, "1w", monday_0500_pkt, prebuilt_payload=changed)
    assert repeated_lock["id"] == locked["id"]
    assert repeated_lock["payload"]["daily_velocity_blocks"] == blocks
    assert repeated_lock["payload"]["weekly_invalidation"] == weekly["invalidation"]
    store.close()


def test_weekly_velocity_blocks_and_step_breakdown_share_locked_daily_closes():
    weekly = qf_horizons.build_horizon("1w", _market(), 1_700_100_000_000)

    blocks = weekly["daily_velocity_blocks"]
    steps = weekly["step_breakdown"]
    assert len(blocks) == len(steps) == 7
    assert all(blocks[index]["exact_level"] == steps[index]["close"]
               for index in range(7))


def test_daily_and_weekly_commit_one_exact_destination_without_target_split():
    m = _market()
    now = 1_700_100_000_000
    bundle = qf_horizons.build_horizon_bundle(m, now, _daily_plan())

    for horizon in ("1d", "1w"):
        sim = bundle[horizon]
        scenario = sim["scenario_a"]
        assert scenario["exact_target_price"] == sim["exact_target_price"]
        assert scenario["exact_target_time_pkt"] == sim["exact_target_time_pkt"]
        assert not {"first_target", "second_target"}.intersection(scenario)
        assert all("Target 1" not in line and "Target 2" not in line
                   for line in sim["three_line_directive"])
        rendered = panels.qf_horizon_overview_html(sim)
        assert "Exact destination" in rendered
        assert "Target 1" not in rendered and "Target 2" not in rendered


def test_reversal_zones_follow_final_projected_extremes():
    bundle = qf_horizons.build_horizon_bundle(_market(), 1_700_100_000_000)

    for sim in bundle.values():
        zones = sim["reversal_zones"]
        high = float(sim["projected_high"]["price"])
        low = float(sim["projected_low"]["price"])
        assert (zones["short_zone"]["low"] + zones["short_zone"]["high"]) / 2 == pytest.approx(high)
        assert (zones["long_zone"]["low"] + zones["long_zone"]["high"]) / 2 == pytest.approx(low)
        assert sim["trade_zones"] == zones


def test_ewma_impulse_retains_velocity_through_one_pause_bar():
    spec = qf_horizons.HORIZONS["4h"]
    cascade_returns = np.r_[np.zeros(12), np.full(3, 0.01)]
    paused_returns = np.r_[cascade_returns, 0.0]

    def velocity(returns):
        close = 100.0 * np.exp(np.r_[0.0, np.cumsum(returns)])
        frame = pd.DataFrame({"close": close})
        return qf_horizons._velocity_metrics(frame, spec, 0.5, 0.5)["velocity_ratio"]

    assert velocity(paused_returns) >= 0.80 * velocity(cascade_returns)


def test_iv_missing_fallback_and_probability_bounds():
    sim = qf_horizons.build_horizon("1w", _market(iv=None, skew=None), 1_700_100_000_000)
    assert sim["available"]
    assert sim["iv_ann"] is None
    assert sim["iv_rv_spread"] is None
    assert abs(sum(f["weight"] for f in sim["factor_attribution"]["factors"].values()) - sum(qf_horizons.FACTOR_WEIGHTS.values())) < 0.001
    assert all(0.0 <= p <= 1.0 for p in sim["touch_probabilities"].values())


def test_qf_horizon_panels_and_chart_render():
    sim = qf_horizons.build_horizon("4h", _market(), 1_700_100_000_000)
    for rendered in (
        panels.qf_volatility_regime_html(sim),
        panels.qf_drift_attribution_html(sim),
        panels.qf_level_odds_html(sim),
        panels.qf_horizon_overview_html(sim),
    ):
        assert "ti-card" in rendered
    overview = panels.qf_horizon_overview_html(sim)
    assert "Velocity tail Eᵥ" in overview
    assert "HTF clamp w" in overview
    assert "Effective sigma μ" in overview
    html = build_qf_chart_html(sim, _market().spot.frames["15m"])
    assert "LightweightCharts" in html
    assert "__PAYLOAD__" not in html


def test_monthly_step_table_uses_tradingview_calendar_boundaries():
    now_ms = int(pd.Timestamp("2025-12-15", tz="UTC").timestamp() * 1000)
    month_open, month_close = qf_horizons.window_bounds("1M", now_ms)
    steps = [
        {"step": f"Week {index + 1} · Fri 11 · 23:57 PKT",
         "high": 100_000 + index, "low": 99_000 - index,
         "close": 99_500, "high_time_pkt": "Mon 08 · 23:57 PKT",
         "low_time_pkt": "Tue 09 · 01:12 PKT", "candle_type": "Bullish"}
        for index in range(5)
    ]
    rendered = panels.qf_horizon_overview_html({
        "available": True, "horizon": "1M", "horizon_label": "1-Month",
        "window_open_ms": month_open, "window_close_ms": month_close,
        "step_breakdown": steps,
    })

    assert "Week 1 (Dec 1–7 · Mon 05:00 PKT)" in rendered
    assert "Week 2 (Dec 7–14 · Mon 05:00 PKT)" in rendered
    assert "Week 4 (Dec 21–28 · Mon 05:00 PKT)" in rendered
    assert "Month-End (Dec 28–Jan 1 · 05:00 PKT)" in rendered
    assert "$100,000 · Dec 1–7 · Mon 05:00 PKT" in rendered
    assert "$99,000 · Dec 1–7 · Mon 05:00 PKT" in rendered
    assert "23:57" not in rendered
    assert "01:12" not in rendered


def test_drift_panel_renders_every_factor_with_plan_weights():
    names = (
        "Momentum", "Value Area", "Taker Delta", "Open Interest", "Funding",
        "IV Skew", "Factor 7", "Factor 8", "Factor 9",
    )
    weights = (0.19, 0.19, 0.19, 0.14, 0.14, 0.09, 0.02, 0.02, 0.02)
    factors = {
        name: {"score": 0.5, "weight": weight, "contribution": 0.5 * weight}
        for name, weight in zip(names, weights)
    }

    rendered = panels.qf_drift_attribution_html({
        "available": True, "factor_attribution": {
            "net_score": 0.5, "factors": factors,
        },
    })

    assert all(f"<td>{name}</td>" in rendered for name in names)
    assert rendered.count("<tr>") == 10
    assert rendered.count("<td>19%</td>") == 3


def test_daily_timeline_uses_pkt_only():
    plan = _daily_plan()
    plan["hours"] = [
        {"t_ms": plan["created_ms"] + (i + 1) * HOUR, "phase": "normal",
         "sigma_pct": 0.1, "sigma_full_pct": 0.2, "median": plan["origin"],
         "mult": 1.0}
        for i in range(24)
    ]
    rendered = panels.qf_timeline_html(plan, plan["created_ms"] + HOUR)
    assert " PKT" in rendered and "UTC (" not in rendered and " UTC" not in rendered
    assert "Projected high" in rendered and "Projected low" in rendered
    horizon_sim = qf_horizons.build_horizon("4h", _market(), plan["created_ms"])
    rendered = panels.qf_timeline_html(plan, plan["created_ms"] + HOUR,
                                       horizon_sim=horizon_sim)
    assert all(label in rendered for label in (
        "Primary Call:", "Velocity &amp; Sigma Escalation:", "Hard Invalidation"))
    assert "Correlated:" in rendered
    assert "UTC" not in rendered


def test_exact_projected_candle_resolution_and_ohlc():
    m = _market()
    expected = {"4h": ("1h", 4), "1d": ("4h", 6), "1w": ("1d", 7)}
    for horizon, (candle, steps) in expected.items():
        sim = qf_horizons.build_horizon(horizon, m, 1_700_100_000_000,
                                        _daily_plan() if horizon == "1d" else None)
        assert sim["available"]
        assert sim["projected_candle"] == candle
        candles = sim["projected_candles"]
        assert len(candles) == steps
        window_open, _ = qf_horizons.window_bounds(horizon, 1_700_100_000_000)
        interval = qf_horizons.HORIZONS[horizon].projected_candle_ms
        if horizon == "4h":
            pkt_open_hour = ((window_open + 5 * HOUR) % DAY) // HOUR
            assert pkt_open_hour in (1, 5, 9, 13, 17, 21)
        if horizon == "1d":
            assert (window_open + 5 * HOUR) % DAY == 5 * HOUR
        for index, candle_row in enumerate(candles):
            assert candle_row["low"] <= min(candle_row["open"], candle_row["close"])
            assert candle_row["high"] >= max(candle_row["open"], candle_row["close"])
            assert candle_row["high"] > candle_row["low"]
            assert candle_row["projected_close_label"].startswith("Close ~$")
            assert candle_row["time_pkt"].endswith(" PKT") and "UTC" not in candle_row["time_pkt"]
            expected_time = window_open + (index if horizon == "1d" else index + 1) * interval
            assert candle_row["timestamp_ms"] == min(
                expected_time, qf_horizons.window_bounds(horizon, 1_700_100_000_000)[1])
            min_wick = 0.35 * candle_row["step_sigma"] * abs(candle_row["close"])
            assert candle_row["high"] - max(
                candle_row["open"], candle_row["close"]) >= min_wick - 0.02
            assert min(candle_row["open"], candle_row["close"]) - candle_row["low"] >= \
                min_wick - 0.02
        assert candles[0]["open"] == round(sim["origin"], 2)
        assert all(candles[i]["open"] == candles[i - 1]["close"] for i in range(1, len(candles)))
        assert sim["projected_close"]["price"] == candles[-1]["close"]
        assert sim["exact_target_price"] == candles[-1]["close"]
        side_key = "below" if sim["primary_target_side"] == "UP" else "above"
        other_key = "above" if side_key == "below" else "below"
        assert side_key in sim["invalidation"]
        assert other_key not in sim["invalidation"]
        high_candle = max(candles, key=lambda candle: candle["high"])
        low_candle = min(candles, key=lambda candle: candle["low"])
        assert sim["projected_high"] == {
            "price": high_candle["high"], "t_ms": high_candle["end_ms"]}
        assert sim["projected_low"] == {
            "price": low_candle["low"], "t_ms": low_candle["end_ms"]}
    month = qf_horizons.build_horizon("1M", m, 1_700_100_000_000)
    assert month["projected_candle"] == "1w"
    assert 4 <= len(month["projected_candles"]) <= 5
    month_open, month_close = qf_horizons.window_bounds("1M", 1_700_100_000_000)
    for index, candle in enumerate(month["projected_candles"]):
        assert candle["projected_close_label"] and candle["time_pkt"]
        assert "UTC" not in candle["time_pkt"]
        assert candle["time_pkt"].startswith(("Mon ", "Tue ", "Wed ", "Thu ", "Fri ", "Sat ", "Sun "))
        assert candle["timestamp_ms"] == min(
            month_open + (index + 1) * qf_horizons.HORIZONS["1M"].projected_candle_ms,
            month_close)
        min_wick = 0.35 * candle["step_sigma"] * abs(candle["close"])
        assert candle["high"] - max(candle["open"], candle["close"]) >= min_wick - 0.02
        assert min(candle["open"], candle["close"]) - candle["low"] >= min_wick - 0.02
    assert " · " in month["path_sequence"]["first_target"]["time_pkt"]


def test_four_hour_live_steps_stay_on_hourly_pkt_grid_at_fractional_now():
    m = _market()
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    initial = qf_horizons.build_horizon("4h", m, opened)
    assert initial["daily_velocity_block"]
    assert "projected_high" not in initial["higher_timeframe_levels"]
    assert initial["projected_close"]["price"] == \
        initial["projected_candles"][-1]["close"]
    minute = 60_000
    mid_window = opened + 2 * HOUR + 19 * minute
    forward = qf_horizons.build_horizon("4h", m, mid_window)
    overlay = qf_horizons._live_forward_overlay(
        initial, forward, "4h", mid_window, float(m.spot.last))

    expected_ends = [opened + (index + 1) * HOUR for index in range(4)]
    assert [candle["end_ms"] for candle in overlay["projected_candles"]] == expected_ends
    assert all(candle["end_ms"] % HOUR == 0
               for candle in overlay["projected_candles"])
    assert [candle["time_pkt"][:5] for candle in overlay["projected_candles"]] == [
        qf_horizons._pkt_time(end)[:5] for end in expected_ends]
    assert all(row["time_pkt"].endswith(":00 PKT")
               for row in overlay["projected_candles"])
    assert closed == opened + 4 * HOUR


@pytest.mark.parametrize("direction", ["bearish", "bullish"])
def test_four_hour_inherits_top_down_context_and_locks_bounded_exact_destination(
        monkeypatch, direction):
    def fixed_factors(_df, _m, _spec, *_args):
        score = 0.6 if direction == "bullish" else -0.6
        return {
            name: {"score": score, "contribution": score / len(qf_horizons.FACTOR_WEIGHTS)}
            for name in qf_horizons.FACTOR_WEIGHTS
        }

    def fixed_velocity(_df, spec, *_args):
        side = "UP" if direction == "bullish" else "DOWN"
        return {
            "velocity_ratio": 1.4, "velocity_side": side,
            "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
            "active_sigma_band": "1.67σ", "velocity_expansion_factor": 1.2,
        }

    monkeypatch.setattr(qf_horizons, "_factor_scores", fixed_factors)
    monkeypatch.setattr(qf_horizons, "_velocity_metrics", fixed_velocity)
    bundle = qf_horizons.build_horizon_bundle(
        _market(), 1_700_100_000_000, _daily_plan())
    four_hour, daily, weekly = bundle["4h"], bundle["1d"], bundle["1w"]

    assert four_hour["daily_velocity_block"] == daily["weekly_velocity_block"]
    assert four_hour["top_down_velocity_context"]["daily_velocity_ratio"] == \
        daily["velocity_ratio"]
    assert four_hour["top_down_velocity_context"]["daily_velocity_expansion_factor"] == \
        daily["velocity_expansion_factor"]
    assert four_hour["top_down_velocity_context"]["daily_velocity_weight"] > 0.0
    assert "projected_high" not in four_hour["higher_timeframe_levels"]
    assert "projected_low" not in four_hour["higher_timeframe_levels"]
    assert four_hour["higher_timeframe_bias"] == daily["directional_regime"]
    assert four_hour["velocity_expansion_factor"] >= 1.0
    assert four_hour["exact_target_price"] == four_hour["scenario_a"]["exact_target_price"]
    assert four_hour["exact_target_time_ms"] == four_hour["window_close_ms"]
    assert four_hour["exact_target_time_pkt"].endswith(":00 PKT")
    assert not {"first_target", "second_target"}.intersection(four_hour["scenario_a"])
    assert all("Target 1" not in line and "Target 2" not in line
               for line in four_hour["three_line_directive"])
    overview = panels.qf_horizon_overview_html(four_hour)
    assert "Exact destination" in overview
    assert "Target 1" not in overview and "Target 2" not in overview
    assert four_hour["daily_velocity_block"]["day"] == daily["weekly_velocity_block"]["day"]
    assert weekly["directional_regime"].upper() in four_hour["higher_tf_alignment"].upper()

    assert four_hour["exact_target_price"] == \
        four_hour["projected_candles"][-1]["close"]
    assert four_hour["dealer_call_wall"] == daily["dealer_call_wall"]
    assert four_hour["dealer_put_wall"] == daily["dealer_put_wall"]


def test_four_hour_countertrend_call_keeps_regime_and_invalidation_consistent(monkeypatch):
    def fixed_factors(_df, _m, _spec, *_args):
        score = 0.6
        return {
            name: {"score": score, "contribution": score / len(qf_horizons.FACTOR_WEIGHTS)}
            for name in qf_horizons.FACTOR_WEIGHTS
        }

    def countertrend_velocity(_df, _spec, *_args):
        return {
            "velocity_ratio": 1.8, "velocity_side": "UP",
            "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
            "active_sigma_band": "1.67σ", "velocity_expansion_factor": 1.2,
        }

    bearish_parent = {
        "available": True, "directional_regime": "bearish", "net_drift": -0.5,
        "velocity_side": "DOWN", "velocity_ratio": 1.2,
        "projected_high": {"price": 101_000.0},
    }
    monkeypatch.setattr(qf_horizons, "_factor_scores", fixed_factors)
    monkeypatch.setattr(qf_horizons, "_velocity_metrics", countertrend_velocity)
    sim = qf_horizons.build_horizon(
        "4h", _market(), 1_700_100_000_000,
        higher_tf_context={
            "1d": bearish_parent, "1w": bearish_parent, "1M": bearish_parent,
        })

    endpoint_direction = "bullish" if sim["projected_close"]["price"] > sim["origin"] else "bearish"
    endpoint_side = "UP" if endpoint_direction == "bullish" else "DOWN"
    active_invalidation = "below" if endpoint_side == "UP" else "above"
    inactive_invalidation = "above" if endpoint_side == "UP" else "below"
    assert sim["directional_regime"] == endpoint_direction
    assert sim["primary_target_side"] == endpoint_side
    assert sim["scenario_a"]["direction"] == endpoint_direction.upper()
    assert set(sim["invalidation"]) == {active_invalidation}
    assert sim["scenario_b_plan"]["direction"] != endpoint_direction.upper()
    assert (sim["invalidation"][active_invalidation] < sim["origin"]) == (endpoint_side == "UP")
    assert inactive_invalidation not in sim["invalidation"]


def test_four_hour_open_does_not_double_invalidate_before_scenario_b_activates():
    from core import qf_selfaudit
    from core.store import Store

    market = _market()
    store = Store(":memory:")
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    market.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [opened, opened + HOUR],
        "open": [100.0, 100.0], "high": [112.0, 101.0],
        "low": [99.0, 94.0], "close": [100.0, 94.0],
    })
    market.spot.last = 94.0
    payload = {
        "available": True, "horizon": "4h", "origin": 100.0,
        "projected_high": {"price": 105.0, "t_ms": opened + HOUR},
        "projected_low": {"price": 90.0, "t_ms": opened + 2 * HOUR},
        "projected_close": {"price": 95.0, "t_ms": closed},
        "invalidation": {"below": 95.0},
        "invalidation_a": {"below": 95.0},
        "invalidation_b": {"above": 110.0},
        "scenario_b_target": {"price": 120.0, "name": "projected_high"},
    }
    store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload, status="SCENARIO A ACTIVE")

    row, event = qf_selfaudit.monitor_horizon_plan(
        store, market, "4h", opened + 2 * HOUR)

    assert row["status"] == "SCENARIO B ACTIVE"
    assert event == "INVALIDATED"
    store.close()


def test_daily_live_overlay_preserves_fixed_four_hour_pkt_grid():
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("1d", now)
    spec = qf_horizons.HORIZONS["1d"]

    def make_candles(origin, close_delta):
        candles = []
        for index in range(spec.projected_steps):
            start = opened + index * 4 * HOUR
            end = min(start + 4 * HOUR, closed)
            candles.append({
                "timestamp_ms": start, "end_ms": end,
                "open": origin + index, "high": origin + index + 2,
                "low": origin + index - 2, "close": origin + index + close_delta,
                "step_sigma": 0.01, "baseline_sigma": 0.01,
            })
        return candles

    initial = {
        "available": True, "horizon": "1d", "origin": 100.0,
        "window_open_ms": opened, "window_close_ms": closed,
        "projected_high": {"price": 112.0, "t_ms": closed},
        "projected_low": {"price": 88.0, "t_ms": closed},
        "projected_close": {"price": 106.0, "t_ms": closed},
        "projected_candles": make_candles(100.0, 1.0),
        "initial_audit_baseline": {
            "origin": 100.0, "window_open_ms": opened, "window_close_ms": closed,
            "projected_high": {"price": 112.0, "t_ms": closed},
            "projected_low": {"price": 88.0, "t_ms": closed},
        },
        "range_68": [88.0, 112.0], "range_95": [80.0, 120.0],
        "range997": [75.0, 125.0], "primary_target_side": "DOWN",
        "velocity_side": "DOWN",
    }
    forward = {
        "available": True, "horizon": "1d", "origin": 80.0,
        "projected_high": {"price": 84.0, "t_ms": closed},
        "projected_low": {"price": 70.0, "t_ms": closed},
        "projected_close": {"price": 72.0, "t_ms": closed},
        "projected_candles": make_candles(80.0, -1.0),
        "primary_target_side": "DOWN", "velocity_side": "DOWN",
    }
    live_now = opened + 14 * HOUR + 30 * 60_000

    overlay = qf_horizons._live_forward_overlay(initial, forward, "1d", live_now, 80.0)
    candles = overlay["projected_candles"]

    assert len(candles) == 6
    assert [candle["timestamp_ms"] for candle in candles] == [
        opened + index * 4 * HOUR for index in range(6)]
    assert [candle["end_ms"] for candle in candles] == [
        opened + (index + 1) * 4 * HOUR for index in range(6)]
    assert all(candle["timestamp_ms"] % (4 * HOUR) == 0
               and candle["end_ms"] % (4 * HOUR) == 0 for candle in candles)
    assert all(candle["timestamp_ms"] <= candle["end_ms"] <= closed
               for candle in candles)
    for live, closed_candle in zip(candles[:3], initial["projected_candles"][:3]):
        assert {key: live[key] for key in ("open", "high", "low", "close")} == {
            key: closed_candle[key] for key in ("open", "high", "low", "close")}
    assert not any(candle["time_pkt"][:5] in {"19:30", "22:40", "01:50"}
                   for candle in candles)


def test_daily_session_windows_refresh_from_live_trajectory_with_bounded_targets():
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("1d", now)
    candles = [{
        "timestamp_ms": opened + index * 4 * HOUR,
        "end_ms": opened + (index + 1) * 4 * HOUR,
        "open": 100.0 + index, "high": 110.0 + index,
        "low": 90.0 - index, "close": 105.0 + index,
    } for index in range(6)]
    sim = {
        "horizon": "1d", "window_open_ms": opened, "window_close_ms": closed,
        "directional_regime": "bearish", "primary_target_side": "DOWN",
        "origin": 100.0, "created_ms": opened,
        "sigma_per_bar": [0.1] * 6,
        "projected_high": {"price": 115.0, "t_ms": opened + 12 * HOUR},
        "projected_low": {"price": 85.0, "t_ms": opened + 20 * HOUR},
        "projected_candles": candles,
        "invalidation": {"above": 116.0},
    }
    qf_horizons._sync_session_windows(sim)
    stale = sim["session_windows"]
    initial = qf_horizons.json_safe_copy(sim)

    sim["projected_candles"][3]["high"] = 145.0
    sim["projected_candles"][4]["low"] = 60.0
    qf_horizons._sync_targets_from_candles(sim)
    sim["invalidation"] = {"above": 147.0}
    qf_horizons._sync_session_windows(sim)
    refreshed = sim["session_windows"]

    assert refreshed != stale
    assert any(window["projected_high"]["price"] == 145.0 for window in refreshed)
    assert any(window["projected_low"]["price"] == 60.0 for window in refreshed)
    for window in refreshed:
        start, end = window["start_ms"], window["end_ms"]
        assert start < end
        assert start <= window["projected_high"]["t_ms"] <= end
        assert start <= window["projected_low"]["t_ms"] <= end
        assert window["start_ms"] <= window["target_timestamps"]["high"] <= end
        assert window["start_ms"] <= window["target_timestamps"]["low"] <= end
        assert window["invalidation"]

    live = qf_horizons._live_forward_overlay(
        initial, sim, "1d", opened + 12 * HOUR + 30 * 60_000, 100.0)
    assert live["directional_regime"] == initial["directional_regime"]
    assert live["primary_target_side"] == initial["primary_target_side"]
    assert live["invalidation"] == initial["invalidation"]
    assert live["session_windows"] == initial["session_windows"]
    assert live["live_origin"] == 100.0


def test_anchor_recalibration_once_creates_new_locked_versions(monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    now = 1_700_100_000_000
    store = Store(":memory:")
    market = _market()
    initial_bundle = qf_horizons.build_horizon_bundle(market, now)
    for horizon in ("1w", "1d"):
        start, end = qf_horizons.window_bounds(horizon, now)
        store.put_qf_horizon_plan(
            horizon, start, end, now, 0, initial_bundle[horizon],
            status="SCENARIO A ACTIVE")

    fresh_bundle = {
        "1w": {"available": True, "horizon": "1w", "daily_velocity_blocks": [
            {"day": "Monday", "variance_weight": 1.0, "exact_level": 101.0}],
            "exact_target_price": 101.0},
        "1d": {"available": True, "horizon": "1d", "weekly_velocity_block": {
            "day": "Monday", "variance_weight": 1.0, "exact_level": 101.0},
            "exact_target_price": 101.0},
    }
    monkeypatch.setattr(
        qf_horizons, "build_horizon_bundle",
        lambda *_args, **_kwargs: fresh_bundle)

    recalibrated = qf_selfaudit.recalibrate_horizon_anchors_once(
        store, market, now)
    again = qf_selfaudit.recalibrate_horizon_anchors_once(store, market, now)

    assert recalibrated["recalibrated"] == ()
    assert recalibrated["blocked"] == ("1w", "1d")
    assert again["recalibrated"] == ()
    for horizon in ("1w", "1d"):
        start, end = qf_horizons.window_bounds(horizon, now)
        row = store.qf_horizon_plan(horizon, start)
        plans = store.qf_horizon_plans(horizon, 5)
        assert row["version"] == 0
        assert row["window_open_ms"] == start and row["window_close_ms"] == end
        assert "recalibration" not in row["payload"]
        assert len(plans) == 1
        assert plans[0]["status"] == "SCENARIO A ACTIVE"
    store.close()


def test_horizon_sequence_chart_overlays_and_correlation():
    m = _market()
    sim = qf_horizons.build_horizon(
        "4h", m, 1_700_100_000_000, higher_tf_context={
            "1d": {"available": True, "directional_regime": "bearish"},
            "1w": {"available": True, "directional_regime": "bearish"},
            "1M": {"available": True, "directional_regime": "neutral"},
        })
    sequence = sim["path_sequence"]
    assert sequence["first_target"]["t_ms"] <= sequence["second_target"]["t_ms"]
    for target in (sequence["first_target"], sequence["second_target"]):
        assert target["time_pkt"].endswith(" PKT") and "UTC" not in target["time_pkt"]
    expected_first = ("projected_high"
                      if sim["projected_high"]["t_ms"] <= sim["projected_low"]["t_ms"]
                      else "projected_low")
    assert sequence["first_target"]["name"] == expected_first
    assert "First " in sequence["sequence_text"]
    assert "UTC" not in sequence["sequence_text"]
    assert len(sim["three_line_directive"]) == 3
    assert all("UTC" not in line for line in sim["three_line_directive"])
    assert "triggers continuation into ±" in sim["three_line_directive"][1]
    assert sim["trade_zones"]["short_zone"]["directive"].startswith("Look for Short")
    assert sim["trade_zones"]["long_zone"]["directive"].startswith("Look for Long")
    assert sim["higher_tf_drift_scale"] in (0.85, 1.0, 1.15)

    sim["liquidation_zones"] = [
        {"low": 99_700.0, "high": 99_900.0, "oi_surge": True},
        {"low": 98_000.0, "high": 98_100.0, "oi_surge": True},
    ]
    payload = qf_horizon_chart_payload(sim, m.spot.frames["1h"])
    assert all("UTC" not in candle["timePkt"] for candle in payload["projectedCandles"])
    assert all(candle["timePkt"].endswith(" PKT") for candle in payload["projectedCandles"])
    kinds = [box["kind"] for box in payload["boxes"]]
    assert kinds.count("liq") <= 1
    assert sum(kind in ("support", "resistance", "range") for kind in kinds) <= 1
    assert sum(line["kind"] == "primaryLiqMagnet" for line in payload["lines"]) <= 1
    assert "projectedClose" in {line["kind"] for line in payload["lines"]}

    bundle = qf_horizons.build_horizon_bundle(m, 1_700_100_000_000, _daily_plan())
    assert set(bundle) == {"1h", "4h", "1d", "1w", "1M"}
    for horizon, payload in bundle.items():
        assert all(token in payload["cross_horizon_correlation"] for token in ("4H", "1D", "1W", "1M"))
        assert payload["higher_tf_alignment"]
        assert len(payload["three_line_directive"]) == 3
        assert all("UTC" not in line for line in payload["three_line_directive"])
        assert "PKT" in payload["three_line_directive"][0]
        assert "PKT" in payload["three_line_directive"][2]
        assert "expected close $" in payload["three_line_directive"][0]
        assert "anchor refreshes at " in payload["three_line_directive"][2]
        if horizon in ("1w", "1M"):
            target_ms = (payload["exact_target_time_ms"] if horizon == "1w"
                         else payload["primary_target"]["t_ms"])
            from datetime import datetime, timezone

            pkt_close = datetime.fromtimestamp(
                (payload["window_close_ms"] + 5 * HOUR) / 1000, timezone.utc)
            assert f"{pkt_close:%Y-%m-%d %H:%M} PKT" in \
                payload["three_line_directive"][2]
            assert qf_horizons._pkt_time(
                target_ms, horizon == "1w"
            ) in \
                payload["three_line_directive"][0]
        assert all("UTC" not in row["step"] for row in payload["step_breakdown"])
        assert all(isinstance(row["close"], (int, float)) for row in payload["step_breakdown"])
        assert payload["projected_close"]["price"] == payload["projected_candles"][-1]["close"]
        expected_sr = "1d" if horizon in ("4h", "1d") else horizon
        assert payload["structural_zones"]["timeframe"] == expected_sr


def test_velocity_selects_primary_sigma_and_decisive_directive(monkeypatch):
    m = _market()
    now = 1_700_100_000_000
    for ratio in (1.14, 1.15, 1.65):
        band = f"{1.0 + 2.0 * max(0.0, math.tanh(math.log(ratio))):.2f}σ"
        monkeypatch.setattr(
            qf_horizons, "_velocity_metrics",
            lambda *_args, _ratio=ratio, _band=band: {
                "velocity_ratio": _ratio, "velocity_side": "UP",
                "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
                "active_sigma_band": _band, "velocity_expansion_factor": 1.0,
            })
        sim = qf_horizons.build_horizon("4h", m, now)
        assert sim["active_sigma_band"] == band
        assert sim["sigma1_up"] <= sim["primary_target_price"] <= sim["sigma3_up"]
        assert sim["projected_high"]["price"] >= max(
            candle["high"] for candle in sim["projected_candles"])
        primary, escalation, invalidation = sim["three_line_directive"]
        expected_direction = (
            "BULLISH" if sim["projected_close"]["price"] > sim["origin"] else "BEARISH")
        assert f"Primary Call: {expected_direction}" in primary
        assert sim["directional_regime"] == expected_direction.lower()
        assert f"±{band}" in primary and " PKT" in primary
        assert f"{ratio:.2f}x normal" in escalation
        assert "triggers continuation into" in escalation
        assert "Hard Invalidation & Refresh Anchor:" in invalidation and "$" in invalidation
        first, second = sim["path_sequence"]["first_target"], sim["path_sequence"]["second_target"]
        assert first["t_ms"] <= second["t_ms"]
        assert "Continuous tail expansion" in escalation
        assert sim["projected_low"]["price"] < sim["projected_close"]["price"]
        assert sim["projected_close"]["price"] < sim["projected_high"]["price"]


def test_three_line_directive_uses_its_own_regime_not_htf_direction():
    directive = qf_horizons.three_line_directive({
        "horizon": "4h",
        "directional_regime": "bearish",
        "primary_target_side": "UP",
        "higher_timeframe_bias": "bullish",
        "higher_tf_alignment": "countertrend",
        "exact_target_price": 95.0,
        "exact_target_time_pkt": "2026-12-09 12:00 PKT",
        "projected_close": {"price": 95.0},
        "origin": 100.0,
        "invalidation": {"above": 105.0},
    })

    assert "Primary Call: BEARISH" in directive[0]
    assert "HTF alignment: countertrend" in directive[0]
    assert "HTF bias: BULLISH" not in directive[0]


def test_velocity_tail_scaling_and_directional_targets_are_smooth(monkeypatch):
    expansion_at_calm, _, _ = qf_horizons._velocity_tail_scaling(
        1.0, 0.8, 0.4, 1.0, 0.65)
    nearby_a, _, _ = qf_horizons._velocity_tail_scaling(
        1.3, 0.4, 0.4, 1.0, 0.65)
    nearby_b, _, _ = qf_horizons._velocity_tail_scaling(
        1.300001, 0.4, 0.4, 1.0, 0.65)
    assert expansion_at_calm == 1.0
    assert abs(nearby_b - nearby_a) < 1e-6

    monkeypatch.setattr(
        qf_horizons, "_garch_sigmas",
        lambda _df, spec: ([0.01] * spec.projected_steps, {"rv_ann": 0.5}),
    )
    monkeypatch.setattr(qf_horizons, "_annualized_rv", lambda *_args: 0.5)
    market = _market(skew=-30.0)
    now = 1_700_100_000_000
    results = {}
    for side, skew, drift in (("UP", -30.0, 0.8), ("DOWN", 30.0, -0.8)):
        context = {
            horizon: {
                "available": True, "directional_regime": "bullish" if drift > 0 else "bearish",
                "net_drift": drift,
                "projected_high": {"price": 200_000.0},
                "projected_low": {"price": 1.0},
                "range_68": [1.0, 200_000.0],
            }
            for horizon in ("1d", "1w", "1M")
        }
        cases = []
        for ratio in (1.0, 1.3, 1.8):
            monkeypatch.setattr(
                qf_horizons, "_velocity_metrics",
                lambda *_args, _ratio=ratio, _side=side: {
                    "velocity_ratio": _ratio, "velocity_side": _side,
                    "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
                    "active_sigma_band": "1σ",
                },
            )
            market.options.iv_skew = skew
            cases.append(qf_horizons.build_horizon(
                "4h", market, now, higher_tf_context=context))
        assert cases[0]["velocity_expansion_factor"] == 1.0
        assert cases[0]["velocity_expansion_factor"] < \
            cases[1]["velocity_expansion_factor"] < cases[2]["velocity_expansion_factor"]
        if side == "UP":
            tail_distances = [case["primary_target_price"] - case["origin"]
                              for case in cases]
        else:
            tail_distances = [case["origin"] - case["primary_target_price"]
                              for case in cases]
        increments = [tail_distances[index + 1] - tail_distances[index]
                      for index in range(len(tail_distances) - 1)]
        assert increments[0] > 0 and increments[1] > 0
        assert max(increments) / min(increments) < 10.0, (
            side, increments, tail_distances,
            [case["exact_target_price"] for case in cases],
        )
        results[side] = cases
    assert results["UP"][-1]["projected_high"]["price"] > \
        results["UP"][0]["projected_high"]["price"]
    assert results["DOWN"][-1]["projected_low"]["price"] < \
        results["DOWN"][0]["projected_low"]["price"]


def test_live_range_innovation_waits_for_five_percent_of_window():
    from core.qf_selfaudit import effective_sigma_calibration
    from core.store import Store

    store = Store(":memory:")
    market = _market()
    now = 1_700_100_000_000
    opened, _ = qf_horizons.window_bounds("4h", now)
    market.spot.frames["15m"] = pd.DataFrame({
        "timestamp": [opened, opened + 900_000],
        "high": [110.0, 105.0], "low": [90.0, 95.0],
        "close": [100.0, 100.0],
    })
    market.spot.last = 100.0
    market.spot.frames["15m"].loc[0, ["high", "low"]] = [150.0, 50.0]
    market.spot.last = 150.0
    first_minute = effective_sigma_calibration(
        store, "4h", market, opened + 6_000, 100.0)
    assert first_minute["rho_live"] > 1.0
    assert first_minute["effective_sigma_mult"] == 1.0
    market.spot.frames["15m"].loc[0, ["high", "low"]] = [110.0, 90.0]
    market.spot.last = 100.0
    calm = effective_sigma_calibration(store, "4h", market, opened + HOUR, 100.0)
    market.spot.frames["15m"].loc[1, ["high", "low"]] = [150.0, 50.0]
    market.spot.last = 150.0
    expanded = effective_sigma_calibration(store, "4h", market, opened + HOUR, 100.0)
    assert expanded["rho_live"] > calm["rho_live"]
    assert expanded["effective_sigma_mult"] > calm["effective_sigma_mult"]
    store.close()


def test_live_follow_through_discounts_prior_directional_bias_penalty():
    from core.qf_selfaudit import effective_sigma_calibration
    from core.store import Store

    store = Store(":memory:")
    store.put_qf_calibration_state("4h", {}, 0.85, -0.2, 1, "prior-window bias")
    market = _market()
    now = 1_700_100_000_000
    opened, _ = qf_horizons.window_bounds("4h", now)
    market.spot.frames["15m"] = pd.DataFrame({
        "timestamp": [opened, opened + HOUR],
        "open": [100.0, 90.0], "high": [101.0, 91.0],
        "low": [89.0, 79.0], "close": [90.0, 80.0],
    })
    market.spot.last = 80.0
    calibration = effective_sigma_calibration(
        store, "4h", market, opened + HOUR, expected_range=20.0)
    assert calibration["z_follow_through"] > 0.0
    assert calibration["follow_through_discount"] < 1.0
    assert -0.2 < calibration["effective_drift_bias_adjustment"] < 0.0
    assert calibration["effective_sigma_mult"] > 0.85
    store.close()


def test_active_existing_horizons_keep_locked_levels_and_only_update_live_marker(monkeypatch):
    now = 1_700_100_000_000
    market = _market()
    market.spot.last = 80.0
    existing = {}
    for horizon, spec in qf_horizons.HORIZONS.items():
        opened, closed = qf_horizons.window_bounds(horizon, now)
        candles = []
        for index in range(spec.projected_steps):
            start = opened + index * spec.projected_candle_ms
            end = min(start + spec.projected_candle_ms, closed)
            candles.append({
                "timestamp_ms": start, "end_ms": end, "open": 100.0,
                "high": 110.0, "low": 90.0, "close": 100.0,
                "step_sigma": 0.01, "baseline_sigma": 0.01,
            })
        existing[horizon] = {
            "available": True, "horizon": horizon, "origin": 100.0,
            "window_open_ms": opened, "window_close_ms": closed,
            "projected_high": {"price": 110.0, "t_ms": closed},
            "projected_low": {"price": 90.0, "t_ms": closed},
            "projected_close": {"price": 100.0, "t_ms": closed},
            "projected_candles": candles, "projected_candle_ms": spec.projected_candle_ms,
            "exact_target_price": 103.0, "locked_exact_target": 103.0,
            "range_68": [90.0, 110.0], "range_95": [80.0, 120.0],
            "invalidation": {"below": 70.0, "above": 130.0},
            "invalidation_a": {"below": 70.0}, "invalidation_b": {"above": 130.0},
            "scenario_a": {"exact_target_price": 103.0, "invalidation": {"below": 70.0}},
            "scenario_b_plan": {"direction": "BULLISH", "target": {"price": 120.0},
                                "invalidation_b": {"above": 130.0}},
            "scenario_b_target": {"price": 120.0},
            "trade_zones": {"long_zone": {"low": 88.0, "high": 92.0}},
            "higher_timeframe_bias": "bearish", "higher_tf_drift_scale": 0.85,
            "htf_clamp_weight": 0.4,
            "velocity_ratio": 1.0, "velocity_side": "DOWN",
            "velocity_expansion_factor": 1.0, "velocity_elasticity": 0.65,
            "active_sigma_band": "1σ", "primary_target_side": "DOWN",
            "primary_target_price": 90.0, "net_drift": -0.5,
            "directional_regime": "bearish", "higher_timeframe_bias": "bearish",
            "higher_tf_drift_scale": 1.0, "sigma1_dn": 90.0, "sigma1_up": 110.0,
            "sigma2_dn": 80.0, "sigma2_up": 120.0, "sigma3_dn": 70.0,
            "sigma3_up": 130.0,
        }
    existing["1d"]["delegated"] = True

    monkeypatch.setattr(
        qf_horizons, "build_horizon",
        lambda *_args, **_kwargs: pytest.fail("persisted horizons must not be reprojected"))
    monkeypatch.setattr(qf_horizons, "_reconcile_horizon_bundle", lambda *_args, **_kwargs: None)
    daily_open, _ = qf_horizons.window_bounds("1d", now)
    now = daily_open + 12 * HOUR
    bundle = qf_horizons.build_horizon_bundle(
        market, now, existing_horizons=existing)
    daily = bundle["1d"]

    assert daily["origin"] == 100.0
    assert daily["live_origin"] == 80.0
    assert daily["current_price"] == 80.0
    assert daily["projected_low"] == existing["1d"]["projected_low"]
    assert daily["projected_high"] == existing["1d"]["projected_high"]
    assert daily["invalidation"] == existing["1d"]["invalidation"]
    assert daily["range_68"] == existing["1d"]["range_68"]
    assert daily["range_95"] == existing["1d"]["range_95"]
    assert daily["projected_candles"] == existing["1d"]["projected_candles"]
    locked = {
        key: qf_horizons.json_safe_copy(daily.get(key))
        for key in ("origin", "invalidation", "exact_target_price", "locked_exact_target",
                    "range_68", "range_95", "scenario_a", "scenario_b_plan",
                    "scenario_b_target", "trade_zones", "higher_timeframe_bias",
                    "higher_tf_drift_scale", "htf_clamp_weight")
    }
    market.spot.last = 55.0
    refreshed = qf_horizons.build_horizon_bundle(
        market, now + 60_000, existing_horizons=existing)["1d"]
    assert {key: refreshed.get(key) for key in locked} == locked
    assert refreshed["live_origin"] == 55.0


def test_missing_child_receives_locked_parent_cascade_inputs(monkeypatch):
    now = 1_700_100_000_000
    market = _market()
    market.spot.last = 250.0
    existing = {
        horizon: {
            "available": True, "horizon": horizon, "origin": 100.0 + index,
            "directional_regime": ("bullish" if index % 2 == 0 else "bearish"),
            "net_drift": 0.2 if index % 2 == 0 else -0.2,
            "range_68": [90.0 + index, 110.0 + index],
            "invalidation": {"below": 80.0 + index},
        }
        for index, horizon in enumerate(("1M", "1w", "1d"))
    }
    seen_context = {}

    def build_child(horizon, _market, _stamp, higher_tf_context=None, **_kwargs):
        seen_context.update(qf_horizons.json_safe_copy(higher_tf_context or {}))
        return {"available": False, "horizon": horizon, "reason": "test"}

    monkeypatch.setattr(qf_horizons, "build_horizon", build_child)
    bundle = qf_horizons.build_horizon_bundle(
        market, now, existing_horizons=existing)

    assert bundle["4h"]["available"] is False
    for horizon, locked in existing.items():
        assert seen_context[horizon]["origin"] == locked["origin"]
        assert seen_context[horizon]["directional_regime"] == locked["directional_regime"]
        assert seen_context[horizon]["range_68"] == locked["range_68"]
        assert seen_context[horizon]["invalidation"] == locked["invalidation"]


def test_closed_window_grading_uses_immutable_initial_projection_baseline():
    from core.qf_selfaudit import grade_horizon_forecast

    opened, closed = qf_horizons.window_bounds("4h", 1_700_100_000_000)
    payload = {
        "horizon": "4h", "origin": 120.0,
        "window_open_ms": opened, "window_close_ms": closed,
        "initial_audit_baseline": {
            "origin": 100.0,
            "window_open_ms": opened,
            "window_close_ms": closed,
            "projected_high": {"price": 110.0},
            "projected_low": {"price": 90.0},
            "projected_close": {"price": 100.0},
        },
        "projected_high": {"price": 130.0},
        "projected_low": {"price": 70.0},
        "projected_close": {"price": 120.0},
        "directional_regime": "bullish", "range_68": [90.0, 110.0],
        "invalidation": {}, "path_sequence": {},
        "volatility_tier": "Moderate",
    }
    frame = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "high": [105.0, 106.0, 107.0, 108.0],
        "low": [95.0, 96.0, 97.0, 98.0],
        "close": [101.0, 102.0, 103.0, 104.0],
    })
    outcome = grade_horizon_forecast(
        {"horizon": "4h", "window_open_ms": opened,
         "window_close_ms": closed, "created_ms": opened, "payload": payload},
        {"1h": frame})
    assert outcome["projected_high"] == 110.0
    assert outcome["projected_low"] == 90.0


def test_scenario_b_target_uses_dealer_call_wall_and_overview_fallback():
    sim = {
        "available": True,
        "horizon": "4h",
        "origin": 43060.0,
        "directional_regime": "bearish",
        "invalidation": {"above": 46232.0},
        "dealer_call_wall": 47000.0,
        "dealer_put_wall": 45000.0,
        "primary_liq_magnet": None,
        "sigma_per_bar": [0.01],
        "scenario_b_plan": {
            "direction": "BULLISH",
            "trigger": {"levels": {"above": 46232.0}},
            "expected_close": 46500.0,
            "invalidation_b": {"below": 43060.0},
        },
        "plan_status": "SCENARIO B ACTIVE",
    }

    assert panels._scenario_b_target(sim) == 47000.0
    overview = panels.qf_horizon_overview_html(sim)
    assert "SCENARIO B ACTIVE" in overview
    assert "Active locked destination: <strong>$47,000</strong>" in overview
    assert "Primary liquidity magnet (dealer wall fallback): $47,000" in overview


def test_scenario_b_summary_switches_to_locked_reversal_levels():
    sim = {
        "available": True, "horizon": "4h", "origin": 100.0,
        "directional_regime": "bullish", "exact_target_price": 120.0,
        "projected_high": {"price": 125.0}, "projected_low": {"price": 90.0},
        "projected_close": {"price": 118.0}, "range_68": [90.0, 125.0],
        "range_95": [80.0, 130.0], "invalidation": {"below": 95.0},
        "scenario_a": {"direction": "BULLISH", "exact_target_price": 120.0,
                       "invalidation": {"below": 95.0}},
        "scenario_b_plan": {
            "direction": "BEARISH", "target": {"price": 85.0, "name": "reversal"},
            "expected_close": 90.0, "invalidation_b": {"above": 105.0},
            "trigger": {"levels": {"below": 95.0}},
        },
        "scenario_b_target": {"price": 85.0, "name": "reversal"},
        "invalidation_b": {"above": 105.0},
        "plan_status": "SCENARIO B ACTIVE",
        "trade_zones": {"long_zone": {"low": 90.0, "high": 92.0}},
    }

    qf_horizons.apply_active_scenario(sim, sim["plan_status"])
    overview = panels.qf_horizon_overview_html(sim)

    assert sim["exact_target_price"] == 120.0
    assert sim["invalidation"] == {"below": 95.0}
    assert sim["active_scenario_view"]["target"]["price"] == 85.0
    assert sim["active_scenario_view"]["invalidation"] == {"above": 105.0}
    assert any("SCENARIO B ACTIVE" in line and "$85" in line
               for line in sim["three_line_directive"])
    assert "SCENARIO B ACTIVE · BEARISH reversal" in overview
    assert "Active locked destination: <strong>$85</strong>" in overview
    assert "Invalidation B: above $105" in overview
    assert "Active Scenario B reversal zone" in overview
    assert "Projected high" not in overview


@pytest.mark.parametrize(
    ("horizon", "direction", "target", "expected_close", "spot"),
    [("4h", "BULLISH", 120.0, 115.0, 105.0),
     ("1d", "BEARISH", 80.0, 85.0, 95.0)],
)
def test_scenario_b_syncs_steps_chart_and_horizon_decision(
        horizon, direction, target, expected_close, spot):
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds(horizon, now)
    count = 4 if horizon == "4h" else 6
    interval = qf_horizons.HORIZONS[horizon].projected_candle_ms
    candles = []
    for index in range(count):
        candle_open = 100.0 - index if direction == "BULLISH" else 100.0 + index
        candle_close = candle_open - 1 if direction == "BULLISH" else candle_open + 1
        timestamp = opened + (index + 1) * interval
        candles.append({
            "timestamp_ms": timestamp, "end_ms": timestamp,
            "time_pkt": "05:00 PKT", "open": candle_open,
            "high": candle_open + 2, "low": candle_close - 2,
            "close": candle_close, "step_sigma": 0.01,
            "baseline_sigma": 0.01, "bullish": False,
            "formation": "Bearish Rejection / Sweep",
        })
    sim = {
        "available": True, "horizon": horizon, "origin": 100.0,
        "current_price": spot, "created_ms": opened,
        "window_open_ms": opened, "window_close_ms": closed,
        "projected_candles": candles,
        "projected_high": {"price": 106.0, "t_ms": closed},
        "projected_low": {"price": 94.0, "t_ms": closed},
        "projected_close": {"price": 95.0, "t_ms": closed},
        "exact_target_price": 95.0,
        "exact_target_time_ms": closed,
        "trajectory": [99.0, 98.0, 97.0, 95.0],
        "timestamps": [candle["timestamp_ms"] for candle in candles],
        "invalidation": {"above": 110.0} if direction == "BULLISH"
        else {"below": 90.0},
        "invalidation_a": {"above": 110.0} if direction == "BULLISH"
        else {"below": 90.0},
        "scenario_a": {"direction": "BEARISH" if direction == "BULLISH" else "BULLISH",
                       "exact_target_price": 95.0, "invalidation": {"above": 110.0}},
        "scenario_b_plan": {
            "direction": direction, "target": {"price": target, "t_ms": closed},
            "expected_close": expected_close,
            "invalidation_b": {"below": 90.0} if direction == "BULLISH"
            else {"above": 110.0},
            "trade_zone": {"low": 99.0, "high": 101.0,
                           "directive": f"{direction.title()} reversal zone"},
        },
        "scenario_b_target": {"price": target, "t_ms": closed},
        "scenario_b_close": expected_close,
        "plan_status": "SCENARIO B ACTIVE",
        "volatility_schedule": {},
        "range_68": [90.0, 110.0],
    }
    original_candles = qf_horizons.json_safe_copy(candles)

    qf_horizons.apply_active_scenario(sim, sim["plan_status"])
    view = sim["active_scenario_view"]
    table = panels.qf_horizon_overview_html(sim)
    chart = qf_horizon_chart_payload(
        sim, _frame(40, HOUR), now_ms=opened, dark=True)
    decision = panels.qf_horizon_decision_html(sim, now_ms=opened)

    assert sim["initial_audit_baseline"]["projected_candles"] == original_candles
    assert sim["scenario_a"]["projected_candles"] == original_candles
    assert view["direction"] == direction
    assert view["step_breakdown"][-1]["high" if direction == "BULLISH" else "low"] == target
    assert expected_close == view["step_breakdown"][-1]["close"]
    assert all(direction.title() in row["candle_type"] for row in view["step_breakdown"])
    assert view["chart_target_overlay"]["price"] == target
    assert chart["projectedCandles"][-1]["high" if direction == "BULLISH" else "low"] == target
    assert any(line["kind"] == "exactTarget" and line["price"] == target
               for line in chart["lines"])
    assert any(line["kind"] == "invalidation"
               and line["price"] == next(iter(view["invalidation"].values()))
               for line in chart["lines"])
    assert "SCENARIO B ACTIVE" in table
    assert "Reversal / Expansion" in table
    assert "Scenario B" in decision and direction.title() in decision
    assert "Bearish Rejection / Sweep" not in table


def test_each_horizon_tab_renders_its_own_decision_card():
    bundle = qf_horizons.build_horizon_bundle(
        _market(), 1_700_100_000_000, _daily_plan())

    for horizon, label in (("1h", "1H Decision"), ("4h", "4H Decision"),
                           ("1d", "1D Decision"), ("1w", "1W Decision"),
                           ("1M", "1M Decision")):
        sim = bundle[horizon]
        card = panels.qf_horizon_decision_html(sim, now_ms=1_700_100_000_000)
        assert label in card
        assert sim["decision_card"]["overall_bias"].lower().replace(
            "-bound", "") in card.lower()
        assert sim["decision_card"]["active_scenario"] in card
    assert "Monday at 05:00 PKT" in panels.qf_horizon_decision_html(bundle["1w"])
    assert "1st at 05:00 PKT" in panels.qf_horizon_decision_html(bundle["1M"])


def test_monthly_active_view_uses_locked_close_as_exact_target_and_hides_superseded():
    now_ms = 1_800_000_000_000
    sim = {
        "available": True,
        "horizon": "1M",
        "window_open_ms": now_ms - 1_000,
        "window_close_ms": now_ms + 30 * HOUR,
        "plan_status": "SUPERSEDED",
        "directional_regime": "bearish",
        "origin": 100.0,
        "exact_target_price": None,
        "scenario_a": {"projected_close": {"price": None}},
        "projected_close": {"price": 84.5, "t_ms": now_ms + 1_000},
        "projected_high": {"price": 110.0, "t_ms": now_ms + 2_000},
        "projected_low": {"price": 80.0, "t_ms": now_ms + 3_000},
        "invalidation": {"above": 120.0},
        "range_68": [80.0, 110.0],
        "range_95": [70.0, 130.0],
        "step_breakdown": [{"close": 84.5, "high": 110.0, "low": 80.0}],
    }

    qf_horizons.apply_active_scenario(sim, sim["plan_status"])
    assert sim["active_scenario_view"]["target"]["price"] == 84.5
    card = panels.qf_horizon_overview_html(sim, now_ms=now_ms)
    assert "Window status: <strong>SCENARIO A ACTIVE</strong>" in card
    assert "Window status: <strong>SUPERSEDED</strong>" not in card


def test_horizon_sync_audit_and_nearest_opposing_parent_bridge():
    from core import qf_selfaudit

    sim = {
        "horizon": "4h", "origin": 100.0, "current_price": 100.0,
        "scenario_b_plan": {"direction": "BULLISH", "target": {"price": 150.0},
                            "expected_close": 140.0, "invalidation_b": {"below": 90.0}},
        "scenario_b_target": {"price": 150.0}, "scenario_b_close": 140.0,
    }
    context = {
        "1d": {
            "available": True, "directional_regime": "bearish",
            "structural_zones": {"resistance": {"low": 108.0, "high": 112.0}},
        },
        "1w": {
            "available": True, "directional_regime": "bearish",
            "structural_zones": {"resistance": {"low": 120.0, "high": 125.0}},
        },
        "1M": {
            "available": True, "directional_regime": "bearish",
            "structural_zones": {"resistance": {"low": 140.0, "high": 145.0}},
        },
    }
    bridge = qf_horizons._locked_higher_tf_bridge(sim, "bullish", 150.0, context)

    assert bridge["parent_horizon"] == "1d"
    assert bridge["cap_zone"]["price"] == 108.0
    assert bridge["clamped_target_price"] == 108.0

    bundle = qf_horizons.build_horizon_bundle(
        _market(), 1_700_100_000_000, _daily_plan())
    four_hour = bundle["4h"]
    direction = str(four_hour["scenario_b_plan"]["direction"]).lower()
    origin = float(four_hour["origin"])
    target = origin + 1_000.0 if direction == "bullish" else origin - 1_000.0
    four_hour["scenario_b_plan"]["target"] = {"price": target}
    four_hour["scenario_b_target"] = {"price": target}
    four_hour["scenario_b_close"] = 0.8 * target + 0.2 * origin
    four_hour["scenario_b_plan"]["expected_close"] = four_hour["scenario_b_close"]
    four_hour["current_price"] = origin
    four_hour["plan_status"] = "SCENARIO B ACTIVE"
    qf_horizons.apply_active_scenario(
        four_hour, four_hour["plan_status"], bundle)
    report = qf_selfaudit.verify_horizon_sync(bundle)
    assert tuple(report) == ("1h", "4h", "1d", "1w", "1M")
    assert all(item["synchronized"] for item in report.values())
    assert report["4h"]["scenario"] == "B"


def test_sticky_monday_equal_walls_are_described_as_a_gamma_pin():
    card = panels.qf_monday_html({
        "week_ms": 1_700_100_000_000, "weekly_bias": "RANGE",
        "weekly_gex_walls": [50_000.0, 50_000.0],
    })
    assert "Options dealers' primary gamma pin sits at $50,000" in card
    assert "$50,000 below and $50,000 above" not in card


def test_closed_window_grading_records_quantified_scenario_b_hit():
    from core.qf_selfaudit import grade_horizon_forecast

    opened, closed = qf_horizons.window_bounds("4h", 1_700_100_000_000)
    payload = {
        "horizon": "4h",
        "origin": 43060.0,
        "window_open_ms": opened,
        "window_close_ms": closed,
        "initial_audit_baseline": {
            "origin": 43060.0,
            "window_open_ms": opened,
            "window_close_ms": closed,
            "projected_high": {"price": 48000.0},
            "projected_low": {"price": 40000.0},
            "projected_close": {"price": 43060.0},
        },
        "projected_high": {"price": 48000.0},
        "projected_low": {"price": 40000.0},
        "projected_close": {"price": 43060.0},
        "exact_target_price": 43060.0,
        "directional_regime": "bearish",
        "invalidation": {"above": 46232.0},
        "invalidation_a": {"above": 46232.0},
        "invalidation_b": {"below": 40000.0},
        "dealer_call_wall": 47000.0,
        "dealer_put_wall": 41000.0,
        "sigma_per_bar": [0.01],
        "scenario_b_plan": {"direction": "BULLISH", "target": {"price": 48000.0}},
        "range_68": [42000.0, 47000.0],
        "volatility_tier": "Moderate",
    }
    frame = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "open": [43060.0, 46000.0, 46500.0, 46400.0],
        "high": [46233.0, 46703.51, 46500.0, 47003.51],
        "low": [42900.0, 45000.0, 45500.0, 45200.0],
        "close": [46000.0, 46500.0, 46400.0, 46300.0],
    })

    outcome = grade_horizon_forecast(
        {"horizon": "4h", "window_open_ms": opened,
         "window_close_ms": closed, "created_ms": opened, "payload": payload},
        {"1h": frame})

    assert outcome["invalidation_a_breached"] is True
    assert outcome["scenario_b_target"] == 47000.0
    assert outcome["scenario_b_hit"] is True


def test_step_volatility_tier_score_tracks_step_to_baseline_sigma_ratio():
    candles = [
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5,
         "step_sigma": sigma, "baseline_sigma": 0.01}
        for sigma in (0.01, 0.02, 0.04)
    ]
    rows = qf_horizons._step_breakdown("1d", candles, {})
    assert rows[0]["volatility_tier"] < rows[1]["volatility_tier"] < \
        rows[2]["volatility_tier"]
    assert rows[0]["step_sigma_ratio"] == 1.0


def test_path_sequence_uses_epoch_order_across_pkt_midnight_and_step_timestamps():
    from datetime import datetime, timezone

    def epoch_ms(value):
        return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1000)

    high_time = epoch_ms("2026-01-01T04:00:00")  # 09:00 PKT
    low_time = epoch_ms("2026-01-02T00:00:00")  # 05:00 PKT the next day
    opened = epoch_ms("2026-01-01T00:00:00")
    closed = opened + DAY
    sequence = qf_horizons._path_sequence(
        {"price": 105_000, "t_ms": high_time},
        {"price": 95_000, "t_ms": low_time},
        101_000, "1d")
    assert opened <= sequence["first_target"]["t_ms"] <= closed
    assert opened <= sequence["second_target"]["t_ms"] <= closed
    assert sequence["first_target"]["name"] == "projected_high"
    assert sequence["first_target"]["time_pkt"] == "09:00 PKT"
    assert sequence["second_target"]["name"] == "projected_low"
    assert sequence["second_target"]["time_pkt"] == "05:00 PKT"
    assert sequence["first_target"]["t_ms"] < sequence["second_target"]["t_ms"]
    assert f"at 09:00 PKT" in sequence["sequence_text"]
    assert f"by 05:00 PKT" in sequence["sequence_text"]

    stamp = 1_700_100_000_000
    sim = qf_horizons.build_horizon("4h", _market(), stamp)
    for key, target_name, price_key, time_key in (
        ("projected_high", "projected_high", "high", "high_time_pkt"),
        ("projected_low", "projected_low", "low", "low_time_pkt"),
    ):
        target = sim[key]
        actual_price = (
            max(candle["high"] for candle in sim["projected_candles"])
            if price_key == "high" else
            min(candle["low"] for candle in sim["projected_candles"])
        )
        target_row = next(row for row in sim["step_breakdown"]
                          if row[price_key] == actual_price)
        sequence_target = next(target for target in (
            sim["path_sequence"]["first_target"],
            sim["path_sequence"]["second_target"],
        ) if target["name"] == target_name)
        assert target_row[time_key] == sequence_target["time_pkt"]


def test_daily_horizon_is_unified_six_step_cascade_and_top_down_aligned():
    m = _market()
    now = 1_700_100_000_000
    bundle = qf_horizons.build_horizon_bundle(m, now, _daily_plan())
    daily = bundle["1d"]
    assert len(daily["projected_candles"]) == 6
    expected_pkt_starts = ["05:00", "09:00", "13:00", "17:00", "21:00", "01:00"]
    assert [row["time_pkt"][:5] for row in daily["projected_candles"]] == expected_pkt_starts
    higher = bundle["1M"].get("directional_regime")
    if daily.get("scenario_b") != "Counter-trend pullback" and higher in ("bullish", "bearish"):
        assert daily["directional_regime"] == higher


def test_active_4h_uses_own_path_without_mutating_daily_projection():
    now = 1_700_100_000_000
    m = _market()
    daily = qf_horizons.build_horizon("1d", m, now, _daily_plan())
    block_open, block_close = qf_horizons.window_bounds("4h", now)
    daily_candle = next(
        candle for candle in daily["projected_candles"]
        if candle["timestamp_ms"] == block_open and candle["end_ms"] == block_close
    )
    daily_candles_before = qf_horizons.json_safe_copy(daily["projected_candles"])
    four_hour = qf_horizons.build_horizon(
        "4h", m, now, higher_tf_context={"1d": daily})
    bundle = {"1d": daily, "4h": four_hour}

    qf_horizons._reconcile_horizon_bundle(bundle, now)

    assert daily["projected_candles"] == daily_candles_before
    assert four_hour["projected_candles"][-1]["close"] != daily_candle["close"]
    assert four_hour["projected_close"]["price"] == \
        four_hour["projected_candles"][-1]["close"]
    assert all(four_hour["projected_candles"][index]["open"] ==
               four_hour["projected_candles"][index - 1]["close"]
               for index in range(1, len(four_hour["projected_candles"])))


def test_full_top_down_cascade_inherits_bias_levels_and_flags_only_strong_pullbacks(monkeypatch):
    def fixed_factors(_df, _m, spec, *_args):
        score = 0.6 if spec.gamma_desk == "monthly" else -0.6
        return {
            name: {"score": score, "contribution": score / len(qf_horizons.FACTOR_WEIGHTS)}
            for name in qf_horizons.FACTOR_WEIGHTS
        }

    def fixed_velocity(_df, spec, *_args):
        ratio = 1.51 if spec.gamma_desk == "live" else 0.5
        side = "DOWN" if spec.gamma_desk != "monthly" else "UP"
        return {
            "velocity_ratio": ratio, "velocity_side": side,
            "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
            "active_sigma_band": f"{1.0 + 2.0 * max(0.0, math.tanh(math.log(ratio))):.2f}σ",
            "velocity_expansion_factor": 1.0,
        }

    monkeypatch.setattr(qf_horizons, "_factor_scores", fixed_factors)
    monkeypatch.setattr(qf_horizons, "_velocity_metrics", fixed_velocity)
    bundle = qf_horizons.build_horizon_bundle(_market(), 1_700_100_000_000)

    assert bundle["1M"]["directional_regime"] == "bullish"
    assert bundle["1w"]["directional_regime"] == "bullish"
    assert bundle["1d"]["directional_regime"] == "bullish"
    assert bundle["4h"]["directional_regime"] == "bearish"
    assert bundle["4h"]["scenario_b"] == "Counter-trend pullback"
    assert bundle["4h"]["higher_timeframe_bias"] == "bullish"
    for horizon in ("1d", "4h"):
        sim = bundle[horizon]
        origin = sim["origin"]
        direction = 1 if sim["directional_regime"] == "bullish" else -1
        expected_side = "UP" if direction > 0 else "DOWN"
        invalidation_key = "below" if direction > 0 else "above"
        other_key = "above" if direction > 0 else "below"
        assert sim["primary_target_side"] == expected_side
        assert direction * (sim["exact_target_price"] - origin) > 0
        assert direction * (sim["projected_close"]["price"] - origin) > 0
        assert invalidation_key in sim["invalidation"]
        assert other_key not in sim["invalidation"]
        if horizon == "4h":
            clearance = max(
                0.25 * origin * sim["expected_step_sigma"], 25.0)
            assert abs(
                sim["exact_target_price"] - sim["invalidation"][invalidation_key]
            ) >= clearance
    hourly_closes = [candle["close"] for candle in bundle["4h"]["projected_candles"]]
    assert len(set(hourly_closes)) == 4
    assert max(hourly_closes) - min(hourly_closes) > 1.0
    drift = panels.qf_drift_attribution_html(bundle["4h"])
    assert "BEARISH" in drift
    assert bundle["1w"]["higher_timeframe_bias"] == "bullish"
    assert bundle["1d"]["higher_timeframe_bias"] == "bullish"
    assert bundle["4h"]["higher_timeframe_bias"] == "bullish"
    assert bundle["4h"]["dealer_call_wall"] == bundle["1d"]["dealer_call_wall"]
    assert bundle["4h"]["dealer_put_wall"] == bundle["1d"]["dealer_put_wall"]


def test_bundle_envelopes_and_daily_velocity_shock_reconcile_calendar_rows(monkeypatch):
    def fixed_velocity(_df, spec, *_args):
        ratio = 1.21 if spec.gamma_desk == "intraday" else 0.8
        return {
            "velocity_ratio": ratio, "velocity_side": "DOWN",
            "live_step_velocity": 0.02, "expected_step_sigma": 0.01,
            "active_sigma_band": f"{1.0 + 2.0 * max(0.0, math.tanh(math.log(ratio))):.2f}σ",
            "velocity_expansion_factor": 1.0,
        }

    monkeypatch.setattr(qf_horizons, "_velocity_metrics", fixed_velocity)
    now = 1_700_100_000_000
    bundle = qf_horizons.build_horizon_bundle(_market(), now)

    for child_name, parent_name in (("4h", "1d"), ("1d", "1w"), ("1w", "1M")):
        child = bundle[child_name]
        parent = bundle[parent_name]
        assert child["higher_timeframe_bias"] == parent["directional_regime"]
        assert child["projected_close"]["price"] == \
            child["projected_candles"][-1]["close"]
        assert child["exact_target_price"] == child["projected_candles"][-1]["close"]
        assert "projected_high" not in child["higher_timeframe_levels"]
        assert "projected_low" not in child["higher_timeframe_levels"]

    daily = bundle["1d"]
    assert daily["active_sigma_band"] == "1.38σ"
    assert bundle["1w"]["dealer_call_wall"] == daily["dealer_call_wall"]
    assert bundle["1w"]["dealer_put_wall"] == daily["dealer_put_wall"]


def test_horizon_anchors_follow_the_exact_pkt_windows():
    from datetime import datetime, timezone

    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    pkt_open = datetime.fromtimestamp((opened + 5 * HOUR) / 1000, timezone.utc)
    assert pkt_open.hour in (1, 5, 9, 13, 17, 21)
    assert closed - opened == 4 * HOUR

    daily_open, _ = qf_horizons.window_bounds("1d", now)
    weekly_open, _ = qf_horizons.window_bounds("1w", now)
    monthly_open, _ = qf_horizons.window_bounds("1M", now)
    assert datetime.fromtimestamp((daily_open + 5 * HOUR) / 1000, timezone.utc).hour == 5
    assert datetime.fromtimestamp((weekly_open + 5 * HOUR) / 1000, timezone.utc).weekday() == 0
    assert datetime.fromtimestamp((monthly_open + 5 * HOUR) / 1000, timezone.utc).day == 1


def test_legacy_daily_horizon_anchor_is_not_rewritten_mid_window():
    from core.qf_selfaudit import ensure_horizon_plan
    from core.store import Store

    m = _market()
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("1d", now)
    store = Store(":memory:")
    store.put_qf_horizon_plan(
        "1d", opened, closed, now, 0,
        {"available": True, "horizon": "1d", "delegated": True})

    row = ensure_horizon_plan(store, m, "1d", now, _daily_plan())

    assert row["version"] == 0
    assert row["payload"] == {"available": True, "horizon": "1d", "delegated": True}
    assert store.qf_horizon_plan("1d", opened)["version"] == 0
    assert all(item["status"] != "SUPERSEDED" for item in store.qf_horizon_plans("1d", 5))
    store.close()


def test_secondary_chart_payload_has_history_and_three_sigma_cones():
    from ui.charts import build_qf_horizon_chart_html

    m = _market()
    now = 1_700_100_000_000
    sim = qf_horizons.build_horizon("4h", m, now)
    payload = qf_horizon_chart_payload(sim, m.spot.frames["1h"], now_ms=now)
    chart_html = build_qf_horizon_chart_html(sim, m.spot.frames["1h"], now_ms=now)
    assert payload["projectedOnly"] is False
    assert payload["candles"]
    assert payload["path"]
    assert payload["bandHigh"] and payload["band95High"] and payload["band997High"]
    assert "CandlestickSeries" in chart_html
    assert "median.attachPrimitive(new Cone" in chart_html


def test_primary_chart_includes_faded_previous_window_candles_and_verdict():
    from ui.charts import build_qf_projected_candles_chart_html

    m = _market()
    now = 1_700_100_000_000
    sim = qf_horizons.build_horizon("4h", m, now)
    sim["previous_window_verdict"] = {
        "met": True, "window_close_ms": now - HOUR,
        "projected_candles": [{
            "timestamp_ms": now - 2 * HOUR, "open": 100_000, "high": 101_000,
            "low": 99_000, "close": 100_500,
        }],
        "outcome": {"close": 100_400},
    }

    payload = qf_horizon_chart_payload(sim, m.spot.frames["1h"], now_ms=now)
    rendered = build_qf_projected_candles_chart_html(
        sim, m.spot.frames["1h"], now_ms=now)

    assert payload["projectedOnly"] is False
    assert payload["previousWindow"]["candles"][0]["close"] == 100_500
    assert payload["previousWindow"]["label"] == "✓ MET"
    assert "faded: previous window" in rendered
    assert "rgba(125,135,150,0.12)" in rendered


def test_horizon_overview_shows_previous_window_verdict_banner():
    sim = qf_horizons.build_horizon("4h", _market(), 1_700_100_000_000)
    sim["previous_window_verdict"] = {
        "met": False, "summary": "Prior range overshot",
        "root_cause": "Realized range overshot the projected range.",
        "high_accuracy_pct": 98.42, "low_accuracy_pct": 96.75,
        "close_accuracy_pct": 99.12,
        "calibration": {"sigma_multiplier": 1.1, "drift_bias_adjustment": -0.02},
    }
    rendered = panels.qf_horizon_overview_html(sim)
    assert "✗ MISSED" in rendered
    assert "Previous window" in rendered
    assert "98.42%" in rendered and "96.75%" in rendered and "99.12%" in rendered
    assert "Realized range overshot" in rendered and "×1.10" in rendered
    assert "Drift bias -0.020" in rendered
    sim["previous_window_verdict"]["met"] = True
    assert "✓ MET" in panels.qf_horizon_overview_html(sim)


def test_horizon_chart_payload_keeps_projected_candles_future_only():
    from ui.charts import build_qf_projected_candles_chart_html

    m = _market()
    now = 1_700_100_000_000
    sim = qf_horizons.build_horizon("4h", m, now)
    payload = qf_horizon_chart_payload(sim, m.spot.frames["1h"], now_ms=now)
    last_closed_ms = max(int(candle["time"]) * 1000 + HOUR
                         for candle in payload["candles"])

    assert all(int(candle["time"]) * 1000 + HOUR <= now for candle in payload["candles"])
    assert all(int(candle["time"]) * 1000 > max(now, last_closed_ms)
               for candle in payload["projectedCandles"])
    assert '"projectedOnly":true' in build_qf_projected_candles_chart_html(
        sim, m.spot.frames["1h"], now_ms=now)
    assert not payload["projectedOnly"]


def test_store_creates_qf_logbooks_and_marks_daily_plan_graded():
    from core.store import Store

    store = Store(":memory:")
    tables = {row["name"] for row in store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert {"qf_plans", "qf_horizon_plans", "qf_selfaudit"}.issubset(tables)
    assert "target_hit_ms" in {row["name"] for row in store._conn.execute(
        "PRAGMA table_info(qf_horizon_plans)").fetchall()}

    plan_id = store.put_qf_plan({"day_ms": 1, "version": 0, "created_ms": 2,
                                 "end_ms": 3, "regime": "neutral", "available": True})
    assert store.score_qf_plan(plan_id, {"scored": True}, 4)
    assert store.qf_plans(day_ms=1)[0]["status"] == "GRADED"
    store.close()


def test_persist_and_grade_closes_due_daily_rows(monkeypatch):
    from core import qf_selfaudit, quant_forecast
    from core.store import Store

    store = Store(":memory:")
    plan = _daily_plan()
    plan_id = store.put_qf_plan(plan)
    now = plan["end_ms"] + HOUR
    monkeypatch.setattr(quant_forecast, "score_plan",
                        lambda _plan, _frame, _until: {"scored": False, "reason": "missing bars"})
    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", lambda *args, **kwargs: {})

    result = qf_selfaudit.persist_and_grade(store, _market(), now)

    assert result["daily_graded"] == [plan_id]
    assert store.qf_plans(day_ms=plan["day_ms"])[0]["status"] == "GRADED"
    store.close()


def test_all_horizon_payloads_are_json_safe_and_breakdowns_complete():
    m = _market()
    for horizon in ("1h", "4h", "1d", "1w", "1M"):
        sim = qf_horizons.build_horizon(
            horizon, m, 1_700_100_000_000, _daily_plan() if horizon == "1d" else None)
        assert sim["available"]
        assert not sim.get("delegated")
        assert len(sim["three_line_directive"]) == 3
        json.dumps(sim, allow_nan=False)
    cycle = {}
    cycle["self"] = cycle
    json.dumps(qf_horizons.json_safe_copy(cycle), allow_nan=False)

    weekly = qf_horizons.build_horizon("1w", m, 1_700_100_000_000)
    breakdown = weekly["step_breakdown"]
    assert [row["step"].split(" · ")[0] for row in breakdown] == [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    assert all(row["high"] is not None and row["low"] is not None for row in breakdown)
    assert all(isinstance(row["close"], (int, float)) for row in breakdown)
    assert " PKT" in breakdown[0]["step"] and "UTC" not in breakdown[0]["step"]
    assert all(" — " in line and not any(ch.isdigit() for ch in line)
               for line in weekly["volatility_schedule"]["plain"])
    overview = panels.qf_horizon_overview_html(weekly)
    assert all(day in overview for day in ("Monday", "Tuesday", "Wednesday", "Thursday",
                                           "Friday", "Saturday", "Sunday"))
    assert "Projected high" in overview and "Projected low" in overview
    assert "Expected sequence" not in overview
    assert "Weekly Velocity Blocks" in overview
    assert "Pre-Allocated Velocity Level" in overview
    assert "Short Zone" in overview and "Long Zone" in overview
    assert "Exact destination" in overview
    assert "Target 1" not in overview and "Target 2" not in overview
    assert all(label in overview for label in (
        "Primary Call:", "Velocity &amp; Sigma Escalation:", "Hard Invalidation"))
    assert "Scenario A" in overview and "Scenario B" in overview
    assert "Invalidation A" in overview and "Invalidation B" in overview
    weekly["plan_status"] = "DOUBLE INVALIDATION — DRAWING BOARD"
    stand_down = panels.qf_horizon_overview_html(weekly)
    assert "DRAWING BOARD / STAND-DOWN" in stand_down
    assert "No new directional call until the next scheduled anchor" in stand_down
    assert "UTC" not in overview


def test_countertrend_scenario_b_is_capped_by_locked_higher_timeframe_structure():
    sim = {
        "available": True, "horizon": "4h", "origin": 100.0,
        "current_price": 100.0, "directional_regime": "bullish",
        "range_68": [90.0, 110.0], "range_95": [80.0, 120.0],
        "scenario_b_plan": {
            "direction": "BEARISH", "target": {"price": 90.0},
            "invalidation_b": {"above": 110.0},
            "trade_zone": {"low": 96.0, "high": 98.0},
        },
        "scenario_b_target": {"price": 90.0},
        "invalidation_b": {"above": 110.0},
    }
    weekly = {
        "available": True, "horizon": "1w", "directional_regime": "bullish",
        "structural_zones": {"support": {"low": 96.0, "high": 98.0}},
        "dealer_put_wall": 97.0,
    }
    locked_weekly = qf_horizons.json_safe_copy(weekly)

    view = qf_horizons.active_scenario_view(sim, "SCENARIO B ACTIVE", {"1w": weekly})

    assert view["higher_tf_bridge"]["classification"] == (
        "COUNTER-TREND MOVE INSIDE LOCKED HTF")
    assert view["higher_tf_bridge"]["parent_horizon"] == "1w"
    assert view["higher_tf_bridge"]["cap_zone"]["price"] == 98.0
    assert view["higher_tf_bridge"]["clamped_target_price"] == 98.0
    assert sim["scenario_b_target"]["price"] == 90.0
    assert weekly == locked_weekly


def test_daily_decision_is_plain_english_persisted_and_self_graded():
    from core import qf_selfaudit
    from core.store import Store

    market = _market()
    market.spot.last = 100_000.0
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("1d", now)
    bundle = {}
    for horizon in ("1M", "1w", "1d", "4h", "1h"):
        horizon_open, horizon_close = qf_horizons.window_bounds(horizon, now)
        bundle[horizon] = {
            "available": True, "horizon": horizon,
            "window_open_ms": horizon_open, "window_close_ms": horizon_close,
            "directional_regime": "bullish", "origin": 100_000.0,
            "exact_target_price": 102_000.0,
            "exact_target_time_ms": horizon_close,
            "projected_close": {"price": 101_000.0},
            "range_68": [95_000.0, 105_000.0],
            "scenario_a": {
                "direction": "BULLISH",
                "exact_target_price": 102_000.0,
                "invalidation": {"below": 94_000.0},
            },
            "invalidation": {"below": 94_000.0},
            "invalidation_a": {"below": 94_000.0},
            "plan_status": "SCENARIO A ACTIVE",
        }
    store = Store(":memory:")

    decision = qf_horizons.build_daily_decision(bundle, market, store, now)
    decision["window_open_ms"], decision["window_close_ms"] = opened, closed
    card = panels.qf_daily_decision_html(decision)

    assert decision["overall_bias"] == "Bullish"
    assert "A bullish move is active" in decision["roadmap"]
    assert "confirmed close below $94,000" in decision["roadmap"]
    assert "Today's overall bias" in card
    assert "GARCH" not in card and "sigma" not in card.lower()
    assert store.put_qf_daily_decision(opened, closed, now, decision)
    row = store.qf_daily_decision(opened)
    frame = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(24)],
        "open": [100_000.0] * 24, "high": [103_000.0] * 24,
        "low": [97_000.0] * 24, "close": [102_000.0] * 24,
    })
    outcome = qf_selfaudit.grade_daily_decision(row, {"1h": frame})

    assert outcome["verdict"] == "MET"
    assert store.score_qf_daily_decision(row["id"], outcome, closed)
    assert store.qf_daily_decisions(limit=1, scored_only=True)[0]["outcome"]["call_hit"]
    assert qf_horizons._decision_confluence_weights(store)
    store.close()


def test_horizon_monitor_is_silent_until_invalidation_then_keeps_locked_plan():
    from core import qf_alerts, qf_selfaudit
    from core.store import Store

    m = _market()
    store = Store(":memory:")
    now = 1_700_100_000_000
    open_ms, _ = qf_horizons.window_bounds("4h", now)
    row = qf_selfaudit.ensure_horizon_plan(store, m, "4h", open_ms)
    assert row is not None
    plan = row["payload"]
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [open_ms], "open": [plan["origin"]],
        "high": [plan["origin"]], "low": [plan["origin"]],
        "close": [plan["origin"]],
    })
    m.spot.last = (plan["projected_high"]["price"] + plan["projected_low"]["price"]) / 2
    events = qf_alerts.scheduled_horizon_events(store, m, open_ms + HOUR, None)
    assert not any("4h" in event.kind and "invalidated" in event.kind for event in events)
    assert all(event.dedup_key.endswith(":open") is False for event in events)
    assert store.qf_horizon_plan("4h", open_ms)["payload"]["origin"] == plan["origin"]

    invalidation = plan["invalidation_a"]
    m.spot.last = (invalidation["below"] - 0.01 if "below" in invalidation
                   else invalidation["above"] + 0.01)
    m.spot.frames["1h"].loc[0, "close"] = m.spot.last
    events = qf_alerts.scheduled_horizon_events(store, m, open_ms + HOUR, None)
    invalidations = [event for event in events if event.kind == "qf_horizon_4h_invalidated"]
    assert len(invalidations) == 1
    assert "Updated direction" in invalidations[0].headline
    active = store.qf_horizon_plan("4h", open_ms)
    assert active["status"] == "SCENARIO B ACTIVE"
    assert active["version"] == 0
    assert active["payload"] == plan
    repeat = qf_alerts.scheduled_horizon_events(store, m, open_ms + HOUR, None)
    assert not any(event.kind == "qf_horizon_4h_invalidated" for event in repeat)


def test_long_horizon_anchor_payloads_are_immutable_inside_the_window():
    from core import qf_selfaudit
    from core.store import Store

    store = Store(":memory:")
    m = _market()
    now = 1_700_100_000_000
    for horizon in ("1M", "1w", "1d"):
        opened, closed = qf_horizons.window_bounds(horizon, now)
        payload = {
            "available": True, "horizon": horizon,
            "scenario_a": {"direction": "BEARISH", "expected_close": 98_000},
            "scenario_b_plan": {"direction": "BULLISH", "expected_close": 102_000},
            "projected_high": {"price": 105_000, "t_ms": opened + 1},
            "projected_low": {"price": 95_000, "t_ms": opened + 2},
            "projected_close": {"price": 98_000, "t_ms": closed},
            "invalidation_a": {"above": 106_000},
            "invalidation_b": {"below": 94_000},
        }
        first = qf_selfaudit.ensure_horizon_plan(
            store, m, horizon, now, prebuilt_payload=payload)
        original = json.loads(json.dumps(first["payload"]))
        changed = {**payload, "scenario_a": {"direction": "BULLISH"}}
        second = qf_selfaudit.ensure_horizon_plan(
            store, m, horizon, now + HOUR, prebuilt_payload=changed)
        assert second["id"] == first["id"]
        assert second["version"] == first["version"] == 0
        assert second["status"] == "SCENARIO A ACTIVE"
        assert second["payload"] == original
        assert len(store.qf_horizon_plans(horizon, limit=10)) == 1
    store.close()


def test_double_invalidation_preserves_audit_and_creates_anchored_recovery(tmp_path, monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    monkeypatch.setattr(qf_selfaudit, "_default_memory_path", lambda: tmp_path / "trader_memory.json")
    m = _market()
    store = Store(":memory:")
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [opened, opened + HOUR],
        "open": [100.0, 94.0], "high": [101.0, 105.0],
        "low": [93.0, 94.0], "close": [94.0, 100.0],
    })
    payload = {
        "available": True, "horizon": "4h", "origin": 100.0,
        "projected_high": {"price": 105.0, "t_ms": opened + HOUR},
        "projected_low": {"price": 90.0, "t_ms": opened + 2 * HOUR},
        "projected_close": {"price": 98.0, "t_ms": closed},
        "invalidation": {"below": 95.0},
        "invalidation_a": {"below": 95.0},
        "invalidation_b": {"above": 110.0},
        "scenario_b_target": {"price": 80.0, "name": "projected_low"},
        "factor_attribution": {"factors": {"Momentum": {"score": -0.8}}},
    }
    store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload, status="SCENARIO A ACTIVE")

    m.spot.last = 94.0
    row, event = qf_selfaudit.monitor_horizon_plan(store, m, "4h", opened + HOUR)
    assert event == "INVALIDATED"
    assert row["status"] == "SCENARIO B ACTIVE"
    assert row["version"] == 0 and row["payload"] == payload

    m.spot.last = 111.0
    m.spot.frames["1h"].loc[1, "close"] = 111.0
    m.spot.frames["1h"].loc[1, "high"] = 111.0
    row, event = qf_selfaudit.monitor_horizon_plan(store, m, "4h", opened + 2 * HOUR)
    assert event == "DOUBLE INVALIDATION — DRAWING BOARD"
    assert row["status"] == "SCENARIO A ACTIVE"
    assert row["version"] == 1
    assert row["window_open_ms"] == opened
    assert row["payload"]["window_open_ms"] == opened
    assert row["payload"]["auto_recovery"]["failed_version"] == 0
    assert row["payload"]["origin"] is not None
    assert row["payload"]["exact_target_price"] is not None
    assert row["payload"]["scenario_b_target"]

    history = store.qf_horizon_plans("4h", limit=10)
    failed = next(item for item in history if item["version"] == 0)
    assert failed["status"] == "DOUBLE INVALIDATION — DRAWING BOARD"
    assert failed["scored_ms"] == opened + 2 * HOUR
    assert failed["payload"] == payload
    assert failed["outcome"]["double_invalidated"]
    assert failed["outcome"]["scenario_a_breach_ms"] == opened + HOUR
    assert failed["outcome"]["scenario_b_breach_ms"] == opened + 2 * HOUR
    assert failed["outcome"]["tail_velocity_capture"]["updated"]
    assert "rectification_summary" in failed["outcome"]
    assert store.qf_calibration_state("4h")["factor_multipliers"]["Momentum"] == 0.9
    assert round(store.qf_calibration_state("4h")["velocity_elasticity"], 4) == \
        failed["outcome"]["velocity_elasticity"]
    double_audit = next(item for item in store.qf_selfaudits("4h")
                        if item["source"] == "horizon_double")
    assert double_audit["outcome"]["double_invalidated"]
    memory = qf_selfaudit.load_memory(tmp_path / "trader_memory.json")
    memory_entry = next(item for item in memory["audit_entries"]
                        if item["entry_id"] == f"horizon-double:4h:{opened}:v0")
    assert memory_entry["details"]["failed_plan"] == payload
    assert memory_entry["details"]["postmortem"]["double_invalidated"]
    reanchor_alerts = store.market_alerts_keyed(
        f"qf-horizon:4h:{opened}:v1:DOUBLE_INVALIDATION_REANCHOR", limit=5)
    assert len(reanchor_alerts) == 1
    assert "re-anchor active" in reanchor_alerts[0]["headline"]
    qf_selfaudit.record_audit_lesson(summary="later routine lesson", root_cause="routine")
    retained = qf_selfaudit.load_memory(tmp_path / "trader_memory.json")
    assert any(item.get("entry_id") == memory_entry["entry_id"]
               for item in retained["audit_entries"])
    store.close()


def test_scenario_b_activation_queues_and_dispatches_one_complete_alert(monkeypatch):
    from core import pipeline, qf_alerts, qf_selfaudit
    from core.store import Store

    market = _market()
    store = Store(":memory:")
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    market.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [opened, opened + HOUR],
        "open": [100.0, 94.0], "high": [101.0, 100.0],
        "low": [94.0, 79.0], "close": [94.0, 80.0],
    })
    payload = {
        "available": True, "horizon": "4h", "origin": 100.0,
        "window_open_ms": opened, "window_close_ms": closed,
        "exact_target_price": 105.0,
        "projected_high": {"price": 110.0}, "projected_low": {"price": 80.0},
        "projected_close": {"price": 105.0},
        "range_68": [80.0, 110.0], "range_95": [70.0, 120.0],
        "invalidation": {"below": 95.0}, "invalidation_a": {"below": 95.0},
        "invalidation_b": {"above": 120.0},
        "scenario_b_target": {"price": 80.0, "name": "projected_low"},
        "scenario_b_plan": {
            "direction": "BEARISH", "target": {"price": 80.0, "name": "projected_low"},
            "expected_close": 85.0, "invalidation_b": {"above": 120.0},
            "trigger": {"condition": "invalidation_a breached",
                        "levels": {"below": 95.0}},
        },
    }
    store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload, status="SCENARIO A ACTIVE")
    market.spot.last = 94.0
    row, event = qf_selfaudit.monitor_horizon_plan(
        store, market, "4h", opened + HOUR)
    assert row["status"] == "SCENARIO B ACTIVE"
    assert event == "INVALIDATED"

    dispatched = []

    class FakeDispatcher:
        def __init__(self, _secrets):
            pass

        def send(self, events):
            dispatched.extend(events)
            return list(events), []

    monkeypatch.setattr(pipeline, "Dispatcher", FakeDispatcher)
    monkeypatch.setattr(pipeline, "market_events", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(qf_alerts, "run", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(qf_alerts, "scheduled_horizon_events", lambda *_args, **_kwargs: [])
    pipeline.market_alerts(store, market, {}, opened + HOUR, {}, True)

    assert len(dispatched) == 1
    alert = dispatched[0]
    assert alert.kind == "qf_scenario_b_active"
    assert alert.dedup_key == f"qf-horizon:4h:{opened}:v0:SCENARIO_B_ACTIVE"
    assert "4H SCENARIO B ACTIVE" in alert.headline
    assert "below $95.00" in alert.headline
    assert "at $94.00" in alert.headline
    assert "target $80.00" in alert.headline
    assert "above $120.00" in alert.headline
    assert "reversal zone $76.00–$84.00" in alert.headline

    market.spot.last = 80.0
    row, _ = qf_selfaudit.monitor_horizon_plan(
        store, market, "4h", opened + 2 * HOUR)
    assert row["status"] == "SCENARIO B TARGET HIT"
    assert row["outcome"]["scenario_b_activated_ms"] == opened + HOUR
    assert row["outcome"]["scenario_a_breach_ms"] == opened + HOUR
    store.update_qf_horizon_plan(
        row["id"], "CLOSED", opened + 4 * HOUR,
        {"scenario_b_activated_ms": None, "scenario_a_breach_ms": None,
         "verdict": "MET"}, score=True)
    closed_row = store.qf_horizon_plan("4h", opened)
    assert closed_row["outcome"]["scenario_b_activated_ms"] == opened + HOUR
    assert closed_row["outcome"]["scenario_a_breach_ms"] == opened + HOUR
    pipeline.market_alerts(store, market, {}, opened + 2 * HOUR, {}, True)
    assert len(dispatched) == 1
    alerts = store.market_alerts_keyed(f"qf-horizon:4h:{opened}:v0:", limit=10)
    assert len(alerts) == 1
    assert alerts[0]["notified"] == 1
    store.close()


def test_open_alerts_use_unique_store_keys_for_all_horizons():
    from core import qf_alerts, qf_selfaudit
    from core.store import Store

    m = _market()
    daily = _daily_plan()
    offsets = {"4h": 0, "1d": 0, "1w": 5 * 60_000, "1M": 10 * 60_000}
    for horizon, offset in offsets.items():
        store = Store(":memory:")
        anchor = qf_horizons.candle_open_ms(horizon, 1_700_100_000_000)
        fire_at = anchor + offset
        row = qf_selfaudit.ensure_horizon_plan(
            store, m, horizon, fire_at, daily if horizon == "1d" else None)
        assert row is not None
        events = qf_alerts.scheduled_horizon_events(
            store, m, fire_at, daily if horizon == "1d" else None)
        event = next(e for e in events if e.dedup_key == f"qf-horizon:{horizon}:{anchor}:open")
        assert "committed outlook · PKT" in event.headline
        if horizon in ("4h", "1d", "1w"):
            assert "one locked exact destination $" in event.headline
            assert "first touch $" not in event.headline
        else:
            assert "first touch $" in event.headline
        assert "expected close $" in event.headline
        assert "UTC" not in event.headline and " PKT" in event.headline
        assert "1. Primary Call:" in event.headline
        assert "2. Velocity & Sigma Escalation:" in event.headline
        assert "3. Hard Invalidation & Refresh Anchor:" in event.headline
        assert "alpha" not in event.headline.lower() and "beta" not in event.headline.lower()
        assert store.add_market_alert(fire_at, event.kind, event.dedup_key, event.headline) is not None
        assert store.add_market_alert(fire_at, event.kind, event.dedup_key, event.headline) is None


def test_horizon_close_reviews_fire_at_the_scheduled_close():
    from core import qf_alerts, qf_selfaudit
    from core.store import Store

    m = _market()
    daily = _daily_plan()
    for horizon in ("4h", "1d", "1w", "1M"):
        store = Store(":memory:")
        open_ms, close_ms = qf_horizons.window_bounds(horizon, 1_700_100_000_000)
        fire_at = close_ms if horizon == "4h" else close_ms - 5 * 60_000
        row = qf_selfaudit.ensure_horizon_plan(
            store, m, horizon, fire_at - 60_000 if horizon == "4h" else fire_at,
            daily if horizon == "1d" else None)
        assert row is not None
        payload = row["payload"]
        m.spot.last = (payload["projected_high"]["price"] + payload["projected_low"]["price"]) / 2
        events = qf_alerts.scheduled_horizon_events(
            store, m, fire_at, daily if horizon == "1d" else None)
        review = next(e for e in events if e.dedup_key == f"qf-horizon:{horizon}:{open_ms}:close")
        assert "review" in review.headline.lower()
        assert "\n" in review.headline
        assert "3. Hard Invalidation & Refresh Anchor:" in review.headline


def test_three_sigma_cascade_and_plain_schedules():
    sim = qf_horizons.build_horizon("4h", _market(), 1_700_100_000_000)
    assert sim["sigma3_up"] > sim["sigma2_up"] > sim["sigma1_up"]
    assert sim["sigma3_dn"] < sim["sigma2_dn"] < sim["sigma1_dn"]
    assert sim["volatility_tier"] in ("Low", "Moderate", "High", "Very High")

    weekly = qf_horizons.build_horizon("1w", _market(), 1_700_100_000_000)
    schedule = weekly["volatility_schedule"]["plain"]
    assert len(schedule) == 7
    assert all(not any(ch.isdigit() for ch in line) for line in schedule)
    assert all(line.split(" — ")[1] in ("Low", "Moderate", "High", "Very High") for line in schedule)

    baseline_market = _market()
    baseline = qf_horizons.build_horizon("1w", baseline_market, 1_700_100_000_000)
    event_time = baseline["timestamps"][0] + HOUR
    baseline_market.calendar = CalendarSnapshot(
        available=True, source="fixture",
        events=[{"title": "CPI", "country": "USD", "impact": "High", "time_ms": event_time}])
    with_event = qf_horizons.build_horizon("1w", baseline_market, 1_700_100_000_000)
    row = with_event["volatility_schedule"]["schedule"][0]
    tiers = ("Low", "Moderate", "High", "Very High")
    assert tiers.index(row["label"]) >= tiers.index(baseline["volatility_schedule"]["schedule"][0]["label"])
    assert row["reason"] == "high-impact macro event in this window"


def test_scheduled_horizon_alerts_are_plain_and_deduplicated():
    from core import qf_alerts
    m = _market()
    plan = _daily_plan()
    now = 1_700_000_000_000 - (1_700_000_000_000 % (4 * HOUR))
    events = qf_alerts.scheduled_horizon_events(None, m, now, plan)
    keys = [event.dedup_key for event in events]
    assert len(keys) == len(set(keys))
    assert all("GARCH" not in event.headline and "alpha" not in event.headline.lower()
               and "beta" not in event.headline.lower() for event in events)
    assert any("4h committed outlook" in event.headline for event in events)


def test_horizon_self_audit_grades_closed_window():
    from core import qf_selfaudit
    m = _market()
    now = 1_700_100_000_000
    sim = qf_horizons.build_horizon("4h", m, now)
    opened, closed = qf_horizons.window_bounds("4h", now)
    sim["created_ms"] = opened
    origin = sim["origin"]
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "open": [origin] * 4,
        "high": [origin * 1.02, origin * 1.03, origin * 1.04, origin * 1.05],
        "low": [origin * 0.98, origin * 0.97, origin * 0.96, origin * 0.95],
        "close": [origin, origin * 1.01, origin * 0.99, origin],
    })
    row = {
        "horizon": "4h",
        "window_open_ms": opened,
        "window_close_ms": closed,
        "payload": sim,
    }
    outcome = qf_selfaudit.grade_horizon_forecast(row, m.spot.frames)
    assert outcome is not None
    for key in ("direction_hit", "invalidation_held", "high_hit", "low_hit",
                "volatility_tier_hit"):
        assert isinstance(outcome[key], bool)


def test_horizon_grade_starts_at_window_open_and_uses_daily_monthly_candles():
    from core.qf_selfaudit import grade_horizon_forecast

    def frame(times, highs):
        return pd.DataFrame({"timestamp": times, "open": [100.0] * len(times),
                             "high": highs, "low": [90.0] * len(times),
                             "close": [100.0] * len(times)})

    hourly = frame([0, HOUR, 2 * HOUR, 3 * HOUR, 4 * HOUR, 5 * HOUR],
                   [900.0, 800.0, 110.0, 120.0, 130.0, 9_999.0])
    payload = {"created_ms": 2 * HOUR, "origin": 100.0, "regime": "neutral",
               "projected_high": {"price": 130.0}, "projected_low": {"price": 90.0},
               "invalidation": {"below": 80.0}}
    outcome = grade_horizon_forecast({"horizon": "4h", "window_open_ms": 0,
                                      "window_close_ms": 5 * HOUR, "created_ms": 2 * HOUR,
                                      "payload": payload}, {"1h": hourly})
    assert outcome["high"] == 900.0
    assert outcome["actual_start_ms"] == 0
    assert outcome["actual_end_ms"] == 5 * HOUR

    daily_times = [i * DAY for i in range(7)]
    daily = frame(daily_times, [900.0, 800.0, 110.0, 120.0, 130.0, 9_999.0, 8_888.0])
    weekly = frame([0, 7 * DAY], [50_000.0, 60_000.0])
    month_payload = {**payload, "created_ms": 2 * DAY, "exact_target_price": 115.0}
    month = grade_horizon_forecast({"horizon": "1M", "window_open_ms": 0,
                                    "window_close_ms": 5 * DAY, "created_ms": 2 * DAY,
                                    "payload": month_payload}, {"1d": daily, "1w": weekly})
    assert month["high"] == 900.0
    assert month["actual_start_ms"] == 0
    assert month["actual_end_ms"] == 5 * DAY
    assert month["exact_target_price"] == 115.0
    assert month["exact_target_touch_ms"] is not None
    assert month["scenario_a_hit"]


def test_direction_is_graded_against_origin_inside_the_68_percent_band():
    from core.qf_selfaudit import grade_horizon_forecast

    opened, closed = 10 * HOUR, 14 * HOUR
    frame = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "open": [100.0] * 4,
        "high": [102.0, 102.0, 102.0, 102.0],
        "low": [99.0, 99.0, 99.0, 99.0],
        "close": [100.5, 101.0, 100.8, 101.0],
    })
    payload = {
        "origin": 100.0, "directional_regime": "bullish",
        "projected_high": {"price": 110.0}, "projected_low": {"price": 90.0},
        "range_68": [90.0, 110.0], "invalidation": {},
    }

    outcome = grade_horizon_forecast({
        "horizon": "4h", "window_open_ms": opened,
        "window_close_ms": closed, "created_ms": opened + HOUR,
        "payload": payload,
    }, {"1h": frame})

    assert outcome["actual_direction"] == "BULLISH"
    assert outcome["direction_hit"] is True


def test_high_and_low_tolerance_rejects_overshoots_on_both_sides():
    from core.qf_selfaudit import grade_horizon_forecast

    opened, closed = 10 * HOUR, 14 * HOUR
    frame = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "open": [100.0] * 4, "high": [112.0] * 4, "low": [88.0] * 4,
        "close": [100.0] * 4,
    })
    payload = {
        "origin": 100.0, "directional_regime": "neutral",
        "projected_high": {"price": 110.0}, "projected_low": {"price": 90.0},
        "invalidation": {},
    }

    outcome = grade_horizon_forecast({
        "horizon": "4h", "window_open_ms": opened,
        "window_close_ms": closed, "payload": payload,
    }, {"1h": frame})

    assert outcome["high_hit"] is False
    assert outcome["low_hit"] is False


def test_horizon_plan_with_degenerate_range_is_not_stored():
    from core import qf_selfaudit
    from core.store import Store

    market = _market()
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    market.spot.frames["15m"] = pd.DataFrame({
        "timestamp": [opened], "open": [100.0], "high": [100.0],
        "low": [100.0], "close": [100.0],
    })
    payload = {
        "available": True, "origin": 100.0,
        "projected_high": {"price": 100.04}, "projected_low": {"price": 100.0},
    }
    store = Store(":memory:")

    row = qf_selfaudit.ensure_horizon_plan(
        store, market, "4h", now, prebuilt_payload=payload)

    assert row is None
    assert store.qf_horizon_plan("4h", opened) is None
    shifted_origin = {
        **payload, "origin": 103.0,
        "projected_high": {"price": 110.0}, "projected_low": {"price": 90.0},
    }
    assert qf_selfaudit.ensure_horizon_plan(
        store, market, "4h", now, prebuilt_payload=shifted_origin) is None
    assert store.qf_horizon_plan("4h", opened) is None
    store.close()


def test_cleanup_supersedes_broken_rows_and_resets_calibration_idempotently():
    from core import qf_selfaudit
    from core.store import Store

    store = Store(":memory:")
    opened, closed = 1_700_000_000_000, 1_700_014_400_000
    payload = {
        "origin": 100.0, "projected_high": {"price": 100.04},
        "projected_low": {"price": 100.0},
    }
    plan_id = store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload)
    legacy_id = store.put_qf_horizon_plan(
        "4h", opened + 2 * HOUR, closed + 2 * HOUR, opened + 3 * HOUR, 0,
        {"origin": 100.0, "projected_high": {"price": 110.0},
         "projected_low": {"price": 90.0}})
    store.put_qf_calibration_state("4h", {"Momentum": 1.4}, 1.1, 0.1, 1,
                                   "corrupted", velocity_elasticity=1.1)

    assert qf_selfaudit.cleanup_broken_audit_rows(store) == 2
    row = next(item for item in store.qf_horizon_plans("4h", 10)
               if item["id"] == plan_id)
    legacy = next(item for item in store.qf_horizon_plans("4h", 10)
                  if item["id"] == legacy_id)
    state = store.qf_calibration_state("4h")
    assert row["status"] == "SUPERSEDED"
    assert legacy["status"] == "SUPERSEDED"
    assert state["sigma_multiplier"] == 1.0
    assert state["drift_bias_adjustment"] == 0.0
    assert state["velocity_elasticity"] == 1.0
    assert qf_selfaudit.cleanup_broken_audit_rows(store) == 0
    store.close()


def test_daily_weekly_closed_forecasts_grade_exact_destination_and_update_kappa():
    from core.qf_audit_team import rectify
    from core.qf_selfaudit import grade_horizon_forecast

    now = 1_700_100_000_000
    daily_open, daily_close = qf_horizons.window_bounds("1d", now)
    daily_frame = pd.DataFrame({
        "timestamp": [daily_open + index * 4 * HOUR for index in range(6)],
        "open": [100.0, 101.0, 103.0, 105.0, 108.0, 109.0],
        "high": [101.0, 103.0, 105.0, 108.0, 110.0, 112.0],
        "low": [99.0, 100.0, 102.0, 104.0, 107.0, 108.0],
        "close": [101.0, 103.0, 105.0, 108.0, 109.0, 110.0],
    })
    daily_payload = {
        "created_ms": daily_open, "origin": 100.0,
        "exact_target_price": 110.0, "projected_close": {"price": 109.0},
        "projected_high": {"price": 115.0}, "projected_low": {"price": 90.0},
        "range_68": [90.0, 115.0], "directional_regime": "bullish",
        "invalidation": {"below": 80.0}, "projected_candle_ms": 4 * HOUR,
        "expected_step_sigma": 0.01,
    }
    daily_outcome = grade_horizon_forecast({
        "horizon": "1d", "window_open_ms": daily_open,
        "window_close_ms": daily_close, "created_ms": daily_open,
        "payload": daily_payload,
    }, {"4h": daily_frame})
    assert daily_outcome["exact_level_error_pct"] == 0.0
    assert daily_outcome["exact_target_touch_ms"] is not None
    assert daily_outcome["scenario_a_hit"]

    weekly_open, weekly_close = qf_horizons.window_bounds("1w", now)
    weekly_frame = pd.DataFrame({
        "timestamp": [weekly_open + index * DAY for index in range(7)],
        "open": [100.0] * 7,
        "high": [105.0, 107.0, 109.0, 112.0, 115.0, 118.0, 121.0],
        "low": [95.0, 96.0, 97.0, 98.0, 99.0, 100.0, 101.0],
        "close": [102.0, 104.0, 106.0, 110.0, 113.0, 116.0, 118.0],
    })
    weekly_payload = {
        "created_ms": weekly_open, "origin": 100.0,
        "exact_target_price": 120.0, "projected_close": {"price": 120.0},
        "projected_high": {"price": 125.0}, "projected_low": {"price": 90.0},
        "range_68": [90.0, 125.0], "directional_regime": "bullish",
        "weekly_invalidation": {"below": 80.0}, "projected_candle_ms": DAY,
        "expected_step_sigma": 0.01, "velocity_side": "UP",
        "sigma1_up": 110.0, "sigma3_up": 125.0,
    }
    weekly_outcome = grade_horizon_forecast({
        "horizon": "1w", "window_open_ms": weekly_open,
        "window_close_ms": weekly_close, "created_ms": weekly_open,
        "payload": weekly_payload,
    }, {"1d": weekly_frame})
    assert weekly_outcome["exact_level_error_pct"] == pytest.approx(-1.6667, abs=0.0001)
    assert weekly_outcome["exact_target_touch_ms"] is not None
    assert weekly_outcome["scenario_a_hit"]
    audit = rectify(None, "1w", weekly_payload, weekly_outcome, "CLOSED", weekly_close)
    assert audit["root_cause"] == "exact_destination_miss"
    assert audit["tail_velocity_capture"]["exact_level_capture_ratio"] == pytest.approx(0.9)
    assert 0.85 <= audit["velocity_elasticity"] < 1.0


def test_closed_four_hour_forecast_is_graded_against_exact_destination():
    from core.qf_audit_team import rectify
    from core.qf_selfaudit import grade_horizon_forecast

    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    hourly = pd.DataFrame({
        "timestamp": [opened + index * HOUR for index in range(4)],
        "open": [100.0, 100.5, 101.0, 102.0],
        "high": [101.0, 102.0, 103.0, 104.0],
        "low": [99.0, 100.0, 100.5, 101.0],
        "close": [100.5, 101.0, 102.0, 103.0],
    })
    payload = {
        "created_ms": opened, "origin": 100.0, "exact_target_price": 103.0,
        "projected_high": {"price": 105.0}, "projected_low": {"price": 98.0},
        "projected_close": {"price": 103.0}, "invalidation": {"below": 95.0},
        "directional_regime": "bullish", "velocity_side": "UP",
        "expected_step_sigma": 0.01, "projected_candle_ms": HOUR,
        "sigma1_up": 102.0, "sigma3_up": 105.0, "velocity_ratio": 1.2,
    }
    outcome = grade_horizon_forecast({
        "horizon": "4h", "window_open_ms": opened,
        "window_close_ms": closed, "created_ms": opened, "payload": payload,
    }, {"1h": hourly})
    assert outcome["exact_target_price"] == 103.0
    assert outcome["exact_level_error_pct"] == 0.0
    assert outcome["exact_target_touch_ms"] is not None

    audit = rectify(None, "4h", payload, outcome, "CLOSED", closed)
    assert audit["tail_velocity_capture"]["exact_level_capture_ratio"] == pytest.approx(1.0)
    assert audit["tail_velocity_capture"]["updated"]


def test_volatility_root_cause_uses_continuous_log_range_severity():
    from core.qf_audit_team import rectify

    audit = rectify(
        None, "4h",
        {"projected_high": {"price": 110.0}, "projected_low": {"price": 90.0}},
        {"actual_high": 111.0, "actual_low": 89.0, "close": 100.0,
         "actual_direction": "RANGE", "invalidation_held": True},
        "CLOSED", 1,
    )

    assert audit["root_cause"] == "volatility_underestimate"
    assert audit["volatility_range_log_ratio"] == pytest.approx(math.log(1.1), abs=1e-6)
    assert audit["volatility_range_severity"] == pytest.approx(
        math.tanh(math.log(1.1)), abs=1e-6)


def test_horizon_target_hit_status_is_permanent_after_pullback():
    from core import qf_selfaudit
    from core.store import Store

    m = _market()
    now = 1_700_100_000_000
    open_ms, close_ms = qf_horizons.window_bounds("4h", now)
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [open_ms, open_ms + HOUR, open_ms + 2 * HOUR],
        "open": [99.5, 100.0, 101.0], "high": [100.5, 102.0, 100.5],
        "low": [99.0, 99.5, 99.5], "close": [100.0, 101.0, 100.0],
    })
    payload = {"available": True, "horizon": "4h", "created_ms": open_ms,
               "origin": 100.0, "projected_high": {"price": 101.0},
               "projected_low": {"price": 90.0}, "invalidation": {"below": 1.0}}
    store = Store(":memory:")
    store.put_qf_horizon_plan("4h", open_ms, close_ms, open_ms, 0, payload)
    m.spot.last = 100.5

    row, invalidated = qf_selfaudit.monitor_horizon_plan(store, m, "4h", open_ms + 3 * HOUR)
    assert invalidated is None and row["status"] == "SCENARIO A TARGET HIT"
    target_hit_ms = row["target_hit_ms"]
    assert target_hit_ms == open_ms + 2 * HOUR
    m.spot.last = 100.0
    row, _ = qf_selfaudit.monitor_horizon_plan(store, m, "4h", open_ms + 3 * HOUR)
    assert row["status"] == "SCENARIO A TARGET HIT" and row["target_hit_ms"] == target_hit_ms
    stored = store.qf_horizon_plan("4h", open_ms)
    assert stored["status"] == "SCENARIO A TARGET HIT" and stored["target_hit_ms"] == target_hit_ms
    store.close()


def test_global_refresh_grades_and_latches_target_hit(monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    m = _market()
    now = 1_700_100_000_000
    open_ms, close_ms = qf_horizons.window_bounds("4h", now)
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [open_ms, open_ms + HOUR, open_ms + 2 * HOUR],
        "open": [99.5, 100.0, 101.0], "high": [100.5, 102.0, 100.5],
        "low": [99.0, 99.5, 99.5], "close": [100.0, 101.0, 100.0],
    })
    m.spot.last = 100.5
    store = Store(":memory:")
    store.put_qf_horizon_plan(
        "4h", open_ms, close_ms, open_ms, 0,
        {"available": True, "horizon": "4h", "created_ms": open_ms,
         "origin": 100.0, "projected_high": {"price": 101.0},
         "projected_low": {"price": 90.0}, "invalidation": {"below": 1.0}})
    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", lambda *args, **kwargs: {})

    qf_selfaudit.persist_and_grade(store, m, open_ms + 3 * HOUR)

    row = store.qf_horizon_plan("4h", open_ms)
    assert row["status"] == "SCENARIO A TARGET HIT"
    assert row["target_hit_ms"] == open_ms + 2 * HOUR
    store.close()


def test_refresh_grades_expired_horizon_before_creating_new_anchors(monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    now = 1_700_100_000_000
    open_ms, close_ms = qf_horizons.window_bounds("4h", now)
    m = _market()
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [open_ms + i * HOUR for i in range(4)],
        "open": [100.0] * 4, "high": [102.0] * 4,
        "low": [98.0] * 4, "close": [100.0] * 4,
    })
    store = Store(":memory:")
    payload = {
        "available": True, "horizon": "4h", "created_ms": open_ms,
        "origin": 100.0, "directional_regime": "bullish", "volatility_tier": "Low",
        "projected_high": {"price": 105.0}, "projected_low": {"price": 95.0},
        "projected_close": {"price": 104.0}, "invalidation": {"below": 90.0},
    }
    plan_id = store.put_qf_horizon_plan("4h", open_ms, close_ms, open_ms, 0, payload)

    def assert_graded_before_new_bundle(*_args, **_kwargs):
        assert store.qf_horizon_plan("4h", open_ms)["scored_ms"] is not None
        return {}

    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", assert_graded_before_new_bundle)
    monkeypatch.setattr(qf_selfaudit, "record_audit_lesson", lambda **_kwargs: None)

    result = qf_selfaudit.persist_and_grade(store, m, close_ms)

    graded = store.qf_horizon_plan("4h", open_ms)
    assert result["graded"] == [plan_id]
    assert graded["outcome"]["verdict"] == "MISSED"
    assert graded["outcome"]["root_cause"]
    audit = store.qf_selfaudits(horizon="4h", limit=1)[0]
    assert audit["outcome"]["verdict"] == "MISSED"
    store.close()


def test_audit_team_rectifies_factor_sigma_and_drift_after_miss(monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    store = Store(":memory:")
    m = _market()
    now = 1_700_100_000_000
    opened, closed = qf_horizons.window_bounds("4h", now)
    m.spot.frames["1h"] = pd.DataFrame({
        "timestamp": [opened + i * HOUR for i in range(4)],
        "open": [100.0, 101.0, 103.0, 107.0],
        "high": [112.0, 112.0, 112.0, 112.0],
        "low": [98.0, 98.0, 98.0, 98.0],
        "close": [101.0, 103.0, 107.0, 110.0],
    })
    payload = {
        "available": True, "horizon": "4h", "created_ms": opened,
        "window_open_ms": opened, "window_close_ms": closed, "origin": 100.0,
        "directional_regime": "bearish", "volatility_tier": "Low",
        "projected_high": {"price": 105.0, "t_ms": opened + HOUR},
        "projected_low": {"price": 95.0, "t_ms": opened + 2 * HOUR},
        "projected_close": {"price": 98.0, "t_ms": closed},
        "range_68": [95.0, 105.0], "invalidation": {"above": 120.0},
        "invalidation_a": {"above": 120.0},
        "invalidation_b": {"below": 90.0},
        "factor_attribution": {"factors": {
            "Momentum": {"score": -0.8},
            "Taker Delta": {"score": 0.5},
        }},
    }
    plan_id = store.put_qf_horizon_plan(
        "4h", opened, closed, opened, 0, payload, status="SCENARIO A ACTIVE")
    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", lambda *_args, **_kwargs: {})

    result = qf_selfaudit.persist_and_grade(store, m, closed)

    assert result["graded"] == [plan_id]
    state = store.qf_calibration_state("4h")
    assert state["factor_multipliers"]["Momentum"] == 0.9
    assert state["factor_multipliers"]["Taker Delta"] == 1.1
    assert state["sigma_multiplier"] == 1.08
    assert state["drift_bias_adjustment"] == 0.15
    assert 0.85 <= state["velocity_elasticity"] <= 1.15
    audit = store.qf_selfaudits("4h", limit=1)[0]["outcome"]
    expected = (
        "Reduced Momentum weight 1.00x -> 0.90x, "
        "Increased Taker Delta weight 1.00x -> 1.10x, "
        "widened Sigma 1.00x -> 1.08x, shifted Drift Bias +0.00 -> +0.15, "
        f"updated velocity elasticity 1.000x -> {state['velocity_elasticity']:.3f}x")
    assert audit["root_cause"] == "volatility_underestimate"
    assert audit["rectification_summary"] == expected
    assert state["rectification_summary"] == expected
    assert qf_selfaudit.get_calibrated_sigma_multiplier(
        store, "4h")["factor_weight_multipliers"] == state["factor_multipliers"]
    original_factor_scores = qf_horizons._factor_scores
    captured_multipliers = {}

    def capture_factor_weights(df, market, spec, iv_skew, volume, multipliers=None,
                               gamma=None):
        captured_multipliers.update(multipliers or {})
        return original_factor_scores(
            df, market, spec, iv_skew, volume, multipliers, gamma)

    monkeypatch.setattr(qf_horizons, "_factor_scores", capture_factor_weights)
    next_anchor = qf_horizons.build_horizon("4h", m, closed + 1, store=store)
    assert next_anchor["factor_attribution"]["factors"]["Momentum"]["weight_multiplier"] == 0.9
    assert captured_multipliers == state["factor_multipliers"]
    store.close()


def test_calibrated_sigma_multiplier_adapts_and_stays_bounded():
    from core.qf_selfaudit import get_calibrated_sigma_multiplier
    from core.store import Store

    store = Store(":memory:")

    def add_rows(horizon, ratios):
        for index, ratio in enumerate(ratios):
            store.put_qf_selfaudit(
                "horizon", horizon, index + 1, 0, index + 1,
                {"actual_high": 100 + 50 * ratio, "actual_low": 100 - 50 * ratio,
                 "projected_high": 150, "projected_low": 50}, "graded")

    add_rows("4h", [1.1, 1.2, 1.3])
    add_rows("1d", [0.5, 0.6])
    add_rows("1w", [2.0, 1.8, 1.6])

    assert get_calibrated_sigma_multiplier(store, "4h")["sigma_multiplier"] == 1.1266
    assert get_calibrated_sigma_multiplier(store, "1d")["sigma_multiplier"] == 0.85
    assert get_calibrated_sigma_multiplier(store, "1w")["sigma_multiplier"] == 1.15
    store.close()


def test_sigma_calibration_converges_to_neutral_for_matched_simulated_paths():
    from core.qf_audit_team import rectify
    from core.store import Store

    store = Store(":memory:")
    store.put_qf_calibration_state("4h", {}, 1.15, 0.0, 1, "seed")
    for now_ms in range(2, 32):
        prior_sigma = store.qf_calibration_state("4h")["sigma_multiplier"]
        width = 100.0 * prior_sigma
        payload = {
            "origin": 100.0, "projected_high": {"price": 100.0 + width / 2},
            "projected_low": {"price": 100.0 - width / 2},
            "range_68": [100.0 - width / 2, 100.0 + width / 2],
        }
        rectify(
            store, "4h", payload,
            {"actual_high": 150.0, "actual_low": 50.0, "close": 100.0,
             "actual_direction": "RANGE", "invalidation_held": True},
            "CLOSED", now_ms,
        )

    assert store.qf_calibration_state("4h")["sigma_multiplier"] == pytest.approx(
        1.0, abs=0.002)
    store.close()


def test_repeated_closed_window_misses_keep_rails_and_locked_plans(monkeypatch):
    from core import qf_selfaudit
    from core.qf_audit_team import (
        DRIFT_MAX,
        DRIFT_MIN,
        SIGMA_MAX,
        SIGMA_MIN,
        VELOCITY_ELASTICITY_MAX,
        VELOCITY_ELASTICITY_MIN,
    )
    from core.store import Store

    store = Store(":memory:")
    store.put_qf_calibration_state(
        "4h", {}, 10.0, -10.0, 1, "legacy out-of-rail state",
        velocity_elasticity=10.0)
    monkeypatch.setattr(qf_selfaudit, "record_audit_lesson", lambda **_kwargs: None)
    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", lambda *_args, **_kwargs: {})

    opened = 1_700_000_000_000
    windows = 30
    close_ms = opened + windows * 4 * HOUR
    rows = []
    locked_payloads = {}
    for index in range(windows):
        window_open = opened + index * 4 * HOUR
        window_close = window_open + 4 * HOUR
        payload = {
            "available": True,
            "horizon": "4h",
            "created_ms": window_open,
            "window_open_ms": window_open,
            "window_close_ms": window_close,
            "origin": 100.0,
            "directional_regime": "bullish",
            "volatility_tier": "Low",
            "exact_target_price": 101.0,
            "projected_high": {"price": 102.0},
            "projected_low": {"price": 98.0},
            "projected_close": {"price": 100.0},
        }
        store.put_qf_horizon_plan(
            "4h", window_open, window_close, window_open, 0, payload)
        locked_payloads[window_open] = payload
        for bar in range(4):
            rows.append({
                "timestamp": window_open + bar * HOUR,
                "open": 100.0,
                "high": 2_000.0,
                "low": 1.0,
                "close": 2_000.0,
            })

    market = _market()
    market.spot.frames = {"1h": pd.DataFrame(rows)}
    result = qf_selfaudit.persist_and_grade(store, market, close_ms)

    assert len(result["graded"]) == windows
    state = store.qf_calibration_state("4h")
    assert SIGMA_MIN <= state["sigma_multiplier"] <= SIGMA_MAX
    assert DRIFT_MIN <= state["drift_bias_adjustment"] <= DRIFT_MAX
    assert VELOCITY_ELASTICITY_MIN <= state["velocity_elasticity"] <= \
        VELOCITY_ELASTICITY_MAX

    audits = store.qf_selfaudits("4h", limit=windows)
    required = {
        "horizon", "window_open_ms", "origin", "locked_exact_target",
        "projected_high", "projected_low", "projected_close",
        "realized_high", "realized_low", "realized_close", "verdict", "root_cause",
    }
    assert len(audits) == windows
    for audit in audits:
        outcome = audit["outcome"]
        assert required <= outcome.keys()
        assert outcome["verdict"] in {"MET", "MISSED", "INVALIDATED"}
        plan = store.qf_horizon_plan("4h", outcome["window_open_ms"])
        assert plan["payload"] == locked_payloads[outcome["window_open_ms"]]
    store.close()


def test_one_closed_window_adapts_sigma_and_directional_drift():
    from core.qf_selfaudit import get_calibrated_sigma_multiplier
    from core.store import Store

    store = Store(":memory:")
    store.put_qf_selfaudit(
        "horizon", "4h", 1, 0, 1,
        {"actual_high": 160.0, "actual_low": 40.0,
         "projected_high": 150.0, "projected_low": 50.0,
         "actual_close": 106.0, "projected_close": 100.0}, "graded")

    calibration = get_calibrated_sigma_multiplier(store, "4h")
    assert calibration["sigma_multiplier"] == 1.05
    assert calibration["drift_bias_adjustment"] == 0.015
    assert calibration["samples"] == 1
    store.close()


def test_horizon_bundle_uses_calibration_and_pkt_projected_closes():
    from core.qf_selfaudit import get_calibrated_sigma_multiplier
    from core.store import Store

    store = Store(":memory:")
    for horizon in ("1h", "4h", "1d", "1w", "1M"):
        for index in range(3):
            store.put_qf_selfaudit(
                "horizon", horizon, index + 1, 0, index + 1,
                {"actual_high": 160.0, "actual_low": 40.0,
                 "projected_high": 150.0, "projected_low": 50.0}, "graded")

    bundle = qf_horizons.build_horizon_bundle(
        _market(), 1_700_100_000_000, _daily_plan(), store=store)

    assert set(bundle) == {"1h", "4h", "1d", "1w", "1M"}
    for horizon, sim in bundle.items():
        assert sim["historical_sigma_multiplier"] == get_calibrated_sigma_multiplier(
            store, horizon)["sigma_multiplier"]
        assert sim["historical_sigma_multiplier"] == 1.1156
        assert sim["sigma_calibration_multiplier"] == sim["effective_sigma_mult"]
        assert sim["projected_close"]["price"] == sim["projected_candles"][-1]["close"]
        assert sim["projected_close"]["price"] > sim["projected_low"]["price"]
        assert sim["projected_close"]["price"] < sim["projected_high"]["price"]
        assert sim["projected_close"]["price"] > 0
        assert all("UTC" not in row["step"] and "PKT" in row["step"]
                   for row in sim["step_breakdown"])
    audit_html = panels.qf_horizon_audit_html({
        "windows": 3, "direction_hit": 2, "invalidation_held": 2,
        "high_hit": 1, "low_hit": 2, "volatility_tier_hit": 2,
        "scenario_a_hits": 1, "scenario_b_recoveries": 1, "double_failures": 1,
        "rectification_summary": "Reduced Momentum weight 1.00x -> 0.90x",
        "calibration_multiplier": 1.2, "drift_bias_adjustment": 0.025,
        "velocity_elasticity": 0.75, "velocity_expansion_factor": 1.3,
        "htf_clamp_weight": 0.42, "effective_sigma_mult": 1.15,
        "latest_verdict": "MISSED", "root_cause": "Close missed by 0.8%.",
        "logbook": [{
            "lesson": "Momentum was wrong",
            "outcome": {"root_cause": "bearish_drift_overshoot",
                        "rectification_summary": "Reduced Momentum weight 1.00x -> 0.90x"},
        }],
    })
    assert "Active sigma multiplier" in audit_html and "×1.20" in audit_html
    assert "Drift bias adjustment" in audit_html and "+0.025" in audit_html
    assert "✗ MISSED" in audit_html and "Close missed by 0.8%." in audit_html
    assert "Direction hits" in audit_html and "2/3" in audit_html
    assert "Scenario A Hit %" in audit_html and "Scenario B Recovery %" in audit_html
    assert "Double Failures" in audit_html
    assert "Velocity elasticity κ" in audit_html and "0.750" in audit_html
    assert "Velocity tail Eᵥ" in audit_html and "1.300" in audit_html
    assert "HTF clamp weight" in audit_html and "0.420" in audit_html
    assert "Effective sigma μ" in audit_html and "1.150" in audit_html
    assert "Mistake diagnosis" in audit_html and "Audit Team rectification" in audit_html
    store.close()


def test_range_projected_close_comes_from_final_candle():
    plan = _daily_plan()
    plan["regime"] = "neutral"

    sim = qf_horizons.build_horizon("1d", _market(), plan["created_ms"], plan)

    projected_close = sim["projected_close"]["price"]
    assert projected_close == sim["projected_candles"][-1]["close"]
    assert sim["exact_target_price"] == projected_close


def test_horizon_grade_persists_scorecard_metrics_and_sequence(monkeypatch):
    from core import qf_selfaudit
    from core.store import Store

    open_ms, close_ms = HOUR, 5 * HOUR
    frame = pd.DataFrame({
        "timestamp": [open_ms, 2 * HOUR, 3 * HOUR, 4 * HOUR],
        "open": [100.0, 100.0, 102.0, 99.0],
        "high": [104.0, 106.0, 103.0, 103.0],
        "low": [99.0, 98.0, 94.0, 99.0],
        "close": [100.0, 102.0, 99.0, 101.0],
    })
    payload = {
        "available": True, "horizon": "4h", "created_ms": open_ms,
        "origin": 100.0, "directional_regime": "neutral", "volatility_tier": "Low",
        "projected_high": {"price": 105.0}, "projected_low": {"price": 95.0},
        "projected_close": {"price": 102.0}, "range_68": [96.0, 104.0],
        "invalidation": {"below": 90.0, "above": 110.0},
        "path_sequence": {
            "first_target": {"name": "projected_high", "price": 105.0},
            "second_target": {"name": "projected_low", "price": 95.0},
        },
    }
    store = Store(":memory:")
    store.put_qf_horizon_plan("4h", open_ms, close_ms, open_ms, 0, payload)
    m = _market()
    m.spot.frames["1h"] = frame
    monkeypatch.setattr(qf_selfaudit, "record_audit_lesson", lambda **_kwargs: None)
    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", lambda *_args, **_kwargs: {})

    result = qf_selfaudit.persist_and_grade(store, m, close_ms + 1)

    assert result["graded"]
    row = store.qf_selfaudits(horizon="4h")[0]
    outcome = row["outcome"]
    expected = {
        "direction_hit", "high_hit_0_5pct", "low_hit_0_5pct",
        "high_error_usd", "high_error_pct", "low_error_usd", "low_error_pct",
        "close_error_usd", "close_error_pct", "sequence_hit",
        "volatility_tier_hit", "target_hit_ms", "lesson",
    }
    assert expected.issubset(outcome)
    assert outcome["direction_hit"] is True
    assert outcome["high_hit_0_5pct"] is False and outcome["low_hit_0_5pct"] is False
    assert outcome["high_error_usd"] == 1.0 and outcome["low_error_usd"] == -1.0
    assert outcome["close_error_usd"] == -1.0 and outcome["close_error_pct"] < 0
    assert outcome["sequence_hit"] is True
    assert outcome["first_target_touch_ms"] < outcome["second_target_touch_ms"]
    assert outcome["target_hit_ms"] is not None
    assert row["lesson"] == outcome["lesson"]
    graded = store.qf_horizon_plan("4h", open_ms)
    assert graded["status"] == "SCENARIO A TARGET HIT"
    assert graded["target_hit_ms"] == outcome["target_hit_ms"]
    store.close()
