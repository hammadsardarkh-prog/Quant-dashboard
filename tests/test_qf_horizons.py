import math

import numpy as np
import pandas as pd

from core import qf_horizons
from core.data.types import (
    FuturesSnapshot,
    MarketSnapshot,
    OptionsSnapshot,
    SentimentSnapshot,
    SpotSnapshot,
    TakerFlowSnapshot,
)
from ui import panels
from ui.charts import build_qf_chart_html


HOUR = 3_600_000
DAY = 24 * HOUR


def _frame(count: int, bar_ms: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = np.arange(count, dtype=np.int64) * bar_ms + 1_700_000_000_000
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
    for horizon in ("4h", "1w", "1M"):
        sim = qf_horizons.build_horizon(horizon, m, 1_700_100_000_000)
        assert sim["available"], sim
        assert sim["horizon"] == horizon
        assert len(sim["trajectory"]) == qf_horizons.HORIZONS[horizon].steps
        assert len(sim["band68_low"]) == len(sim["trajectory"])
        assert len(sim["band95_low"]) == len(sim["trajectory"])
        assert sim["iv_ann"] is not None
        assert sim["rv_ann"] is not None
        assert 0.0 <= sim["net_drift"] <= 1.0 or -1.0 <= sim["net_drift"] <= 0.0
        for lv in sim["level_odds"]:
            assert 0.0 <= lv["p_touch"] <= 1.0


def test_daily_horizon_delegates_without_replacing_store_plan():
    m = _market()
    plan = _daily_plan()
    sim = qf_horizons.build_horizon("1d", m, plan["created_ms"] + 1000, plan)
    assert sim["available"]
    assert sim["delegated"] is True
    assert sim["daily_plan"]["origin"] == plan["origin"]
    assert sim["projected_high"]["price"] == plan["projected_high"]["price"]
    assert plan["version"] == 0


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
    html = build_qf_chart_html(sim, _market().spot.frames["15m"])
    assert "LightweightCharts" in html
    assert "__PAYLOAD__" not in html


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
        for candle_row in candles:
            assert candle_row["low"] <= min(candle_row["open"], candle_row["close"])
            assert candle_row["high"] >= max(candle_row["open"], candle_row["close"])
    month = qf_horizons.build_horizon("1M", m, 1_700_100_000_000)
    assert month["projected_candle"] == "1w"
    assert 4 <= len(month["projected_candles"]) <= 5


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
    assert any("4-HOUR OUTLOOK" in event.headline for event in events)


def test_horizon_self_audit_grades_closed_window():
    from core import qf_selfaudit
    m = _market()
    sim = qf_horizons.build_horizon("4h", m, 1_700_100_000_000)
    row = {
        "horizon": "4h",
        "window_open_ms": sim["window_open_ms"],
        "window_close_ms": sim["window_close_ms"],
        "payload": sim,
    }
    outcome = qf_selfaudit.grade_horizon_forecast(row, m.spot.frames)
    assert outcome is not None
    for key in ("direction_hit", "invalidation_held", "high_hit", "low_hit",
                "volatility_tier_hit"):
        assert isinstance(outcome[key], bool)
