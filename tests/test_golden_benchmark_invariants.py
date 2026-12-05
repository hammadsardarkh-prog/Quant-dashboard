"""Regression locks for the golden Quant Forecast candle-path mathematics."""

import pytest

from core import qf_horizons
from tests.test_qf_horizons import _market


NOW_MS = 1_700_100_000_000
HORIZONS = ("4h", "1d", "1w", "1M")


def _directional_bundle(monkeypatch, direction: str) -> dict:
    score = 0.6 if direction == "bullish" else -0.6
    side = "UP" if direction == "bullish" else "DOWN"

    def fixed_factors(_df, _market, *_args):
        return {
            name: {
                "score": score,
                "contribution": score / len(qf_horizons.FACTOR_WEIGHTS),
            }
            for name in qf_horizons.FACTOR_WEIGHTS
        }

    def fixed_velocity(_df, _spec, *_args):
        return {
            "velocity_ratio": 1.4,
            "velocity_side": side,
            "live_step_velocity": 0.02,
            "expected_step_sigma": 0.01,
            "active_sigma_band": "1.67σ",
            "velocity_expansion_factor": 1.2,
        }

    monkeypatch.setattr(qf_horizons, "_factor_scores", fixed_factors)
    monkeypatch.setattr(qf_horizons, "_velocity_metrics", fixed_velocity)
    return qf_horizons.build_horizon_bundle(_market(), NOW_MS)


@pytest.mark.parametrize("direction", ("bearish", "bullish"))
def test_golden_benchmark_mathematical_invariants(monkeypatch, direction):
    bundle = _directional_bundle(monkeypatch, direction)
    assert set(HORIZONS) <= bundle.keys()

    for horizon in HORIZONS:
        sim = bundle[horizon]
        assert sim["available"], f"{horizon} forecast is unavailable"
        origin = sim["origin"]
        candles = sim["projected_candles"]
        assert candles, f"{horizon} forecast has no projected candles"

        # Every projected step begins at the preceding step's exact close.
        for index in range(1, len(candles)):
            assert abs(candles[index]["open"] - candles[index - 1]["close"]) <= 0.01, (
                f"{horizon} step {index} is not chained to the previous close")

        # BTC-scale candles need meaningful, non-degenerate volatility wicks.
        for index, candle in enumerate(candles):
            assert candle["high"] > candle["low"], f"{horizon} candle {index} is degenerate"
            assert (candle["high"] - candle["low"]) / origin >= 0.0015, (
                f"{horizon} candle {index} wick range is below the BTC volatility floor")

        assert abs(sim["net_drift"]) > 0, f"{horizon} test scenario has no directional drift"
        max_step_excursion = max(abs(candle["close"] - origin) for candle in candles)
        assert abs(candles[-1]["close"] - origin) > 0.25 * max_step_excursion, (
            f"{horizon} final close snapped back toward its origin")

        final_close = candles[-1]["close"]
        assert sim["projected_close"]["price"] == sim["exact_target_price"] == final_close, (
            f"{horizon} target and projected close are not single-sourced")
        if sim["projected_close"]["price"] < origin:
            assert sim["directional_regime"] == "bearish", (
                f"{horizon} bearish close disagrees with directional regime")
            assert sim["primary_target_side"] == "DOWN", (
                f"{horizon} bearish close disagrees with primary target side")
            active_invalidation = "above"
        else:
            assert sim["projected_close"]["price"] > origin, (
                f"{horizon} projected close has no directional sign")
            assert sim["directional_regime"] == "bullish", (
                f"{horizon} bullish close disagrees with directional regime")
            assert sim["primary_target_side"] == "UP", (
                f"{horizon} bullish close disagrees with primary target side")
            active_invalidation = "below"
        assert set(sim["invalidation"]) == {active_invalidation}, (
            f"{horizon} invalidation is not single-sided for the projected direction")
