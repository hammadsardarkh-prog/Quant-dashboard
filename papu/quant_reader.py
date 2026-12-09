"""Read-only consumer of Quant Forecast horizon plans and audits."""
from __future__ import annotations

import math
from datetime import datetime, timezone

HORIZONS = ("1M", "1w", "1d", "4h", "1h")
PKT_OFFSET_MS = 5 * 60 * 60 * 1000
HOUR_MS = 3_600_000


def _pkt(t_ms) -> str | None:
    if t_ms is None:
        return None
    return datetime.fromtimestamp((int(t_ms) + PKT_OFFSET_MS) / 1000,
                                  timezone.utc).strftime("%Y-%m-%d %H:%M PKT")


def _targets(sim: dict) -> dict:
    scenario_a = sim.get("scenario_a") or {}
    scenario_b = sim.get("scenario_b_plan") or {}
    sequence = sim.get("path_sequence") or {}
    a_targets = {
        "first": scenario_a.get("first_target") or sequence.get("first_target") or {},
        "second": scenario_a.get("second_target") or sequence.get("second_target") or {},
    }
    b_target = (scenario_b.get("target") or sim.get("scenario_b_target") or {})
    return {
        "scenario_a": a_targets,
        "scenario_b": b_target,
        "scenario_a_direction": scenario_a.get("direction"),
        "scenario_b_direction": scenario_b.get("direction"),
        "pkt": {
            "scenario_a_first": _pkt(a_targets["first"].get("t_ms")),
            "scenario_a_second": _pkt(a_targets["second"].get("t_ms")),
            "scenario_b": _pkt(b_target.get("t_ms")),
            "projected_high": _pkt((sim.get("projected_high") or {}).get("t_ms")),
            "projected_low": _pkt((sim.get("projected_low") or {}).get("t_ms")),
            "projected_close": _pkt((sim.get("projected_close") or {}).get("t_ms")),
        },
    }


def _drift_summary(audits: dict) -> dict:
    totals = {"high_misses": 0, "low_misses": 0, "volatility_tier_misses": 0,
              "observations": 0}
    flags = []
    for horizon, audit in audits.items():
        horizon_counts = {"high_misses": 0, "low_misses": 0, "volatility_tier_misses": 0}
        for row in audit.get("logbook") or []:
            outcome = row.get("outcome") or {}
            totals["observations"] += 1
            if outcome.get("high_hit") is False:
                totals["high_misses"] += 1
                horizon_counts["high_misses"] += 1
            if outcome.get("low_hit") is False:
                totals["low_misses"] += 1
                horizon_counts["low_misses"] += 1
            if outcome.get("volatility_tier_hit") is False:
                totals["volatility_tier_misses"] += 1
                horizon_counts["volatility_tier_misses"] += 1
        for key, label in (("high_misses", "repeated projected-high misses"),
                           ("low_misses", "repeated projected-low misses"),
                           ("volatility_tier_misses", "repeated volatility-tier mismatches")):
            if horizon_counts[key] >= 2:
                flags.append(f"{horizon}: {label}")
    return {**totals, "flags": flags}


def _live_market_context(m, now_ms: int) -> dict:
    spot = getattr(getattr(m, "spot", None), "last", None)
    try:
        spot = float(spot) if spot is not None and math.isfinite(float(spot)) else None
    except (TypeError, ValueError):
        spot = None

    momentum_12h_pct = None
    realized_range_24h_pct = None
    frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
    hourly = frames.get("1h") if hasattr(frames, "get") else None
    if hourly is not None and not hourly.empty:
        timestamps = hourly["timestamp"].astype("int64")
        observed = hourly.loc[timestamps <= int(now_ms)]
        if not observed.empty:
            recent = observed.loc[
                observed["timestamp"].astype("int64") >= int(now_ms) - 24 * HOUR_MS]
            prior = observed.loc[
                observed["timestamp"].astype("int64") <= int(now_ms) - 12 * HOUR_MS]
            if spot is not None and not prior.empty:
                prior_close = float(prior["close"].astype(float).iloc[-1])
                if prior_close > 0 and math.isfinite(prior_close):
                    momentum_12h_pct = (spot / prior_close - 1.0) * 100.0
            if spot is not None and spot > 0 and not recent.empty:
                observed_high = float(recent["high"].astype(float).max())
                observed_low = float(recent["low"].astype(float).min())
                if math.isfinite(observed_high) and math.isfinite(observed_low):
                    realized_range_24h_pct = (
                        (observed_high - observed_low) / spot * 100.0)
    return {
        "spot_price": spot,
        "momentum_12h_pct": momentum_12h_pct,
        "realized_range_24h_pct": realized_range_24h_pct,
    }


def _finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _quantitative_shape(sim: dict, live_spot: float | None) -> dict:
    """Derive live sigma tests and the first projected band touch from a fresh QF path."""
    origin = _finite(sim.get("origin"))
    band_1 = (sim.get("range_68") or [])
    band_2 = (sim.get("range_95") or [])
    if len(band_1) < 2:
        band_1 = [sim.get("sigma1_dn"), sim.get("sigma1_up")]
    if len(band_2) < 2:
        band_2 = [sim.get("sigma2_dn"), sim.get("sigma2_up")]
    lower_1, upper_1 = (_finite(value) for value in band_1[:2])
    lower_2, upper_2 = (_finite(value) for value in band_2[:2])

    def interpolate(one, two):
        if origin is None or one is None or two is None:
            return None
        return origin + 1.5 * (two - origin) / 2.0

    levels = {
        "-2σ": lower_2,
        "-1.5σ": interpolate(lower_1, lower_2),
        "-1σ": lower_1,
        "+1σ": upper_1,
        "+1.5σ": interpolate(upper_1, upper_2),
        "+2σ": upper_2,
    }
    current_test = {"side": None, "level": "unavailable", "price": live_spot}
    if live_spot is not None and origin is not None:
        side = "+" if live_spot >= origin else "-"
        one = levels[f"{side}1σ"]
        two = levels[f"{side}2σ"]
        one_half = levels[f"{side}1.5σ"]
        distance = abs(live_spot - origin)
        one_distance = abs(one - origin) if one is not None else 0.0
        two_distance = abs(two - origin) if two is not None else float("inf")
        half_distance = abs(one_half - origin) if one_half is not None else float("inf")
        level = "inside ±1σ"
        if one_distance and distance >= one_distance * 0.75:
            level = f"{side}1σ"
        if half_distance < float("inf") and distance >= half_distance * 0.85:
            level = f"{side}1.5σ"
        if two_distance < float("inf") and distance >= two_distance * 0.9:
            level = f"{side}2σ"
        current_test = {"side": "UP" if side == "+" else "DOWN", "level": level,
                        "price": round(float(live_spot), 2)}

    trajectory = sim.get("trajectory") or []
    timestamps = sim.get("timestamps") or sim.get("step_timestamps") or []
    previous_price = origin
    first_hit = None
    for index, value in enumerate(trajectory):
        price = _finite(value)
        if price is None:
            continue
        if previous_price is not None and price >= previous_price:
            crossed = [(label, level) for label, level in levels.items()
                       if label.startswith("+") and level is not None
                       and previous_price < level <= price]
        elif previous_price is not None:
            crossed = [(label, level) for label, level in levels.items()
                       if label.startswith("-") and level is not None
                       and price <= level < previous_price]
        else:
            crossed = []
        if crossed:
            label, level = min(crossed, key=lambda row: abs(row[1] - previous_price))
            stamp = int(timestamps[index]) if index < len(timestamps) else index
            first_hit = {"level": label, "price": round(float(level), 2), "t_ms": stamp}
            break
        previous_price = price

    velocity = _finite(sim.get("velocity_ratio"))
    volatility_driver = (
        "expansion" if velocity is not None and velocity >= 1.15 else
        "compression" if velocity is not None and velocity <= 0.85 else "balanced"
    )
    candles = sim.get("projected_candles") or []
    direction = str(sim.get("directional_regime") or "neutral").lower()
    expected_bullish = direction == "bullish"
    matching = 0
    reversal_ms = None
    for candle in candles:
        candle_direction = _finite(candle.get("close"))
        candle_open = _finite(candle.get("open"))
        if candle_direction is None or candle_open is None:
            continue
        same_direction = (candle_direction >= candle_open) == expected_bullish
        if same_direction:
            matching += 1
        elif matching:
            reversal_ms = candle.get("timestamp_ms") or candle.get("end_ms")
            break
    candle_ms = _finite(sim.get("projected_candle_ms"))
    leg_days = None
    if matching and candle_ms:
        leg_days = round(matching * candle_ms / (24 * HOUR_MS), 1)
    duration_bucket = None
    if leg_days is not None:
        duration_bucket = "1–2D" if leg_days <= 2 else "3–5D weekly arc" if leg_days <= 5 else "5–7D weekly arc"

    garch = sim.get("garch") or {}
    return {
        "sigma_levels": {key: round(value, 2) if value is not None else None
                         for key, value in levels.items()},
        "current_sigma_test": current_test,
        "projected_first_sigma_hit": first_hit,
        "volatility_driver": volatility_driver,
        "dominant_leg_days": leg_days,
        "duration_bucket": duration_bucket,
        "reversal_window_ms": reversal_ms,
        "velocity_ratio": velocity,
        "garch": garch,
        "rv_ann": _finite(sim.get("rv_ann")),
        "iv_ann": _finite(sim.get("iv_ann")),
        "velocity_expansion_factor": _finite(sim.get("velocity_expansion_factor")),
    }


def read_quant_context(m, now_ms: int, qf_store=None) -> dict:
    """Build fresh horizons and read audits without replaying stored forecast plans or writing QF state.

    If no Store is supplied, a temporary ``Store(readonly=True)`` is opened and closed. A supplied
    store must advertise read-only mode to prevent accidental access through the app's writable store.
    """
    owned_store = qf_store is None
    if owned_store:
        from core.store import Store
        qf_store = Store(readonly=True)
    elif not getattr(qf_store, "readonly", False):
        raise ValueError("Papu accepts only a read-only Quant Forecast store.")
    try:
        from core import qf_horizons, qf_selfaudit

        bundle = qf_horizons.build_horizon_bundle(m, now_ms, store=qf_store)
        try:
            raw_order_book = qf_store.book_report()
        except Exception:
            raw_order_book = None
        audits, previous = {}, {}
        for horizon in HORIZONS:
            audits[horizon] = qf_selfaudit.horizon_audit(qf_store, horizon, m.spot.frames)
            previous[horizon] = qf_selfaudit.previous_window_verdict(qf_store, horizon, now_ms)
        live_context = _live_market_context(m, now_ms)
        forecasts = {}
        for horizon in HORIZONS:
            source = bundle.get(horizon) or {"available": False, "horizon": horizon}
            sim = qf_horizons.json_safe_copy(source)
            status = str(source.get("plan_status") or "SCENARIO A ACTIVE")
            if source.get("available"):
                qf_horizons.apply_active_scenario(sim, status, bundle)
            active_view = sim.get("active_scenario_view") or {}
            active_target = active_view.get("target") or {}
            active_invalidation = active_view.get("invalidation") or {}
            active_high = active_view.get("projected_high") or source.get("projected_high") or {}
            active_low = active_view.get("projected_low") or source.get("projected_low") or {}
            active_close = active_view.get("projected_close") or source.get("projected_close") or {}
            shape_source = {
                **sim,
                "projected_high": active_high,
                "projected_low": active_low,
                "projected_close": active_close,
                "projected_candles": active_view.get("projected_candles") or sim.get("projected_candles"),
                "step_breakdown": active_view.get("step_breakdown") or sim.get("step_breakdown"),
                "trajectory": active_view.get("trajectory") or sim.get("trajectory"),
                "timestamps": active_view.get("timestamps") or sim.get("timestamps"),
            }
            live_spot = live_context["spot_price"]
            forecasts[horizon] = {
                "horizon": horizon,
                "available": bool(source.get("available")),
                "plan_status": status,
                "active_scenario": "Scenario B" if status.upper().startswith("SCENARIO B") else "Scenario A",
                "active_scenario_view": active_view,
                "scenario_a": sim.get("scenario_a") or {},
                "scenario_b_plan": sim.get("scenario_b_plan") or {},
                "targets": _targets(sim),
                "exact_target_price": active_target.get("price"),
                "exact_target_time_ms": active_target.get("t_ms"),
                "velocity_ratio": sim.get("velocity_ratio"),
                "active_sigma_band": sim.get("active_sigma_band"),
                "step_breakdown": shape_source.get("step_breakdown") or [],
                "garch": sim.get("garch"),
                "rv_ann": sim.get("rv_ann"),
                "iv_ann": sim.get("iv_ann"),
                "iv_skew": sim.get("iv_skew"),
                "factor_attribution": sim.get("factor_attribution"),
                "projected_high": active_high,
                "projected_low": active_low,
                "projected_close": active_close,
                "origin": sim.get("origin"),
                "live_spot": live_context["spot_price"],
                "quantitative_shape": _quantitative_shape(shape_source, live_spot),
                "momentum_12h_pct": live_context["momentum_12h_pct"],
                "realized_range_24h_pct": live_context["realized_range_24h_pct"],
                "directional_regime": str(active_view.get("direction")
                                            or sim.get("directional_regime") or "neutral").lower(),
                "primary_target_side": sim.get("primary_target_side"),
                "invalidation": active_invalidation,
                "volatility_tier": sim.get("volatility_tier"),
                "path_sequence": active_view.get("path") or sim.get("path_sequence") or {},
                "raw": sim,
            }
        return {"forecasts": forecasts, "bundle": bundle, "audits": audits,
                "previous": previous, "drift": _drift_summary(audits),
                "live_market": live_context,
                "raw_order_book": raw_order_book,
                "store_backend": getattr(qf_store, "backend", "unknown"),
                "warnings": []}
    finally:
        if owned_store:
            qf_store.close()
