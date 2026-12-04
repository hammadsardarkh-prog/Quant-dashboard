"""Read-only consumer of Quant Forecast horizon plans and audits."""
from __future__ import annotations

import math
from datetime import datetime, timezone

HORIZONS = ("1M", "1w", "1d", "4h")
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
        audits, previous = {}, {}
        for horizon in HORIZONS:
            audits[horizon] = qf_selfaudit.horizon_audit(qf_store, horizon, m.spot.frames)
            previous[horizon] = qf_selfaudit.previous_window_verdict(qf_store, horizon, now_ms)
        live_context = _live_market_context(m, now_ms)
        forecasts = {}
        for horizon, sim in bundle.items():
            forecasts[horizon] = {
                "horizon": horizon,
                "available": bool(sim.get("available")),
                "scenario_a": sim.get("scenario_a") or {},
                "scenario_b_plan": sim.get("scenario_b_plan") or {},
                "targets": _targets(sim),
                "velocity_ratio": sim.get("velocity_ratio"),
                "active_sigma_band": sim.get("active_sigma_band"),
                "step_breakdown": sim.get("step_breakdown") or [],
                "garch": sim.get("garch"),
                "rv_ann": sim.get("rv_ann"),
                "iv_ann": sim.get("iv_ann"),
                "iv_skew": sim.get("iv_skew"),
                "factor_attribution": sim.get("factor_attribution"),
                "projected_high": sim.get("projected_high"),
                "projected_low": sim.get("projected_low"),
                "projected_close": sim.get("projected_close"),
                "origin": sim.get("origin"),
                "live_spot": live_context["spot_price"],
                "momentum_12h_pct": live_context["momentum_12h_pct"],
                "realized_range_24h_pct": live_context["realized_range_24h_pct"],
                "directional_regime": sim.get("directional_regime"),
                "primary_target_side": sim.get("primary_target_side"),
                "invalidation": sim.get("invalidation_a") or sim.get("invalidation") or {},
                "volatility_tier": sim.get("volatility_tier"),
                "path_sequence": sim.get("path_sequence") or {},
                "raw": sim,
            }
        return {"forecasts": forecasts, "bundle": bundle, "audits": audits,
                "previous": previous, "drift": _drift_summary(audits),
                "live_market": live_context,
                "store_backend": getattr(qf_store, "backend", "unknown"),
                "warnings": []}
    finally:
        if owned_store:
            qf_store.close()
