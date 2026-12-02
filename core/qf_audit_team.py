"""Post-mortem attribution and bounded calibration for Quant Forecast anchors."""
from __future__ import annotations

import math

FACTOR_ALPHA = 0.20
FACTOR_MIN, FACTOR_MAX = 0.50, 1.50
SIGMA_MIN, SIGMA_MAX = 0.85, 1.35
DRIFT_MIN, DRIFT_MAX = -0.25, 0.25


def _bounded(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def _root_cause(payload: dict, outcome: dict, status: str) -> str:
    if "DOUBLE INVALIDATION" in status.upper() or outcome.get("double_invalidated"):
        return "double_invalidation_regime_shock"
    actual_high = float(outcome.get("actual_high") or outcome.get("high") or 0.0)
    actual_low = float(outcome.get("actual_low") or outcome.get("low") or 0.0)
    actual_close = float(outcome.get("close") or 0.0)
    projected_high = float((payload.get("projected_high") or {}).get("price") or 0.0)
    projected_low = float((payload.get("projected_low") or {}).get("price") or 0.0)
    for level in payload.get("level_odds") or []:
        label = str(level.get("label") or "").lower()
        price = float(level.get("price") or 0.0)
        if "wall" in label and price > 0 and (
            projected_high < price <= actual_high and actual_close < price
            or actual_low <= price < projected_low and actual_close > price
        ):
            return "dealer_wall_rejection_ignored"
    actual_range = float(outcome.get("actual_high") or outcome.get("high") or 0.0) - float(
        outcome.get("actual_low") or outcome.get("low") or 0.0)
    projected_range = float(
        (payload.get("projected_high") or {}).get("price") or 0.0) - float(
        (payload.get("projected_low") or {}).get("price") or 0.0)
    if actual_range > 0 and projected_range > 0:
        ratio = actual_range / projected_range
        if ratio >= 1.20:
            return "volatility_underestimate"
        if ratio <= 0.80:
            return "volatility_overestimate"
    predicted = str(payload.get("directional_regime") or payload.get("regime")
                    or "neutral").lower()
    realized = str(outcome.get("actual_direction") or "").upper()
    if predicted == "bearish" and realized == "BULLISH":
        return "bearish_drift_overshoot"
    if predicted == "bullish" and realized == "BEARISH":
        return "bullish_drift_overshoot"
    if not outcome.get("invalidation_held"):
        return "invalidation_breach"
    return str(outcome.get("root_cause") or outcome.get("mistake") or
               "no_material_miss")


def rectify(store, horizon: str, payload: dict, outcome: dict,
            status: str, now_ms: int) -> dict:
    """Grade stored factor signals against the realized path and persist bounded learning."""
    root_cause = _root_cause(payload, outcome, status)
    previous = store.qf_calibration_state(horizon) if store is not None else None
    previous = previous or {}
    multipliers = dict(previous.get("factor_multipliers") or {})
    factors = ((payload.get("factor_attribution") or {}).get("factors") or {})
    double_failure = (
        "DOUBLE INVALIDATION" in status.upper() or bool(outcome.get("double_invalidated")))
    for name, value in list(multipliers.items()):
        try:
            multipliers[name] = round(_bounded(float(value), FACTOR_MIN, FACTOR_MAX), 4)
        except (TypeError, ValueError):
            multipliers[name] = 1.0
    for name in factors:
        multipliers.setdefault(name, 1.0)
    actual_direction = str(outcome.get("actual_direction") or "").upper()
    actual_sign = 1.0 if actual_direction == "BULLISH" else (
        -1.0 if actual_direction == "BEARISH" else 0.0)
    factor_changes = []

    for name, signal in factors.items():
        try:
            score = float(signal.get("score") or 0.0)
        except (AttributeError, TypeError, ValueError):
            continue
        if not math.isfinite(score) or abs(score) < 0.05 or (
            actual_sign == 0 and not double_failure):
            continue
        old = _bounded(float(multipliers.get(name, 1.0)), FACTOR_MIN, FACTOR_MAX)
        target = (FACTOR_MIN if double_failure else
                  FACTOR_MAX if score * actual_sign > 0 else FACTOR_MIN)
        new = _bounded(old + FACTOR_ALPHA * (target - old), FACTOR_MIN, FACTOR_MAX)
        multipliers[name] = round(new, 4)
        if abs(new - old) >= 0.00005:
            factor_changes.append((name, old, new))

    try:
        old_sigma = float(previous.get("sigma_multiplier", 1.0))
    except (TypeError, ValueError):
        old_sigma = 1.0
    projected_range = float((payload.get("projected_high") or {}).get("price") or 0.0) - float(
        (payload.get("projected_low") or {}).get("price") or 0.0)
    actual_range = float(outcome.get("actual_high") or outcome.get("high") or 0.0) - float(
        outcome.get("actual_low") or outcome.get("low") or 0.0)
    sigma_target = actual_range / projected_range if projected_range > 0 and actual_range > 0 else old_sigma
    new_sigma = _bounded(
        old_sigma + FACTOR_ALPHA * (sigma_target - old_sigma), SIGMA_MIN, SIGMA_MAX)

    try:
        old_drift = float(previous.get("drift_bias_adjustment", 0.0))
    except (TypeError, ValueError):
        old_drift = 0.0
    close_level = payload.get("projected_close")
    if isinstance(close_level, dict):
        close_level = close_level.get("price")
    actual_close = float(outcome.get("close") or 0.0)
    drift_target = ((actual_close - float(close_level)) / projected_range
                    if projected_range > 0 and actual_close > 0
                    and close_level is not None else old_drift)
    new_drift = _bounded(
        old_drift + FACTOR_ALPHA * (drift_target - old_drift), DRIFT_MIN, DRIFT_MAX)

    changes = [
        f"{'Increased' if new > old else 'Reduced'} {name} weight "
        f"{old:.2f}x -> {new:.2f}x"
        for name, old, new in factor_changes
    ]
    if abs(new_sigma - old_sigma) >= 0.00005:
        changes.append(
            f"{'widened' if new_sigma > old_sigma else 'tightened'} Sigma "
            f"{old_sigma:.2f}x -> {new_sigma:.2f}x")
    if abs(new_drift - old_drift) >= 0.00005:
        changes.append(f"shifted Drift Bias {old_drift:+.2f} -> {new_drift:+.2f}")
    rectification_summary = (", ".join(changes) if changes
                             else "No parameter changes (within calibration bounds)")
    if store is not None:
        store.put_qf_calibration_state(
            horizon, multipliers, new_sigma, new_drift, now_ms, rectification_summary)
    return {
        "root_cause": root_cause,
        "rectification_summary": rectification_summary,
        "factor_attribution": {
            name: ("downweighted after double scenario failure" if double_failure else
                   "predicted correctly" if float(signal.get("score") or 0.0) * actual_sign > 0
                   else "misleading" if actual_sign else "not directionally graded")
            for name, signal in factors.items()
        },
        "factor_multipliers": multipliers,
        "sigma_calibration_multiplier": round(new_sigma, 4),
        "drift_bias_adjustment": round(new_drift, 4),
    }
