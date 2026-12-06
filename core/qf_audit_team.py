"""Post-mortem attribution and bounded calibration for Quant Forecast anchors."""
from __future__ import annotations

import math

FACTOR_ALPHA = 0.20
FACTOR_MIN, FACTOR_MAX = 0.50, 1.50
SIGMA_MIN, SIGMA_MAX = 0.85, 1.15
DRIFT_MIN, DRIFT_MAX = -0.15, 0.15
VELOCITY_ELASTICITY_MIN, VELOCITY_ELASTICITY_MAX = 0.85, 1.15
VELOCITY_ELASTICITY_DEFAULT = 1.0
VELOCITY_ELASTICITY_ALPHA = 0.20


def clamp_calibration(value: float, lower: float, upper: float) -> float:
    """Clamp calibration to its rails, using the neutral midpoint for invalid values."""
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        numeric = (lower + upper) / 2.0
    if not math.isfinite(numeric):
        numeric = (lower + upper) / 2.0
    return max(lower, min(upper, numeric))


def _projected_band_width(payload: dict) -> float:
    range_68 = payload.get("range_68")
    if isinstance(range_68, (list, tuple)) and len(range_68) >= 2:
        try:
            width = float(range_68[1]) - float(range_68[0])
        except (TypeError, ValueError):
            width = 0.0
        if math.isfinite(width) and width > 0.0:
            return width
    try:
        return float((payload.get("projected_high") or {}).get("price") or 0.0) - float(
            (payload.get("projected_low") or {}).get("price") or 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _volatility_range_log_ratio(payload: dict, outcome: dict) -> float | None:
    actual_range = float(outcome.get("actual_high") or outcome.get("high") or 0.0) - float(
        outcome.get("actual_low") or outcome.get("low") or 0.0)
    projected_range = _projected_band_width(payload)
    if (not math.isfinite(actual_range) or not math.isfinite(projected_range)
            or actual_range <= 0.0 or projected_range <= 0.0):
        return None
    return math.log(actual_range / projected_range)


def _root_cause(payload: dict, outcome: dict, status: str) -> str:
    if "DOUBLE INVALIDATION" in status.upper() or outcome.get("double_invalidated"):
        return "double_invalidation_regime_shock"
    exact_error = outcome.get("exact_level_error_pct")
    if exact_error is not None and abs(float(exact_error)) > 0.5:
        return "exact_destination_miss"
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
    range_log_ratio = _volatility_range_log_ratio(payload, outcome)
    if range_log_ratio is not None and range_log_ratio != 0.0:
        return ("volatility_underestimate" if range_log_ratio > 0.0
                else "volatility_overestimate")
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
    volatility_range_log_ratio = _volatility_range_log_ratio(payload, outcome)
    previous = store.qf_calibration_state(horizon) if store is not None else None
    previous = previous or {}
    multipliers = dict(previous.get("factor_multipliers") or {})
    factors = ((payload.get("factor_attribution") or {}).get("factors") or {})
    double_failure = (
        "DOUBLE INVALIDATION" in status.upper() or bool(outcome.get("double_invalidated")))
    for name, value in list(multipliers.items()):
        try:
            multipliers[name] = round(clamp_calibration(value, FACTOR_MIN, FACTOR_MAX), 4)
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
        old = clamp_calibration(multipliers.get(name, 1.0), FACTOR_MIN, FACTOR_MAX)
        target = (FACTOR_MIN if double_failure else
                  FACTOR_MAX if score * actual_sign > 0 else FACTOR_MIN)
        new = clamp_calibration(old + FACTOR_ALPHA * (target - old), FACTOR_MIN, FACTOR_MAX)
        multipliers[name] = round(new, 4)
        if abs(new - old) >= 0.00005:
            factor_changes.append((name, old, new))

    try:
        old_sigma = float(previous.get("sigma_multiplier", 1.0))
    except (TypeError, ValueError):
        old_sigma = 1.0
    old_sigma = clamp_calibration(old_sigma, SIGMA_MIN, SIGMA_MAX)
    projected_range = float((payload.get("projected_high") or {}).get("price") or 0.0) - float(
        (payload.get("projected_low") or {}).get("price") or 0.0)
    actual_range = float(outcome.get("actual_high") or outcome.get("high") or 0.0) - float(
        outcome.get("actual_low") or outcome.get("low") or 0.0)
    sigma_band_width = _projected_band_width(payload)
    sigma_target = (
        actual_range * old_sigma / sigma_band_width
        if sigma_band_width > 0 and actual_range > 0 else old_sigma)
    new_sigma = clamp_calibration(
        old_sigma + FACTOR_ALPHA * (sigma_target - old_sigma), SIGMA_MIN, SIGMA_MAX)

    try:
        old_drift = float(previous.get("drift_bias_adjustment", 0.0))
    except (TypeError, ValueError):
        old_drift = 0.0
    old_drift = clamp_calibration(old_drift, DRIFT_MIN, DRIFT_MAX)
    close_level = payload.get("projected_close")
    if isinstance(close_level, dict):
        close_level = close_level.get("price")
    actual_close = float(outcome.get("close") or 0.0)
    drift_target = ((actual_close - float(close_level)) / projected_range
                    if projected_range > 0 and actual_close > 0
                    and close_level is not None else old_drift)
    new_drift = clamp_calibration(
        old_drift + FACTOR_ALPHA * (drift_target - old_drift), DRIFT_MIN, DRIFT_MAX)

    try:
        old_elasticity = float(
            previous.get("velocity_elasticity", VELOCITY_ELASTICITY_DEFAULT))
    except (TypeError, ValueError):
        old_elasticity = VELOCITY_ELASTICITY_DEFAULT
    old_elasticity = clamp_calibration(
        old_elasticity, VELOCITY_ELASTICITY_MIN, VELOCITY_ELASTICITY_MAX)
    origin = float(payload.get("origin") or 0.0)
    actual_high = float(outcome.get("actual_high") or outcome.get("high") or origin)
    actual_low = float(outcome.get("actual_low") or outcome.get("low") or origin)
    projected_high = float((payload.get("projected_high") or {}).get("price") or origin)
    projected_low = float((payload.get("projected_low") or {}).get("price") or origin)
    velocity_side = str(payload.get("velocity_side") or "UP").upper()
    upward = velocity_side == "UP"
    velocity_sign = 1.0 if upward else -1.0
    realized_velocity = float(
        outcome.get("realized_velocity_ratio")
        or payload.get("velocity_ratio") or 0.0)
    log_velocity = math.log(max(realized_velocity, 1e-6))
    log_sigma_ratio = float(payload.get("velocity_sigma_log_ratio") or 0.0)
    align_score = max(-1.0, min(1.0, float(payload.get("align_score") or 0.0)))
    tail_signal = (
        max(0.0, math.tanh(log_velocity + 0.5 * log_sigma_ratio))
        * max(0.0, math.tanh(log_velocity))
        * max(0.0, align_score)
    )
    one_sigma_key, three_sigma_key = (
        ("sigma1_up", "sigma3_up") if upward else ("sigma1_dn", "sigma3_dn"))
    one_sigma = float(payload.get(one_sigma_key) or (projected_high if upward else projected_low))
    three_sigma = float(payload.get(three_sigma_key) or (projected_high if upward else projected_low))
    one_sigma_excursion = max(0.0, velocity_sign * (one_sigma - origin))
    three_sigma_excursion = max(0.0, velocity_sign * (three_sigma - origin))
    projected_tail_excursion = max(
        1e-6,
        one_sigma_excursion + old_elasticity * tail_signal
        * (three_sigma_excursion - one_sigma_excursion),
    )
    realized_tail_excursion = max(
        0.0,
        velocity_sign * ((actual_high if upward else actual_low) - origin),
    )
    tail_capture_ratio = max(realized_tail_excursion, 1e-6) / projected_tail_excursion
    has_tail_observation = (
        outcome.get("actual_high", outcome.get("high")) is not None
        and outcome.get("actual_low", outcome.get("low")) is not None
        and origin > 0.0
    )
    exact_target = payload.get("exact_target_price")
    exact_displacement = (float(exact_target) - origin
                          if exact_target is not None and origin > 0.0 else 0.0)
    actual_displacement = actual_close - origin
    has_exact_observation = (
        str(horizon) in ("4h", "1d", "1w") and exact_target is not None
        and outcome.get("close") is not None and abs(exact_displacement) > 1e-6
    )
    exact_capture_ratio = max(
        actual_displacement / exact_displacement if exact_displacement else 0.0, 1e-6)
    elasticity_capture_ratio = (exact_capture_ratio if has_exact_observation
                                else tail_capture_ratio)
    has_elasticity_observation = has_tail_observation or has_exact_observation
    elasticity_log_target = (
        math.log(old_elasticity)
        + VELOCITY_ELASTICITY_ALPHA * math.log(max(elasticity_capture_ratio, 1e-6)))
    elasticity_target = clamp_calibration(
        math.exp(clamp_calibration(
            elasticity_log_target,
            math.log(VELOCITY_ELASTICITY_MIN),
            math.log(VELOCITY_ELASTICITY_MAX),
        )),
        VELOCITY_ELASTICITY_MIN,
        VELOCITY_ELASTICITY_MAX,
    )
    new_elasticity = clamp_calibration(
        old_elasticity + VELOCITY_ELASTICITY_ALPHA
        * (elasticity_target - old_elasticity)
        if has_elasticity_observation else old_elasticity,
        VELOCITY_ELASTICITY_MIN, VELOCITY_ELASTICITY_MAX,
    )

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
    if abs(new_elasticity - old_elasticity) >= 0.00005:
        changes.append(
            f"updated velocity elasticity {old_elasticity:.3f}x -> {new_elasticity:.3f}x")
    rectification_summary = (", ".join(changes) if changes
                             else "No parameter changes (within calibration bounds)")
    if store is not None:
        store.put_qf_calibration_state(
            horizon, multipliers, new_sigma, new_drift, now_ms, rectification_summary,
            velocity_elasticity=new_elasticity)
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
        "velocity_elasticity": round(new_elasticity, 4),
        "volatility_range_log_ratio": (
            round(volatility_range_log_ratio, 6)
            if volatility_range_log_ratio is not None else None),
        "volatility_range_severity": (
            round(math.tanh(volatility_range_log_ratio), 6)
            if volatility_range_log_ratio is not None else None),
        "velocity_expansion_factor": payload.get("velocity_expansion_factor"),
        "htf_clamp_weight": payload.get("htf_clamp_weight"),
        "effective_sigma_mult": payload.get("effective_sigma_mult"),
        "align_score": payload.get("align_score"),
        "tail_velocity_capture": {
            "realized_velocity_ratio": round(realized_velocity, 6),
            "projected_tail_excursion": round(projected_tail_excursion, 6),
            "realized_tail_excursion": round(realized_tail_excursion, 6),
            "capture_ratio": round(tail_capture_ratio, 6),
            "exact_level_capture_ratio": round(exact_capture_ratio, 6)
            if has_exact_observation else None,
            "updated": bool(has_elasticity_observation),
        },
    }
