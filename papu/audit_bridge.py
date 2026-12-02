"""Papu-only outcome grading and small audit bridges."""
from __future__ import annotations

BAR_MS = {"1h": 3_600_000, "15m": 900_000}


def _grade_one(call: dict, frames: dict, now_ms: int) -> dict | None:
    start = int(call.get("window_open_ms") or 0)
    end = int(call.get("window_close_ms") or 0)
    if not start or not end or end > int(now_ms):
        return None
    frame_name = next((name for name in ("1h", "15m")
                       if frames.get(name) is not None and not frames[name].empty), None)
    if frame_name is None:
        return None
    df = frames[frame_name]
    bar_ms = BAR_MS[frame_name]
    actual = df[(df["timestamp"].astype("int64") >= start) &
                (df["timestamp"].astype("int64") + bar_ms <= end)].sort_values("timestamp")
    if actual.empty:
        return None
    first_ms = int(actual["timestamp"].astype("int64").iloc[0])
    last_ms = int(actual["timestamp"].astype("int64").iloc[-1]) + bar_ms
    if first_ms > start + bar_ms or last_ms < end - bar_ms:
        return None

    high = float(actual["high"].astype(float).max())
    low = float(actual["low"].astype(float).min())
    close = float(actual["close"].astype(float).iloc[-1])
    confluence = call.get("confluence") or {}
    origin = float(confluence.get("origin") or actual["open"].astype(float).iloc[0])
    upper = call.get("upper_bound")
    lower = call.get("lower_bound")
    upper_hit = upper is not None and high >= float(upper) * 0.995
    lower_hit = lower is not None and low <= float(lower) * 1.005
    bias = str(call.get("primary_bias") or "").upper()
    actual_bias = "BULLISH" if close > origin else "BEARISH" if close < origin else "NEUTRAL"
    direction_hit = bias == actual_bias
    invalidation = call.get("invalidation_level")
    invalidation_held = True
    if invalidation is not None:
        invalidation_held = (low > float(invalidation) if bias == "BULLISH"
                             else high < float(invalidation))
    upper_error_pct = (round((high - float(upper)) / float(upper) * 100.0, 4)
                       if upper not in (None, 0) else None)
    lower_error_pct = (round((low - float(lower)) / float(lower) * 100.0, 4)
                       if lower not in (None, 0) else None)
    issues = []
    if not direction_hit:
        issues.append(f"realized close was {actual_bias.lower()}, not {bias.lower()}")
    if upper is not None and not upper_hit:
        issues.append(f"projected high missed by {abs(upper_error_pct):.2f}%")
    if lower is not None and not lower_hit:
        issues.append(f"projected low missed by {abs(lower_error_pct):.2f}%")
    if not invalidation_held:
        issues.append("hard invalidation was breached")
    return {
        "verdict": "MET" if not issues else "MISSED",
        "direction_hit": bool(direction_hit),
        "predicted_bias": bias,
        "actual_bias": actual_bias,
        "invalidation_held": bool(invalidation_held),
        "upper_bound_hit": bool(upper_hit),
        "lower_bound_hit": bool(lower_hit),
        "upper_error_pct": upper_error_pct,
        "lower_error_pct": lower_error_pct,
        "upper_bound": upper,
        "lower_bound": lower,
        "invalidation_level": invalidation,
        "realized_high": round(high, 2),
        "realized_low": round(low, 2),
        "realized_close": round(close, 2),
        "origin": round(origin, 2),
        "window_open_ms": start,
        "window_close_ms": end,
        "mistake": "; ".join(issues) if issues else None,
        "lesson": ("The directional script and hard invalidation held." if not issues else
                   "Review: " + "; ".join(issues) + "."),
    }


def grade_due_calls(memory, frames: dict, now_ms: int) -> list[dict]:
    """Grade only expired Papu calls; never reads or writes Quant Forecast audit rows."""
    graded = []
    for call in memory.due_calls(now_ms):
        outcome = _grade_one(call, frames, now_ms)
        if outcome is None:
            continue
        if not memory.record_grade(call["id"], outcome, now_ms):
            continue
        study_grades = []
        for card_id in (call.get("confluence") or {}).get("study_card_ids", []):
            grade = memory.record_study_grade(
                str(card_id), call["id"], outcome["verdict"] == "MET", now_ms)
            if grade.get("recorded"):
                study_grades.append({"card_id": str(card_id), **grade})
        graded.append({"id": call["id"], "outcome": outcome,
                       "study_grades": study_grades})
        if outcome["verdict"] == "MISSED":
            prior = memory.lessons(limit=500)
            regime_weights = [float(row["weight_delta"]) for row in prior
                              if row.get("regime") == call.get("regime")]
            current = regime_weights[0] if regime_weights else 1.0
            memory.add_lesson(
                call["id"], str(call.get("regime") or "UNSPECIFIED"),
                str(outcome["mistake"]), str(outcome["lesson"]),
                min(1.50, max(0.50, current - 0.05)), now_ms)
    return graded


def compare_observations(previous: dict | None, current: dict) -> dict:
    """Return only changed top-level market facts for Papu's next wake note."""
    if previous is None:
        return {"initial_snapshot": True, "current": current}
    old = previous.get("changes") or {}
    old_values = old.get("current", old)
    changed = {key: value for key, value in current.items()
               if old_values.get(key) != value}
    return {"changed": changed, "unchanged_count": max(0, len(current) - len(changed))}


def compact_market_fingerprint(m, forecasts: dict, puzzle: dict) -> dict:
    spot = getattr(getattr(m, "spot", None), "last", None)
    horizon = puzzle.get("horizon")
    forecast = forecasts.get(horizon) or {}
    return {
        "spot": round(float(spot), 2) if spot is not None else None,
        "bias": puzzle.get("bias"),
        "projected_high": (forecast.get("projected_high") or {}).get("price"),
        "projected_low": (forecast.get("projected_low") or {}).get("price"),
        "velocity_ratio": forecast.get("velocity_ratio"),
        "matched_playbook": puzzle.get("matched_playbook"),
        "aligned_pieces": puzzle.get("aligned_pieces"),
        "conflicting_pieces": puzzle.get("conflicting_pieces"),
    }


def qf_audit_advisory(quant: dict) -> dict:
    """Summarize read-only QF audit drift without changing Quant Forecast state."""
    drift = quant.get("drift") or {}
    flags = list(drift.get("flags") or [])
    audits = quant.get("audits") or {}
    previous = quant.get("previous") or {}
    horizons = {}
    for horizon, result in audits.items():
        result = result or {}
        horizons[horizon] = {
            "previous_verdict": (previous.get(horizon) or {}).get("verdict"),
            "audit_windows": result.get("windows", 0),
            "high_hit": result.get("high_hit", 0),
            "low_hit": result.get("low_hit", 0),
            "volatility_tier_hit": result.get("volatility_tier_hit", 0),
            "latest_mistake": result.get("mistake"),
        }
    return {
        "status": "WATCH" if flags else "CLEAR",
        "flags": flags,
        "drift_counts": {
            key: drift.get(key, 0)
            for key in ("high_misses", "low_misses", "volatility_tier_misses", "observations")
        },
        "horizons": horizons,
        "read_only": True,
    }
