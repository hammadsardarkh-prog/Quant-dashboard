"""Self-audit card and persistent trader memory / learning helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
GRAVITY_LABELS = ("est. liquidation zone", "air pocket", "call wall", "put wall", "gamma flip")
WIDE_X, NARROW_X = 1.25, 0.75
LOOKBACK_DAYS = 3
NO_CALIBRATION = "not changed (too little history to calibrate)"

DEFAULT_MEMORY_RULES: list[dict[str, str]] = [
    {"id": "MEM-01", "lesson": "Sideways ranges can yield trades (range edges, exiting shorts near lows, bounce/reversal reads) while frustrating late holders; do not force one template onto every range."},
    {"id": "MEM-02", "lesson": "Price often sweeps below trendlines, support, or range edges to grab stops/liquidations or tap demand before reversing/expanding; avoid treating a single poke as confirmation."},
    {"id": "MEM-03", "lesson": "Pair Price (Y) levels with Time (X) windows and explicit time/price invalidation so stale calls do not linger."},
    {"id": "MEM-04", "lesson": "Connect 2-4+ fitting puzzle clues (structure, liquidity/gamma, order-flow absorption/exhaustion, crowding/funding/L-S, divergences, volatility regime, macro/session) rather than isolated metrics."},
    {"id": "MEM-05", "lesson": "Check positioning and liquidity around macro prints and let older headlines decay naturally."},
    {"id": "MEM-06", "lesson": "Account for session handovers and weekend lower-spot-volume sweep-and-reject dynamics."},
    {"id": "MEM-07", "lesson": "Focus on multi-day swing structure rather than minor 500-600 point noise or foggy 1H flips."},
    {"id": "MEM-08", "lesson": "Update/close the single Master Swing Trade immediately on TP/SL/invalidation and record wins/misses to memory."},
]


def _default_memory_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "trader_memory.json"


def load_memory(path: Path | None = None) -> dict[str, Any]:
    target = path or _default_memory_path()
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("rules", list(DEFAULT_MEMORY_RULES))
                data.setdefault("audit_entries", [])
                data.setdefault("clue_scores", {})
                return data
        except Exception:  # noqa: BLE001
            pass
    return {
        "rules": list(DEFAULT_MEMORY_RULES),
        "audit_entries": [],
        "clue_scores": {},
    }


def save_memory(state: dict[str, Any], path: Path | None = None) -> Path:
    target = path or _default_memory_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return target


def record_audit_lesson(
    *,
    summary: str,
    root_cause: str,
    hit: bool = False,
    helpful_clues: list[str] | None = None,
    misleading_clues: list[str] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Persist a miss/hit audit lesson and update clue reliability scores in memory."""
    state = load_memory(path)
    scores: dict[str, int] = state.setdefault("clue_scores", {})
    for clue in helpful_clues or []:
        scores[clue] = int(scores.get(clue, 0)) + 1
    for clue in misleading_clues or []:
        scores[clue] = int(scores.get(clue, 0)) - 1

    entry = {
        "hit": bool(hit),
        "root_cause": root_cause,
        "summary": summary,
        "helpful_clues": list(helpful_clues or []),
        "misleading_clues": list(misleading_clues or []),
    }
    entries: list[dict[str, Any]] = state.setdefault("audit_entries", [])
    entries.append(entry)
    state["audit_entries"] = entries[-100:]
    save_memory(state, path)
    return entry


def _persist_qf_grade(store, *, source: str, horizon: str, window_open_ms: int,
                      version: int, created_ms: int, outcome: dict, lesson: str,
                      hit: bool, memory_path: Path | None = None) -> None:
    inserted = (store.put_qf_selfaudit(source, horizon, window_open_ms, version,
                                       created_ms, outcome, lesson)
                if store is not None else True)
    if inserted:
        record_audit_lesson(summary=lesson, root_cause=lesson, hit=hit, path=memory_path)


def calibration_text(plan: dict) -> str:
    """What the plan did to its multipliers, for the card: the sigma scale it was built with."""
    c = plan.get("calibration") or {}
    if not c.get("days") or c.get("ratio") is None:
        return NO_CALIBRATION
    return (f"auto-calibrated (sigma x{c['scale']:.2f}: the last {c['days']} days traded "
            f"{c['ratio']:.2f}x the range the model expected, bounded {c['bounds'][0]}-{c['bounds'][1]})")


def self_audit(row: dict, persist: bool = True, memory_path: Path | None = None,
               store=None) -> dict | None:
    """The audit of one scored morning plan, or None when both levels landed inside tolerance or the day
    was not scored."""
    plan, o = row.get("payload") or {}, row.get("outcome") or {}
    if not o.get("scored") or plan.get("regime") == "locked" or not plan.get("projected_high"):
        return None
    ph, pl = float(plan["projected_high"]["price"]), float(plan["projected_low"]["price"])
    misses = []
    if not o.get("high_hit"):
        misses.append(("high", ph, float(o["high"]), (float(o["high"]) - ph) / ph * 100.0, o["high"] > ph,
                       plan["projected_high"]["t_ms"], o.get("high_ms")))
    if not o.get("low_hit"):
        misses.append(("low", pl, float(o["low"]), (float(o["low"]) - pl) / pl * 100.0, o["low"] < pl,
                       plan["projected_low"]["t_ms"], o.get("low_ms")))
    if not misses:
        if persist:
            lesson = "The projected high and low both landed within tolerance."
            _persist_qf_grade(
                store, source="qf_plan", horizon="1d",
                window_open_ms=int(plan.get("day_ms") or row.get("day_ms") or 0),
                version=int(plan.get("version") or row.get("version") or 0),
                created_ms=int(plan.get("created_ms") or row.get("created_ms") or 0),
                outcome={"scored": True, **o}, lesson=lesson, hit=True,
                memory_path=memory_path)
        return None
    side, projected, actual, pct, beyond, due_ms, at_ms = max(misses, key=lambda m: abs(m[3]))
    exp_range, act_range = ph - pl, float(o["high"]) - float(o["low"])
    ratio = (act_range / exp_range) if exp_range > 0 else None
    root = None
    misleading: list[str] = []
    if beyond:
        lo, hi = sorted((projected, actual))
        ran_to = [lv for lv in plan.get("levels") or [] if lv["label"] in GRAVITY_LABELS and lo <= lv["price"] <= hi]
        if ran_to:
            lv = max(ran_to, key=lambda x: abs(x["price"] - projected))
            noun = "dealer wall" if lv["label"] in ("call wall", "put wall", "gamma flip") else lv["label"]
            root = f"liquidation gravity underestimated: price ran to the {noun} at ${lv['price']:,.0f} past the projected {side}"
            misleading.append("liquidity_magnet_cap")
    if root is None and ratio is not None and beyond and ratio >= WIDE_X:
        root = f"volatility underestimated: the day traded {ratio:.1f}x the expected range"
        misleading.append("volatility_magnitude")
    if root is None and ratio is not None and not beyond and ratio <= NARROW_X:
        root = f"volatility overestimated: the day traded {ratio:.1f}x the expected range"
        misleading.append("volatility_range")
    if root is None and o.get("invalidated"):
        root = "the lean was on the wrong side: the whole-day invalidation was breached"
        misleading.append("directional_lean")
    if root is None and due_ms and at_ms:
        hours = round((int(at_ms) - int(due_ms)) / 3_600_000)
        if abs(hours) >= 2:
            root = f"timing: the {side} printed {abs(hours)} hours {'later' if hours > 0 else 'earlier'} than projected"
            misleading.append("time_window")
    if root is None:
        root = f"the {side} landed just outside tolerance; no single driver stands out"

    note = (f"🔍 SELF-AUDIT REPORT: {side.capitalize()} projection missed by {abs(pct):.1f}%. "
            f"Root cause: {root}. System multipliers: {calibration_text(plan)}.")
    audit = {"day_ms": plan.get("day_ms"), "side": side, "missed_pct": round(abs(pct), 2),
             "projected": projected, "actual": actual, "beyond": beyond,
             "range_ratio": None if ratio is None else round(ratio, 2),
             "root_cause": root, "calibration": calibration_text(plan), "note": note}
    if persist:
        inserted = (store.put_qf_selfaudit(
            "qf_plan", "1d", int(plan.get("day_ms") or row.get("day_ms") or 0),
            int(plan.get("version") or row.get("version") or 0),
            int(plan.get("created_ms") or row.get("created_ms") or 0),
            {"scored": True, **o, "audit": audit}, note) if store is not None else True)
        if inserted:
            record_audit_lesson(summary=note, root_cause=root, hit=False,
                                misleading_clues=misleading, path=memory_path)
    return audit


def grade_horizon_forecast(row: dict, frames: dict) -> dict | None:
    """Grade one closed 4h/1d/1w/1M horizon forecast against actual spot candles."""
    payload = row.get("payload") or {}
    horizon = str(row.get("horizon") or payload.get("horizon") or "")
    tf = {"4h": "1h", "1d": "4h", "1w": "1d", "1M": "1d"}[horizon]
    df = frames.get(tf)
    if df is None or df.empty:
        return None
    window_open = int(row.get("window_open_ms") or payload.get("window_open_ms") or 0)
    created = int(row.get("created_ms") or payload.get("created_ms") or window_open)
    start = max(window_open, created)
    close = int(row.get("window_close_ms") or payload.get("window_close_ms") or 0)
    if not start or not close:
        return None
    bar_ms = {"1h": 3_600_000, "4h": 14_400_000,
              "1d": 86_400_000}[tf]
    candle_start = df["timestamp"].astype("int64")
    actual = df[(candle_start >= start) & (candle_start + bar_ms <= close)].sort_values("timestamp")
    if actual.empty:
        return None
    hi = float(actual["high"].astype(float).max())
    lo = float(actual["low"].astype(float).min())
    end = float(actual["close"].astype(float).iloc[-1])
    origin = float(payload.get("origin") or actual["close"].astype(float).iloc[0])
    high_level = payload.get("projected_high") or {}
    low_level = payload.get("projected_low") or {}
    projected_hi = float(high_level.get("price", origin) if isinstance(high_level, dict) else high_level)
    projected_lo = float(low_level.get("price", origin) if isinstance(low_level, dict) else low_level)
    close_level = payload.get("projected_close")
    projected_close = (float(close_level.get("price")) if isinstance(close_level, dict)
                       and close_level.get("price") is not None
                       else float(close_level) if close_level is not None else None)
    inv = payload.get("invalidation") or {}
    invalidation_held = True
    if inv.get("below") is not None:
        invalidation_held &= lo >= float(inv["below"])
    if inv.get("above") is not None:
        invalidation_held &= hi <= float(inv["above"])
    predicted = str(payload.get("directional_regime") or payload.get("regime") or "neutral").lower()
    range68 = payload.get("range_68") or ()
    range_width = (max(0.0, float(range68[1]) - float(range68[0]))
                   if isinstance(range68, (list, tuple)) and len(range68) >= 2 else 0.0)
    actual_in_range = (projected_lo <= end <= projected_hi
                       or (range_width > 0 and abs(end - origin) <= 0.5 * range_width))
    actual_direction = ("RANGE" if actual_in_range else
                        "BULLISH" if end > origin else "BEARISH")
    if predicted in ("neutral", "range", "range-bound", "sideways"):
        direction_hit = actual_in_range
        predicted_direction = "RANGE"
    else:
        predicted_direction = predicted.upper()
        direction_hit = actual_direction == predicted_direction
    high_hit_0_5pct = hi >= projected_hi * 0.995
    low_hit_0_5pct = lo <= projected_lo * 1.005

    def error(actual_value: float, projected_value: float | None) -> tuple[float | None, float | None]:
        if projected_value is None or projected_value == 0:
            return None, None
        delta = actual_value - projected_value
        return round(delta, 2), round(delta / projected_value * 100.0, 4)

    high_error_usd, high_error_pct = error(hi, projected_hi)
    low_error_usd, low_error_pct = error(lo, projected_lo)
    close_error_usd, close_error_pct = error(end, projected_close)

    def target_touch_ms(target: dict) -> int | None:
        if not isinstance(target, dict) or target.get("price") is None:
            return None
        target_price = float(target["price"])
        name = str(target.get("name") or target.get("side") or "").lower()
        is_high = ("high" in name or name in ("up", "upper", "bullish")
                   or (not name and target_price >= origin))
        touched = (actual["high"].astype(float) >= target_price if is_high
                   else actual["low"].astype(float) <= target_price)
        matches = actual.loc[touched]
        if matches.empty:
            return None
        return int(matches["timestamp"].astype("int64").iloc[0]) + bar_ms

    sequence = payload.get("path_sequence") or {}
    first_target = sequence.get("first_target") or payload.get("first_target") or {}
    second_target = sequence.get("second_target") or payload.get("second_target") or {}
    first_target_touch_ms = target_touch_ms(first_target)
    second_target_touch_ms = target_touch_ms(second_target)
    sequence_evaluated = (first_target_touch_ms is not None and second_target_touch_ms is not None
                          and first_target_touch_ms != second_target_touch_ms)
    sequence_hit = bool(sequence_evaluated and first_target_touch_ms < second_target_touch_ms)

    target_hits = actual[
        (actual["high"].astype(float) >= projected_hi)
        | (actual["low"].astype(float) <= projected_lo)
    ]
    target_hit_ms = (int(target_hits["timestamp"].astype("int64").iloc[0]) + bar_ms
                     if not target_hits.empty else None)
    closes = actual["close"].astype(float).to_numpy()
    if len(closes) > 1:
        returns = np.diff(np.log(closes))
        annualized = float(np.std(returns, ddof=1)) * math.sqrt(365 * 86_400_000 / bar_ms)
    else:
        annualized = max(hi - lo, 0.0) / max(origin, 1e-9) * math.sqrt(
            365 * 86_400_000 / max(close - start, 1))

    def tier(value: float) -> str:
        if value >= 0.80:
            return "Very High"
        if value >= 0.55:
            return "High"
        if value >= 0.30:
            return "Moderate"
        return "Low"

    predicted_tier = str(payload.get("volatility_tier") or "Moderate")
    actual_tier = tier(annualized)
    tier_hit = actual_tier == predicted_tier
    issues = []
    if not direction_hit:
        issues.append(f"close did not match the predicted {predicted_direction.lower()} bias")
    if not high_hit_0_5pct:
        issues.append(f"high missed by {abs(high_error_pct):.2f}%")
    if not low_hit_0_5pct:
        issues.append(f"low missed by {abs(low_error_pct):.2f}%")
    if close_error_pct is not None and abs(close_error_pct) > 0.5:
        issues.append(f"close error was {abs(close_error_pct):.2f}%")
    if not invalidation_held:
        issues.append("price breached invalidation")
    if sequence_evaluated and not sequence_hit:
        issues.append("targets were touched out of order")
    elif not sequence_evaluated:
        issues.append("target sequence was not fully observed")
    if not tier_hit:
        issues.append(f"realized volatility was {actual_tier}, not {predicted_tier}")
    root_cause = ("No material miss: direction, levels, close, sequence and volatility matched."
                  if not issues else issues[0])
    lesson = (f"{horizon} forecast matched direction, levels, close, sequence and volatility."
              if not issues else f"{horizon} forecast: " + "; ".join(issues) + ".")
    outcome = {
        "verdict": "MET" if not issues else "MISSED",
        "root_cause": root_cause,
        "direction_hit": bool(direction_hit),
        "predicted_direction": predicted_direction,
        "actual_direction": actual_direction,
        "invalidation_held": bool(invalidation_held),
        "high_hit": bool(high_hit_0_5pct),
        "low_hit": bool(low_hit_0_5pct),
        "high_hit_0_5pct": bool(high_hit_0_5pct),
        "low_hit_0_5pct": bool(low_hit_0_5pct),
        "high_error_usd": high_error_usd,
        "high_error_pct": high_error_pct,
        "low_error_usd": low_error_usd,
        "low_error_pct": low_error_pct,
        "close_error_usd": close_error_usd,
        "close_error_pct": close_error_pct,
        "projected_close": projected_close,
        "sequence_hit": sequence_hit,
        "sequence_evaluated": bool(sequence_evaluated),
        "first_target_touch_ms": first_target_touch_ms,
        "second_target_touch_ms": second_target_touch_ms,
        "target_hit_ms": target_hit_ms,
        "volatility_tier_hit": bool(tier_hit),
        "predicted_volatility_tier": predicted_tier,
        "actual_volatility_tier": actual_tier,
        "high": round(hi, 2),
        "low": round(lo, 2),
        "actual_high": round(hi, 2),
        "actual_low": round(lo, 2),
        "close": round(end, 2),
        "projected_high": round(projected_hi, 2),
        "projected_low": round(projected_lo, 2),
        "actual_start_ms": int(actual["timestamp"].astype("int64").iloc[0]),
        "actual_end_ms": int(actual["timestamp"].astype("int64").iloc[-1]) + bar_ms,
        "lesson": lesson,
        "mistake": None if not issues else lesson,
    }
    return outcome


def get_calibrated_sigma_multiplier(store, horizon: str) -> dict[str, float | int]:
    """Blend recent realized ranges with a neutral prior and estimate directional close drift."""
    if store is None:
        return {"sigma_multiplier": 1.0, "drift_bias_adjustment": 0.0, "samples": 0}
    ratios = []
    drift_errors = []
    for row in store.qf_selfaudits(horizon=horizon, limit=1000):
        if row.get("source") != "horizon":
            continue
        outcome = row.get("outcome") or {}
        actual_high = outcome.get("actual_high", outcome.get("high"))
        actual_low = outcome.get("actual_low", outcome.get("low"))
        projected_high = outcome.get("projected_high")
        projected_low = outcome.get("projected_low")
        try:
            actual_range = float(actual_high) - float(actual_low)
            projected_range = float(projected_high) - float(projected_low)
        except (TypeError, ValueError):
            continue
        if (not math.isfinite(actual_range) or not math.isfinite(projected_range)
                or actual_range <= 0 or projected_range <= 0):
            continue
        ratios.append(actual_range / projected_range)
        actual_close = outcome.get("actual_close", outcome.get("close"))
        projected_close = outcome.get("projected_close")
        if isinstance(projected_close, dict):
            projected_close = projected_close.get("price")
        try:
            close_error = (float(actual_close) - float(projected_close)) / projected_range
        except (TypeError, ValueError):
            close_error = None
        if close_error is not None and math.isfinite(close_error):
            drift_errors.append(close_error)
        if len(ratios) == 10:
            break
    sigma_multiplier = 1.0
    for ratio in reversed(ratios):
        sigma_multiplier = 0.75 * sigma_multiplier + 0.25 * ratio
        sigma_multiplier = max(0.85, min(1.35, sigma_multiplier))
    drift_bias_adjustment = 0.0
    if drift_errors:
        signs = [1 if error > 0 else -1 for error in drift_errors if error != 0]
        if signs:
            dominant_sign = 1 if sum(signs) > 0 else -1
            consistency = sum(sign == dominant_sign for sign in signs) / len(signs)
            if consistency >= 0.60:
                mean_error = sum(drift_errors) / len(drift_errors)
                drift_bias_adjustment = max(-0.15, min(0.15, mean_error * 0.25))
    return {
        "sigma_multiplier": round(sigma_multiplier, 4),
        "drift_bias_adjustment": round(drift_bias_adjustment, 4),
        "samples": len(ratios),
    }


def horizon_audit(store, horizon: str, frames: dict) -> dict:
    """Latest closed-window summary and plain mistake review for one horizon."""
    rows = store.qf_horizon_plans(horizon=horizon, limit=50)
    scored = [row for row in rows if row.get("scored_ms") is not None and row.get("outcome")]
    logbook = store.qf_selfaudits(horizon=horizon, limit=10)
    if not scored:
        calibration = get_calibrated_sigma_multiplier(store, horizon)
        return {"horizon": horizon, "windows": 0, "direction_hit": 0,
                "invalidation_held": 0, "high_hit": 0, "low_hit": 0,
                "latest": None, "mistake": "No closed-window result yet.", "logbook": logbook,
                "calibration_multiplier": calibration["sigma_multiplier"],
                "drift_bias_adjustment": calibration["drift_bias_adjustment"]}
    keys = ("direction_hit", "invalidation_held", "high_hit", "low_hit", "volatility_tier_hit")
    out = {"horizon": horizon, "windows": len(scored)}
    out.update({key: sum(1 for row in scored if row["outcome"].get(key)) for key in keys})
    latest = scored[0]["outcome"]
    out["latest"] = latest
    out["mistake"] = latest.get("mistake") or latest.get("lesson") or \
        "No mistake: direction, limits and projected levels held."
    out["latest_verdict"] = latest.get("verdict") or (
        "MISSED" if latest.get("mistake") else "MET")
    out["root_cause"] = latest.get("root_cause") or out["mistake"]
    out["logbook"] = logbook
    calibration = get_calibrated_sigma_multiplier(store, horizon)
    out["calibration_multiplier"] = calibration["sigma_multiplier"]
    out["drift_bias_adjustment"] = calibration["drift_bias_adjustment"]
    return out


def previous_window_verdict(store, horizon: str, now_ms: int) -> dict | None:
    """Return the latest graded, expired window with accuracy figures for its verdict banner."""
    rows = store.qf_horizon_plans(horizon=horizon, limit=100)
    row = next((item for item in rows
                if int(item.get("window_close_ms") or 0) <= int(now_ms)
                and item.get("scored_ms") is not None and item.get("outcome")), None)
    if row is None:
        return None
    outcome = row.get("outcome") or {}

    def accuracy(key: str, projected_key: str, actual_key: str) -> float | None:
        error = outcome.get(key)
        if error is None:
            projected, actual = outcome.get(projected_key), outcome.get(actual_key)
            if projected in (None, 0) or actual is None:
                return None
            error = (float(actual) - float(projected)) / float(projected) * 100.0
        return max(0.0, 100.0 - abs(float(error)))

    high = accuracy("high_error_pct", "projected_high", "actual_high")
    low = accuracy("low_error_pct", "projected_low", "actual_low")
    close = accuracy("close_error_pct", "projected_close", "close")
    met = (str(outcome.get("verdict")).upper() == "MET"
           if outcome.get("verdict") is not None else
           bool(outcome.get("high_hit") and outcome.get("low_hit")
                and close is not None and close >= 99.5))
    payload = row.get("payload") or {}
    return {
        "horizon": horizon,
        "window_open_ms": int(row.get("window_open_ms") or 0),
        "window_close_ms": int(row.get("window_close_ms") or 0),
        "met": met,
        "verdict": "MET" if met else "MISSED",
        "high_accuracy_pct": high,
        "low_accuracy_pct": low,
        "close_accuracy_pct": close,
        "summary": str(outcome.get("lesson") or outcome.get("mistake")
                       or f"{horizon} forecast window closed"),
        "root_cause": str(outcome.get("root_cause") or outcome.get("mistake")
                          or outcome.get("lesson") or "No root-cause note recorded."),
        "calibration": get_calibrated_sigma_multiplier(store, horizon),
        "projected_candles": payload.get("projected_candles") or [],
        "outcome": outcome,
    }


def ensure_horizon_plan(store, m, horizon: str, now_ms: int,
                        daily_plan: dict | None = None,
                        prebuilt_payload: dict | None = None) -> dict | None:
    """Return the immutable plan for the current PKT-anchored window, creating it only once."""
    from core import qf_horizons
    open_ms, close_ms = qf_horizons.window_bounds(horizon, now_ms)
    if store is not None:
        row = store.qf_horizon_plan(horizon, open_ms)
        if row is not None:
            if horizon != "1d" or not (row.get("payload") or {}).get("delegated"):
                return row
            existing = {}
            for other in ("1M", "1w", "4h"):
                other_open, _ = qf_horizons.window_bounds(other, now_ms)
                other_row = store.qf_horizon_plan(other, other_open)
                if other_row is not None:
                    existing[other] = other_row.get("payload") or {}
            migrated = qf_horizons.build_horizon_bundle(
                m, now_ms, daily_plan=daily_plan, existing_horizons=existing, store=store).get("1d")
            if migrated and migrated.get("available"):
                migrated = qf_horizons.json_safe_copy(migrated)
                migrated["window_open_ms"], migrated["window_close_ms"] = open_ms, close_ms
                version = int(row.get("version") or 0) + 1
                store.update_qf_horizon_plan(row["id"], "SUPERSEDED", now_ms)
                new_id = store.put_qf_horizon_plan(
                    horizon, open_ms, close_ms, now_ms, version, migrated)
                if new_id and row.get("target_hit_ms"):
                    store.update_qf_horizon_plan(
                        new_id, "TARGET HIT", int(row["target_hit_ms"]),
                        target_hit_ms=int(row["target_hit_ms"]))
                return store.qf_horizon_plan(horizon, open_ms)
            return row
    if prebuilt_payload is None:
        prebuilt_payload = qf_horizons.build_horizon_bundle(
            m, now_ms, daily_plan=daily_plan, store=store).get(horizon)
    payload = prebuilt_payload or {}
    if not payload.get("available"):
        return None
    payload = qf_horizons.json_safe_copy(payload)
    payload["window_open_ms"], payload["window_close_ms"] = open_ms, close_ms
    if store is None:
        return {"horizon": horizon, "window_open_ms": open_ms, "window_close_ms": close_ms,
                "version": 0, "status": "ON-TRACK", "payload": payload}
    store.put_qf_horizon_plan(horizon, open_ms, close_ms, now_ms, 0, payload)
    return store.qf_horizon_plan(horizon, open_ms)


def monitor_horizon_plan(store, m, horizon: str, now_ms: int,
                         daily_plan: dict | None = None) -> tuple[dict | None, str | None]:
    """Silently check a pinned forecast; re-anchor only after its invalidation is crossed."""
    from core import qf_horizons
    row = ensure_horizon_plan(store, m, horizon, now_ms, daily_plan)
    if row is None:
        return None, None
    if store is None:
        return row, None
    if int(row.get("window_close_ms") or 0) <= int(now_ms):
        return row, None
    payload = row.get("payload") or {}
    if str(row.get("status") or "").upper() in ("INVALIDATED", "CLOSED", "GRADED", "SUPERSEDED"):
        return row, None
    price = getattr(getattr(m, "spot", None), "last", None)
    if not row.get("target_hit_ms"):
        candle_tf = {"4h": "1h", "1d": "4h", "1w": "1d", "1M": "1d"}[horizon]
        candle_ms = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}[candle_tf]
        candles = (getattr(getattr(m, "spot", None), "frames", None) or {}).get(candle_tf)
        if candles is not None and not candles.empty:
            ts = candles["timestamp"].astype("int64")
            created = max(int(row["window_open_ms"]), int(row.get("created_ms") or row["window_open_ms"]))
            observed = candles[(ts >= created) & (ts < min(int(now_ms), int(row["window_close_ms"])))]
            high = (payload.get("projected_high") or {}).get("price")
            low = (payload.get("projected_low") or {}).get("price")
            hit_rows = observed[
                ((observed["high"].astype(float) >= float(high)) if high is not None else False)
                | ((observed["low"].astype(float) <= float(low)) if low is not None else False)
            ]
            if not hit_rows.empty:
                hit_ms = min(int(hit_rows["timestamp"].astype("int64").iloc[0]) + candle_ms,
                             int(now_ms), int(row["window_close_ms"]))
                store.update_qf_horizon_plan(row["id"], "TARGET HIT", hit_ms,
                                             target_hit_ms=hit_ms)
                row["status"], row["target_hit_ms"] = "TARGET HIT", hit_ms
    if price is None:
        return row, None
    price = float(price)
    invalidation = payload.get("invalidation") or {}
    regime = str(payload.get("directional_regime") or payload.get("regime") or "neutral").lower()
    breached = ((invalidation.get("below") is not None and price <= float(invalidation["below"]))
                or (invalidation.get("above") is not None and price >= float(invalidation["above"])))
    if breached:
        if row.get("status") == "INVALIDATED":
            return row, None
        outcome = {"invalidation_breached": True, "price": round(price, 2),
                   "direction": regime, "mistake": "The anchored invalidation level was breached."}
        store.update_qf_horizon_plan(row["id"], "INVALIDATED", now_ms, outcome)
        new_payload = qf_horizons.build_horizon_bundle(
            m, now_ms, daily_plan=daily_plan, store=store).get(horizon) or {}
        if new_payload.get("available"):
            if horizon == "1d":
                shift = price - float(new_payload.get("origin") or price)
                new_payload["origin"] = price
                for key in ("projected_high", "projected_low"):
                    level = new_payload.get(key) or {}
                    if level.get("price") is not None:
                        level["price"] = round(float(level["price"]) + shift, 2)
                new_payload["invalidation"] = {
                    side: round(float(value) + shift, 2)
                    for side, value in (new_payload.get("invalidation") or {}).items()
                }
            new_payload = qf_horizons.json_safe_copy(new_payload)
            new_payload["window_open_ms"] = int(row["window_open_ms"])
            new_payload["window_close_ms"] = int(row["window_close_ms"])
            new_version = int(row.get("version") or 0) + 1
            store.put_qf_horizon_plan(
                horizon, row["window_open_ms"], row["window_close_ms"],
                now_ms, new_version, new_payload)
            updated = store.qf_horizon_plan(horizon, row["window_open_ms"])
            return updated or row, "INVALIDATED"
        return row, "INVALIDATED"

    if row.get("target_hit_ms") or row.get("status") == "TARGET HIT":
        return row, None
    high = (payload.get("projected_high") or {}).get("price")
    low = (payload.get("projected_low") or {}).get("price")
    if (high is not None and price >= float(high)) or (low is not None and price <= float(low)):
        store.update_qf_horizon_plan(row["id"], "TARGET HIT", now_ms, target_hit_ms=now_ms)
        row["status"], row["target_hit_ms"] = "TARGET HIT", now_ms
    elif row.get("status") != "ON-TRACK":
        store.update_qf_horizon_plan(row["id"], "ON-TRACK", now_ms)
        row["status"] = "ON-TRACK"
    return row, None


def persist_and_grade(store, m, now_ms: int, daily_plan: dict | None = None) -> dict:
    """Grade expired windows before creating or monitoring current-window anchors."""
    persisted = []
    from core import qf_horizons
    from core import quant_forecast as qf
    frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
    daily_graded = []
    for row in store.qf_due(now_ms):
        outcome = qf.score_plan(row["payload"], frames.get("1h"), row.get("closed_ms"))
        if outcome is not None and store.score_qf_plan(row["id"], outcome, now_ms):
            daily_graded.append(row["id"])
            if outcome.get("scored"):
                self_audit({**row, "outcome": outcome}, store=store)
    graded = []
    for row in store.qf_horizon_plan_due(now_ms):
        if str(row.get("status") or "").upper() == "SUPERSEDED":
            continue
        outcome = grade_horizon_forecast(row, frames)
        if outcome is not None:
            status = str(row.get("status") or "").upper()
            final_status = ("INVALIDATED" if status == "INVALIDATED" else
                            "TARGET HIT" if status == "TARGET HIT" or outcome.get("target_hit_ms")
                            else "CLOSED")
            store.update_qf_horizon_plan(row["id"], final_status, now_ms, outcome, score=True,
                                         target_hit_ms=outcome.get("target_hit_ms"))
            graded.append(row["id"])
            lesson = outcome.get("lesson") or outcome.get("mistake") or \
                "The forecast matched direction, levels, close, sequence and volatility."
            inserted = store.put_qf_selfaudit(
                "horizon", str(row.get("horizon") or ""), int(row.get("window_open_ms") or 0),
                int(row.get("version") or 0), int(row.get("created_ms") or now_ms), outcome, lesson)
            if inserted:
                record_audit_lesson(summary=lesson,
                                    root_cause=str(outcome.get("root_cause") or lesson),
                                    hit=outcome.get("verdict") == "MET")

    order = ("1M", "1w", "1d", "4h")
    existing = {}
    missing = []
    for horizon in order:
        open_ms, _ = qf_horizons.window_bounds(horizon, now_ms)
        row = store.qf_horizon_plan(horizon, open_ms)
        if row is None:
            missing.append(horizon)
        else:
            existing[horizon] = row.get("payload") or {}
    bundle = (qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=daily_plan, existing_horizons=existing, store=store) if missing else {})
    for horizon in order:
        row = ensure_horizon_plan(store, m, horizon, now_ms, daily_plan,
                                  prebuilt_payload=bundle.get(horizon))
        if row is not None and row.get("version") == 0:
            persisted.append(row["id"])
        if row is not None and int(row.get("window_close_ms") or 0) > int(now_ms):
            monitor_horizon_plan(store, m, horizon, now_ms, daily_plan)
    return {"persisted": persisted, "graded": graded, "daily_graded": daily_graded}


def latest(store, now_ms: int) -> dict | None:
    """The audit of the most recent scored morning plan within LOOKBACK_DAYS, or None."""
    since = int(now_ms) - LOOKBACK_DAYS * 86_400_000
    for row in store.qf_plans(limit=20):
        if row.get("version") == 0 and row.get("outcome") and int(row.get("day_ms") or 0) >= since:
            return self_audit(row, persist=hasattr(store, "put_qf_selfaudit"), store=store)
    return None
