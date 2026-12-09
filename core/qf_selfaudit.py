"""Self-audit card and persistent trader memory / learning helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from core.qf_audit_team import (
    DRIFT_MAX,
    DRIFT_MIN,
    SIGMA_MAX,
    SIGMA_MIN,
    VELOCITY_ELASTICITY_DEFAULT,
    VELOCITY_ELASTICITY_MAX,
    VELOCITY_ELASTICITY_MIN,
    clamp_calibration,
)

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
    entry_id: str | None = None,
    details: dict[str, Any] | None = None,
    preserve: bool = False,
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
    if entry_id is not None:
        entry["entry_id"] = str(entry_id)
        existing = next((item for item in state.setdefault("audit_entries", [])
                         if item.get("entry_id") == entry["entry_id"]), None)
        if existing is not None:
            return existing
    if details is not None:
        entry["details"] = details
    if preserve:
        entry["preserve"] = True
    entries: list[dict[str, Any]] = state.setdefault("audit_entries", [])
    entries.append(entry)
    state["audit_entries"] = (
        entries if preserve else
        [item for item in entries if item.get("preserve")]
        + [item for item in entries if not item.get("preserve")][-100:]
    )
    save_memory(state, path)
    return entry


def _persist_qf_grade(store, *, source: str, horizon: str, window_open_ms: int,
                      version: int, created_ms: int, outcome: dict, lesson: str,
                      hit: bool, memory_path: Path | None = None,
                      payload: dict | None = None) -> None:
    if (store is not None and hasattr(store, "qf_selfaudit_exists")
            and store.qf_selfaudit_exists(source, horizon, window_open_ms, version)):
        return
    outcome = dict(outcome)
    if source == "qf_plan":
        from core import qf_audit_team
        audit_payload = dict(payload or {})
        quantitative = audit_payload.get("quantitative") or {}
        if not audit_payload.get("factor_attribution") and quantitative.get("factor_attribution"):
            audit_payload["factor_attribution"] = quantitative["factor_attribution"]
        realized_close = outcome.get("close", outcome.get("actual_close"))
        realized_high = outcome.get("high", outcome.get("actual_high"))
        realized_low = outcome.get("low", outcome.get("actual_low"))
        origin = float(audit_payload.get("origin") or 0.0)
        actual_direction = (
            "BULLISH" if realized_close is not None and float(realized_close) > origin else
            "BEARISH" if realized_close is not None and float(realized_close) < origin else
            "RANGE")
        audit_outcome = {
            **outcome, "actual_high": realized_high, "actual_low": realized_low,
            "close": realized_close, "actual_direction": actual_direction,
        }
        audit = qf_audit_team.rectify(
            store, horizon, audit_payload, audit_outcome,
            str(audit_payload.get("status") or "CLOSED"), created_ms)
        outcome.update(audit)
        outcome["root_cause"] = audit["root_cause"]
        outcome["rectification_summary"] = audit["rectification_summary"]
    inserted = (store.put_qf_selfaudit(source, horizon, window_open_ms, version,
                                       created_ms, outcome, lesson)
                if store is not None else True)
    if inserted:
        record_audit_lesson(summary=lesson, root_cause=lesson, hit=hit, path=memory_path)


def _level_price(payload: dict, key: str) -> float | None:
    baseline = payload.get("initial_audit_baseline") or {}
    value = baseline.get(key) or payload.get(key)
    if isinstance(value, dict):
        value = value.get("price")
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) else None


def _audit_origin(payload: dict) -> float | None:
    baseline = payload.get("initial_audit_baseline") or {}
    try:
        origin = float(baseline.get("origin") or payload.get("origin") or 0.0)
    except (TypeError, ValueError):
        return None
    return origin if math.isfinite(origin) and origin > 0 else None


def verify_horizon_sync(bundle: dict[str, dict]) -> dict[str, dict]:
    """Assert that every available horizon's active levels agree across UI projections."""
    report: dict[str, dict] = {}
    errors = []
    for horizon in ("1h", "4h", "1d", "1w", "1M"):
        sim = bundle.get(horizon) or {}
        if not sim.get("available"):
            errors.append(f"{horizon}: horizon is unavailable")
            continue
        view = sim.get("active_scenario_view") or {}
        decision = sim.get("decision_card") or {}
        steps = view.get("step_breakdown") or sim.get("step_breakdown") or []
        overlay = view.get("chart_target_overlay") or {}
        target = (view.get("target") or {}).get("price")
        direction = str(view.get("direction") or "").upper()
        if direction != str(decision.get("overall_bias") or "").upper().replace(
                "RANGE-BOUND", "RANGE"):
            errors.append(f"{horizon}: active direction and decision-card bias differ")
        if target is None or overlay.get("price") is None or not math.isclose(
                float(target), float(overlay.get("price")), rel_tol=0.0, abs_tol=0.01):
            errors.append(f"{horizon}: active target and chart target overlay differ")
        if steps:
            last = steps[-1]
            scenario_b = str(view.get("status") or "").upper().startswith("SCENARIO B")
            if scenario_b:
                terminal = last.get("high" if direction == "BULLISH" else "low")
            else:
                terminal = last.get("close")
            if target is None or terminal is None or not math.isclose(
                    float(target), float(terminal), rel_tol=0.0, abs_tol=0.01):
                errors.append(f"{horizon}: active target and step-table terminal trajectory differ")
        else:
            errors.append(f"{horizon}: step breakdown is empty")
        report[horizon] = {
            "direction": direction,
            "decision_bias": decision.get("overall_bias"),
            "scenario": "B" if str(view.get("status") or "").upper().startswith("SCENARIO B") else "A",
            "target": target,
            "step_terminal": (
                steps[-1].get("high" if direction == "BULLISH" else "low")
                if steps and str(view.get("status") or "").upper().startswith("SCENARIO B")
                else steps[-1].get("close") if steps else None
            ),
            "chart_target": overlay.get("price"),
            "synchronized": True,
        }

    lower_scenario_b = any(
        str((bundle.get(horizon) or {}).get("plan_status") or "").upper().startswith("SCENARIO B")
        for horizon in ("1h", "4h", "1d")
    )
    if lower_scenario_b:
        for horizon in ("1w", "1M"):
            parent = bundle.get(horizon) or {}
            if not parent.get("available") or str(
                    (parent.get("active_scenario_view") or {}).get("status") or ""
            ).upper().startswith("SCENARIO B"):
                continue
            baseline = parent.get("initial_audit_baseline") or {}
            baseline_candles = baseline.get("projected_candles") or []
            scenario_a = parent.get("scenario_a") or {}
            audit_candles = scenario_a.get("projected_candles") or []
            active_candles = (parent.get("active_scenario_view") or {}).get(
                "projected_candles") or []

            def prices(candles):
                return [tuple(round(float(candle[key]), 2)
                              for key in ("open", "high", "low", "close"))
                        for candle in candles]

            if baseline_candles and audit_candles:
                base_prices = prices(baseline_candles)
                audit_prices = prices(audit_candles)
                if base_prices != audit_prices or (
                        active_candles and prices(active_candles) != base_prices):
                    errors.append(f"{horizon}: locked parent Scenario A candles changed")
            baseline_target = baseline.get("exact_target_price")
            active_target = ((parent.get("active_scenario_view") or {}).get("target") or {}).get(
                "price")
            if baseline_target is not None and active_target is not None and not math.isclose(
                    float(baseline_target), float(active_target), rel_tol=0.0, abs_tol=0.01):
                errors.append(f"{horizon}: locked parent Scenario A target changed")

    if errors:
        raise AssertionError("Cross-horizon synchronization failed: " + "; ".join(errors))
    return report


def _scenario_b_reversal_target(payload: dict) -> float | None:
    origin = _audit_origin(payload)
    if origin is None:
        return None
    try:
        sigma_dollars = abs(origin) * math.sqrt(sum(
            float(value) ** 2 for value in (payload.get("sigma_per_bar") or [])))
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(sigma_dollars):
        return None
    invalidation = payload.get("invalidation_a") or payload.get("invalidation") or {}
    regime = str(payload.get("directional_regime") or payload.get("regime") or "").lower()
    if regime == "bearish" and invalidation.get("above") is not None:
        try:
            level = float(invalidation["above"])
        except (TypeError, ValueError, OverflowError):
            return None
        wall = payload.get("dealer_call_wall")
        try:
            wall = float(wall)
        except (TypeError, ValueError, OverflowError):
            wall = None
        if wall is not None and math.isfinite(wall) and wall > level:
            return wall
        return round(origin + 2.0 * sigma_dollars, 2)
    if regime == "bullish" and invalidation.get("below") is not None:
        try:
            level = float(invalidation["below"])
        except (TypeError, ValueError, OverflowError):
            return None
        wall = payload.get("dealer_put_wall")
        try:
            wall = float(wall)
        except (TypeError, ValueError, OverflowError):
            wall = None
        if wall is not None and math.isfinite(wall) and wall < level:
            return wall
        return round(origin - 2.0 * sigma_dollars, 2)
    return None


def _window_open_candle_price(frame, window_open_ms: int) -> float | None:
    if frame is None or frame.empty or "timestamp" not in frame:
        return None
    timestamps = frame["timestamp"].astype("int64")
    opening = frame.loc[timestamps == int(window_open_ms)]
    if opening.empty:
        return None
    column = "open" if "open" in opening else "close" if "close" in opening else None
    if column is None:
        return None
    try:
        price = float(opening.iloc[0][column])
    except (TypeError, ValueError):
        return None
    return price if math.isfinite(price) and price > 0 else None


def _horizon_plan_issue(payload: dict, window_open_ms: int,
                        frames: dict | None = None,
                        candle_tf: str | None = None) -> str | None:
    origin = _audit_origin(payload)
    projected_high = _level_price(payload, "projected_high")
    projected_low = _level_price(payload, "projected_low")
    if origin is None or projected_high is None or projected_low is None:
        return None
    if projected_high - projected_low < origin * 0.001:
        return "projected range below 0.1% of origin"
    frame = (frames or {}).get(candle_tf) if candle_tf else None
    candle_origin = _window_open_candle_price(frame, window_open_ms)
    if candle_origin is not None and abs(origin - candle_origin) / candle_origin > 0.02:
        return "origin differs from window-open candle by more than 2%"
    return None


def cleanup_broken_audit_rows(store) -> int:
    """Supersede broken legacy plans and neutralize calibration learned from them."""
    if store is None:
        return 0
    now_ms = time.time_ns() // 1_000_000
    superseded = 0
    reset_horizons = set()
    for row in store.qf_horizon_plans(limit=10000):
        if str(row.get("status") or "").upper() == "SUPERSEDED":
            continue
        payload = row.get("payload") or {}
        window_open_ms = int(row.get("window_open_ms") or 0)
        origin = _audit_origin(payload)
        projected_high = _level_price(payload, "projected_high")
        projected_low = _level_price(payload, "projected_low")
        reason = None
        if (origin is not None and projected_high is not None
                and projected_low is not None
                and projected_high - projected_low < origin * 0.001):
            reason = "projected range below 0.1% of origin"
        baseline = payload.get("initial_audit_baseline") or {}
        baseline_origin = baseline.get("origin")
        try:
            baseline_origin = float(baseline_origin) if baseline_origin is not None else None
        except (TypeError, ValueError):
            baseline_origin = None
        if (reason is None and origin is not None and baseline_origin is not None
                and baseline_origin > 0
                and abs(origin - baseline_origin) / baseline_origin > 0.02):
            reason = "origin differs from window-open baseline by more than 2%"
        if (reason is None and int(row.get("created_ms") or 0) > window_open_ms
                and not baseline):
            reason = "legacy mid-window v1 origin"
        if reason is None:
            continue
        if store.update_qf_horizon_plan(
                row["id"], "SUPERSEDED", now_ms, score=True):
            superseded += 1
            if row.get("horizon") in ("4h", "1d"):
                reset_horizons.add(str(row["horizon"]))

    for horizon in reset_horizons:
        store.put_qf_calibration_state(
            horizon, {}, 1.0, 0.0, now_ms,
            "Reset to neutral after superseding broken audit rows",
            velocity_elasticity=1.0)
    return superseded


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
                memory_path=memory_path, payload=plan)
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
        _persist_qf_grade(
            store, source="qf_plan", horizon="1d",
            window_open_ms=int(plan.get("day_ms") or row.get("day_ms") or 0),
            version=int(plan.get("version") or row.get("version") or 0),
            created_ms=int(plan.get("created_ms") or row.get("created_ms") or 0),
            outcome={"scored": True, **o, "audit": audit}, lesson=note,
            hit=False, memory_path=memory_path, payload=plan)
    return audit


def grade_horizon_forecast(row: dict, frames: dict) -> dict | None:
    """Grade one closed 1h/4h/1d/1w/1M forecast against confirmed candles."""
    payload = row.get("payload") or {}
    audit_baseline = payload.get("initial_audit_baseline") or {}
    horizon = str(row.get("horizon") or payload.get("horizon") or "")
    tf = {"1h": "15m", "4h": "1h", "1d": "4h", "1w": "1d", "1M": "1d"}[horizon]
    df = frames.get(tf)
    if df is None or df.empty:
        return None
    window_open = int(row.get("window_open_ms") or audit_baseline.get(
        "window_open_ms") or payload.get("window_open_ms") or 0)
    start = window_open
    close = int(row.get("window_close_ms") or audit_baseline.get(
        "window_close_ms") or payload.get("window_close_ms") or 0)
    if close <= 0:
        return None
    bar_ms = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
              "1d": 86_400_000}[tf]
    candle_start = df["timestamp"].astype("int64")
    actual = df[(candle_start >= start) & (candle_start + bar_ms <= close)].sort_values("timestamp")
    if actual.empty:
        return None
    hi = float(actual["high"].astype(float).max())
    lo = float(actual["low"].astype(float).min())
    end = float(actual["close"].astype(float).iloc[-1])
    issue = _horizon_plan_issue(payload, window_open, {tf: df}, tf)
    if issue is not None:
        return None
    origin = _audit_origin(payload)
    if origin is None:
        return None
    projected_hi = _level_price(payload, "projected_high")
    projected_lo = _level_price(payload, "projected_low")
    if projected_hi is None or projected_lo is None:
        return None
    close_level = audit_baseline.get("projected_close") or payload.get("projected_close")
    projected_close = (float(close_level.get("price")) if isinstance(close_level, dict)
                       and close_level.get("price") is not None
                       else float(close_level) if close_level is not None else None)
    inv = ((payload.get("weekly_invalidation") or payload.get("invalidation") or {})
           if horizon == "1w" else payload.get("invalidation") or {})
    invalidation_held = True
    closes_in_window = actual["close"].astype(float)
    if inv.get("below") is not None:
        invalidation_held &= bool((closes_in_window >= float(inv["below"])).all())
    if inv.get("above") is not None:
        invalidation_held &= bool((closes_in_window <= float(inv["above"])).all())
    predicted = str(payload.get("directional_regime") or payload.get("regime") or "neutral").lower()
    range68 = payload.get("range_68") or ()
    range_width = (max(0.0, float(range68[1]) - float(range68[0]))
                   if isinstance(range68, (list, tuple)) and len(range68) >= 2 else 0.0)
    actual_in_range = (projected_lo <= end <= projected_hi
                       or (range_width > 0 and abs(end - origin) <= 0.5 * range_width))
    actual_direction = ("BULLISH" if end > origin else
                        "BEARISH" if end < origin else "RANGE")
    if predicted in ("neutral", "range", "range-bound", "sideways"):
        direction_hit = actual_in_range
        predicted_direction = "RANGE"
    else:
        predicted_direction = predicted.upper()
        direction_hit = actual_direction == predicted_direction
    high_hit_0_5pct = (
        projected_hi > 0 and abs(hi - projected_hi) / projected_hi <= 0.005)
    low_hit_0_5pct = (
        projected_lo > 0 and abs(lo - projected_lo) / projected_lo <= 0.005)

    def error(actual_value: float, projected_value: float | None) -> tuple[float | None, float | None]:
        if projected_value is None or projected_value == 0:
            return None, None
        delta = actual_value - projected_value
        return round(delta, 2), round(delta / projected_value * 100.0, 4)

    high_error_usd, high_error_pct = error(hi, projected_hi)
    low_error_usd, low_error_pct = error(lo, projected_lo)
    close_error_usd, close_error_pct = error(end, projected_close)
    exact_level = ((audit_baseline.get("exact_target_price")
                    or payload.get("exact_target_price"))
                   if horizon in ("1h", "4h", "1d", "1w", "1M") else None)
    exact_level = float(exact_level) if exact_level is not None else None
    exact_level_error_usd, exact_level_error_pct = error(end, exact_level)

    def target_touch_ms(target: dict, earliest_ms: int | None = None) -> int | None:
        if not isinstance(target, dict) or target.get("price") is None:
            return None
        target_price = float(target["price"])
        name = str(target.get("name") or target.get("side") or "").lower()
        is_high = ("high" in name or name in ("up", "upper", "bullish")
                   or (not name and target_price >= origin))
        observations = actual
        if earliest_ms is not None:
            observations = observations[
                observations["timestamp"].astype("int64") >= int(earliest_ms)]
        touched = (observations["high"].astype(float) >= target_price if is_high
                   else observations["low"].astype(float) <= target_price)
        matches = observations.loc[touched]
        if matches.empty:
            return None
        return int(matches["timestamp"].astype("int64").iloc[0]) + bar_ms

    def target_was_touched(target: dict) -> bool:
        return target_touch_ms(target) is not None

    def invalidation_hit(levels: dict, observations: pd.DataFrame = actual) -> bool:
        if observations.empty:
            return False
        observed_closes = observations["close"].astype(float)
        return bool(
            levels.get("below") is not None
            and bool((observed_closes <= float(levels["below"])).any())
            or levels.get("above") is not None
            and bool((observed_closes >= float(levels["above"])).any()))

    sequence = payload.get("path_sequence") or {}
    first_target = sequence.get("first_target") or payload.get("first_target") or {}
    second_target = sequence.get("second_target") or payload.get("second_target") or {}
    exact_target = ({"price": exact_level,
                     "name": "projected_high" if exact_level >= origin else "projected_low"}
                    if exact_level is not None else {})
    if horizon in ("1h", "4h", "1d", "1w", "1M") and exact_target:
        exact_target_touch_ms = target_touch_ms(exact_target)
        first_target_touch_ms = exact_target_touch_ms
        second_target_touch_ms = None
        sequence_evaluated = exact_target_touch_ms is not None
        sequence_hit = bool(exact_target_touch_ms is not None)
    else:
        exact_target_touch_ms = None
        first_target_touch_ms = target_touch_ms(first_target)
        second_target_touch_ms = target_touch_ms(second_target)
        sequence_evaluated = (first_target_touch_ms is not None and second_target_touch_ms is not None
                              and first_target_touch_ms != second_target_touch_ms)
        sequence_hit = bool(sequence_evaluated and first_target_touch_ms < second_target_touch_ms)

    target_hits = actual[
        (actual["high"].astype(float) >= projected_hi)
        | (actual["low"].astype(float) <= projected_lo)
    ]
    target_hit_ms = (exact_target_touch_ms if horizon in ("1h", "4h", "1d", "1w", "1M") and exact_target
                     else int(target_hits["timestamp"].astype("int64").iloc[0]) + bar_ms
                     if not target_hits.empty else None)
    scenario_a = payload.get("scenario_a") or {}
    a_targets = (
        scenario_a.get("first_target") or first_target,
        scenario_a.get("second_target") or second_target,
    )
    scenario_a_hit = (exact_target_touch_ms is not None
                      if horizon in ("1h", "4h", "1d", "1w", "1M") and exact_target
                      else any(target_was_touched(target) for target in a_targets))
    scenario_b_target = payload.get("scenario_b_target") or (
        payload.get("scenario_b_plan") or {}).get("target") or {}
    invalidation_a = payload.get("invalidation_a") or payload.get("invalidation") or {}
    invalidation_b = payload.get("invalidation_b") or {}
    a_breach_mask = np.zeros(len(actual), dtype=bool)
    actual_closes = actual["close"].astype(float).to_numpy()
    if invalidation_a.get("below") is not None:
        a_breach_mask |= actual_closes <= float(invalidation_a["below"])
    if invalidation_a.get("above") is not None:
        a_breach_mask |= actual_closes >= float(invalidation_a["above"])
    a_breach_rows = actual[a_breach_mask]
    invalidation_a_breached = not a_breach_rows.empty
    activation_after_ms = (
        int(a_breach_rows["timestamp"].astype("int64").iloc[0]) + bar_ms
        if invalidation_a_breached else close)
    after_activation = actual[
        actual["timestamp"].astype("int64") >= activation_after_ms]
    invalidation_b_breached = invalidation_hit(invalidation_b, after_activation)
    double_invalidated = invalidation_a_breached and invalidation_b_breached
    quantified_scenario_b_target = (
        _scenario_b_reversal_target(payload) if invalidation_a_breached else None)
    scenario_b_hit = False
    if quantified_scenario_b_target is not None and quantified_scenario_b_target > 0 \
            and not after_activation.empty:
        regime = str(payload.get("directional_regime") or payload.get("regime") or "").lower()
        if regime == "bearish":
            realized_reversal = float(after_activation["high"].astype(float).max())
        elif regime == "bullish":
            realized_reversal = float(after_activation["low"].astype(float).min())
        else:
            realized_reversal = None
        if realized_reversal is not None:
            scenario_b_hit = (
                abs(realized_reversal - quantified_scenario_b_target)
                / quantified_scenario_b_target <= 0.0075)
    scenario_b_recovery = (
        invalidation_a_breached
        and target_touch_ms(scenario_b_target, activation_after_ms) is not None)
    closes = actual["close"].astype(float).to_numpy()
    if len(closes) > 1:
        returns = np.diff(np.log(closes))
        annualized = float(np.std(returns, ddof=1)) * math.sqrt(365 * 86_400_000 / bar_ms)
    else:
        returns = np.asarray([], dtype=float)
        annualized = max(hi - lo, 0.0) / max(origin, 1e-9) * math.sqrt(
            365 * 86_400_000 / max(close - start, 1))
    expected_step_sigma = float(payload.get("expected_step_sigma") or 0.0)
    projected_candle_ms = int(
        payload.get("projected_candle_ms")
        or {"1h": 900_000, "4h": 3_600_000, "1d": 14_400_000,
            "1w": 86_400_000, "1M": 604_800_000}[horizon])
    realized_velocity_ratio = (
        max(
            (abs(float(np.sum(returns[index:index + 3])))
             * math.sqrt(projected_candle_ms / (3 * bar_ms))
             / max(expected_step_sigma, 1e-6)
             for index in range(max(len(returns) - 2, 0))),
            default=0.0,
        )
        if expected_step_sigma > 0.0 else
        float(payload.get("velocity_ratio") or 0.0)
    )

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
    if (horizon in ("1h", "4h", "1d", "1w", "1M") and exact_level_error_pct is not None
            and abs(exact_level_error_pct) > 0.5):
        issues.append(f"exact destination error was {abs(exact_level_error_pct):.2f}%")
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
    verdict = ("INVALIDATED" if double_invalidated or not invalidation_held
               else "MET" if not issues else "MISSED")
    outcome = {
        "horizon": horizon,
        "window_open_ms": window_open,
        "origin": origin,
        "locked_exact_target": exact_level,
        "projected_high": round(projected_hi, 2),
        "projected_low": round(projected_lo, 2),
        "projected_close": projected_close,
        "realized_high": round(hi, 2),
        "realized_low": round(lo, 2),
        "realized_close": round(end, 2),
        "verdict": verdict,
        "root_cause": root_cause,
        "direction_hit": bool(direction_hit),
        "predicted_direction": predicted_direction,
        "actual_direction": actual_direction,
        "invalidation_held": bool(invalidation_held),
        "invalidation_wick_touched": bool(
            (inv.get("below") is not None
             and lo <= float(inv["below"]))
            or (inv.get("above") is not None
                and hi >= float(inv["above"]))),
        "scenario_a_wick_touched": bool(
            (invalidation_a.get("below") is not None
             and float(actual["low"].astype(float).min()) <= float(invalidation_a["below"]))
            or (invalidation_a.get("above") is not None
                and float(actual["high"].astype(float).max()) >= float(invalidation_a["above"]))),
        "scenario_b_wick_touched": bool(
            (invalidation_b.get("below") is not None
             and float(after_activation["low"].astype(float).min()) <= float(invalidation_b["below"]))
            or (invalidation_b.get("above") is not None
                and float(after_activation["high"].astype(float).max()) >= float(invalidation_b["above"]))),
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
        "exact_target_price": exact_level,
        "exact_level_error_usd": exact_level_error_usd,
        "exact_level_error_pct": exact_level_error_pct,
        "projected_close": projected_close,
        "sequence_hit": sequence_hit,
        "sequence_evaluated": bool(sequence_evaluated),
        "first_target_touch_ms": first_target_touch_ms,
        "second_target_touch_ms": second_target_touch_ms,
        "exact_target_touch_ms": exact_target_touch_ms,
        "target_hit_ms": target_hit_ms,
        "scenario_a_hit": bool(scenario_a_hit),
        "scenario_b_recovery": bool(scenario_b_recovery),
        "scenario_b_target": quantified_scenario_b_target,
        "scenario_b_hit": bool(scenario_b_hit),
        "invalidation_a_breached": bool(invalidation_a_breached),
        "invalidation_b_breached": bool(invalidation_b_breached),
        "double_invalidated": bool(double_invalidated),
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
        "realized_velocity_ratio": round(realized_velocity_ratio, 6),
        "actual_start_ms": int(actual["timestamp"].astype("int64").iloc[0]),
        "actual_end_ms": int(actual["timestamp"].astype("int64").iloc[-1]) + bar_ms,
        "lesson": lesson,
        "mistake": None if not issues else lesson,
    }
    return outcome


def grade_daily_decision(row: dict, frames: dict) -> dict | None:
    """Grade a locked daily decision against a complete set of hourly closes."""
    from core import qf_horizons

    frame = frames.get("1h")
    if frame is None or frame.empty:
        return None
    opened = int(row.get("window_open_ms") or 0)
    closed = int(row.get("window_close_ms") or 0)
    if closed <= opened:
        return None
    stamps = frame["timestamp"].astype("int64")
    actual = frame[(stamps >= opened) & (stamps + 3_600_000 <= closed)].sort_values("timestamp")
    if actual.empty or int(actual["timestamp"].astype("int64").iloc[-1]) + 3_600_000 < closed:
        return None
    payload = row.get("payload") or {}
    levels = payload.get("active_levels") or {}
    high = float(actual["high"].astype(float).max())
    low = float(actual["low"].astype(float).min())
    close = float(actual["close"].astype(float).iloc[-1])
    origin = float(payload.get("origin") or levels.get("origin") or 0.0)
    target = payload.get("target_price")
    invalidation = levels.get("invalidation") or {}
    direction = str(payload.get("predicted_direction") or "range-bound").lower()
    if direction == "bullish":
        direction_hit = close > origin
        target_hit = target is not None and high >= float(target)
    elif direction == "bearish":
        direction_hit = close < origin
        target_hit = target is not None and low <= float(target)
    else:
        range68 = payload.get("range_68") or []
        direction_hit = bool(
            len(range68) >= 2 and float(range68[0]) <= close <= float(range68[1]))
        target_hit = direction_hit
    closes = actual["close"].astype(float)
    invalidation_breached = bool(
        (invalidation.get("below") is not None
         and (closes <= float(invalidation["below"])).any())
        or (invalidation.get("above") is not None
            and (closes >= float(invalidation["above"])).any())
    )
    expected_range = payload.get("expected_range")
    realized_range = high - low
    volatility_miss = False
    if expected_range is not None and float(expected_range) > 0.0:
        ratio = realized_range / float(expected_range)
        volatility_miss = ratio > 1.5 or ratio < 0.5
    reasons = []
    if invalidation_breached:
        reasons.append("invalidation_close_breach")
    if not direction_hit:
        reasons.append("direction_miss")
    if not target_hit:
        reasons.append("exact_destination_miss")
    if volatility_miss:
        reasons.append("volatility_tier_miss")
    root_cause = reasons[0] if reasons else "no_material_miss"
    return {
        "window_open_ms": opened,
        "window_close_ms": closed,
        "predicted_direction": direction,
        "actual_direction": ("bullish" if close > origin else
                             "bearish" if close < origin else "range-bound"),
        "direction_hit": bool(direction_hit),
        "target_hit": bool(target_hit),
        "target_price": float(target) if target is not None else None,
        "invalidation_breached": invalidation_breached,
        "invalidation": qf_horizons.json_safe_copy(invalidation),
        "realized_high": round(high, 2),
        "realized_low": round(low, 2),
        "realized_close": round(close, 2),
        "realized_range": round(realized_range, 2),
        "expected_range": expected_range,
        "volatility_tier_miss": volatility_miss,
        "call_hit": not reasons,
        "verdict": "MET" if not reasons else "INVALIDATED" if invalidation_breached else "MISSED",
        "root_cause": root_cause,
        "miss_reasons": reasons,
        "confluences": [item.get("key") for item in payload.get("confluences") or []],
        "scored_ms": closed,
    }


def get_calibrated_sigma_multiplier(store, horizon: str) -> dict[str, Any]:
    """Blend recent realized ranges with a neutral prior and estimate directional close drift."""
    if store is None:
        return {"sigma_multiplier": 1.0, "drift_bias_adjustment": 0.0, "samples": 0,
                "factor_weight_multipliers": {},
                "velocity_elasticity": VELOCITY_ELASTICITY_DEFAULT}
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
        sigma_multiplier = clamp_calibration(sigma_multiplier, SIGMA_MIN, SIGMA_MAX)
    drift_bias_adjustment = 0.0
    if drift_errors:
        signs = [1 if error > 0 else -1 for error in drift_errors if error != 0]
        if signs:
            dominant_sign = 1 if sum(signs) > 0 else -1
            consistency = sum(sign == dominant_sign for sign in signs) / len(signs)
            if consistency >= 0.60:
                mean_error = sum(drift_errors) / len(drift_errors)
                drift_bias_adjustment = clamp_calibration(
                    mean_error * 0.25, DRIFT_MIN, DRIFT_MAX)
    state = (store.qf_calibration_state(horizon)
             if hasattr(store, "qf_calibration_state") else None)
    if state:
        sigma_multiplier = clamp_calibration(
            state.get("sigma_multiplier", 1.0), SIGMA_MIN, SIGMA_MAX)
        drift_bias_adjustment = clamp_calibration(
            state.get("drift_bias_adjustment", 0.0), DRIFT_MIN, DRIFT_MAX)
    try:
        velocity_elasticity = float(
            (state or {}).get("velocity_elasticity", VELOCITY_ELASTICITY_DEFAULT))
    except (TypeError, ValueError):
        velocity_elasticity = VELOCITY_ELASTICITY_DEFAULT
    velocity_elasticity = clamp_calibration(
        velocity_elasticity, VELOCITY_ELASTICITY_MIN, VELOCITY_ELASTICITY_MAX)
    return {
        "sigma_multiplier": round(sigma_multiplier, 4),
        "drift_bias_adjustment": round(drift_bias_adjustment, 4),
        "samples": len(ratios),
        "velocity_elasticity": round(velocity_elasticity, 4),
        "factor_weight_multipliers": dict(
            (state or {}).get("factor_multipliers") or {}),
    }


def effective_sigma_calibration(store, horizon: str, market, now_ms: int,
                                expected_range: float) -> dict[str, float]:
    """Blend closed-window sigma learning with the current window's range innovation."""
    from core import qf_horizons

    history = get_calibrated_sigma_multiplier(store, horizon)
    window_open, window_close = qf_horizons.window_bounds(horizon, now_ms)
    fraction_elapsed = max(
        0.0, min(1.0, (int(now_ms) - window_open) / max(window_close - window_open, 1)))
    expected_elapsed = max(
        float(expected_range) * history["sigma_multiplier"]
        * math.sqrt(max(fraction_elapsed, 1e-6)),
        1e-6,
    )
    spec = qf_horizons.HORIZONS[horizon]
    frames = (getattr(getattr(market, "spot", None), "frames", None) or {})
    frame = frames.get(spec.base_candle)
    realized_range = 0.0
    if frame is not None and not frame.empty:
        timestamps = frame["timestamp"].astype("int64")
        observed = frame[(timestamps >= window_open) & (timestamps <= int(now_ms))]
        if not observed.empty:
            high = float(observed["high"].astype(float).max())
            low = float(observed["low"].astype(float).min())
            price = getattr(getattr(market, "spot", None), "last", None)
            high = max(high, float(price)) if price is not None else high
            low = min(low, float(price)) if price is not None else low
            realized_range = max(high - low, 0.0)
    rho_live = realized_range / expected_elapsed
    drift_bias = float(history["drift_bias_adjustment"])
    spot = float(getattr(getattr(market, "spot", None), "last", 0.0) or 0.0)
    window_origin = spot
    if frame is not None and not frame.empty:
        timestamps = frame["timestamp"].astype("int64")
        first_candle = frame.loc[timestamps >= window_open]
        if not first_candle.empty:
            row = first_candle.iloc[0]
            window_origin = float(row.get("open") or row.get("close") or spot)
    follow_through_z = (
        math.copysign(1.0, drift_bias)
        * math.log(max(spot, 1e-6) / max(window_origin, 1e-6))
        / max(float(expected_range) / max(2.0 * window_origin, 1e-6), 1e-6)
        if drift_bias and spot > 0.0 and window_origin > 0.0 else 0.0
    )
    follow_through_discount = math.exp(
        -0.5 * max(0.0, follow_through_z) ** 2)
    effective_history = 1.0 + (
        history["sigma_multiplier"] - 1.0) * follow_through_discount
    effective_drift_bias = drift_bias * follow_through_discount
    effective = max(
        0.65,
        min(2.25, effective_history
            * math.exp(0.35 * math.log(
                max(1.0, rho_live) if fraction_elapsed >= 0.05 else 1.0))),
    )
    return {
        "sigma_multiplier": history["sigma_multiplier"],
        "effective_drift_bias_adjustment": effective_drift_bias,
        "effective_sigma_mult": effective,
        "rho_live": rho_live,
        "z_follow_through": follow_through_z,
        "follow_through_discount": follow_through_discount,
        "realized_range_so_far": realized_range,
        "expected_range_elapsed": expected_elapsed,
        "velocity_elasticity": history["velocity_elasticity"],
    }


def horizon_audit(store, horizon: str, frames: dict) -> dict:
    """Latest closed-window summary and plain mistake review for one horizon."""
    rows = store.qf_horizon_plans(horizon=horizon, limit=50)
    scored = [row for row in rows if row.get("scored_ms") is not None and row.get("outcome")]
    logbook = store.qf_selfaudits(horizon=horizon, limit=10)
    double_windows = {
        int(item.get("window_open_ms") or 0) for item in logbook
        if (item.get("outcome") or {}).get("double_invalidated")
    }
    double_failures = len(double_windows)
    if not scored:
        calibration = get_calibrated_sigma_multiplier(store, horizon)
        return {"horizon": horizon, "windows": 0, "direction_hit": 0,
                "invalidation_held": 0, "high_hit": 0, "low_hit": 0,
                "scenario_a_hits": 0, "scenario_b_recoveries": 0,
                "double_failures": double_failures,
                "latest": None, "mistake": "No closed-window result yet.", "logbook": logbook,
                "calibration_multiplier": calibration["sigma_multiplier"],
                "drift_bias_adjustment": calibration["drift_bias_adjustment"],
                "velocity_elasticity": calibration["velocity_elasticity"],
                "velocity_expansion_factor": None, "htf_clamp_weight": None,
                "effective_sigma_mult": None}
    keys = ("direction_hit", "invalidation_held", "high_hit", "low_hit", "volatility_tier_hit")
    out = {"horizon": horizon, "windows": len(scored)}
    out.update({key: sum(1 for row in scored if row["outcome"].get(key)) for key in keys})
    out["scenario_a_hits"] = sum(
        1 for row in scored if row["outcome"].get("scenario_a_hit"))
    out["scenario_b_recoveries"] = sum(
        1 for row in scored if row["outcome"].get("scenario_b_recovery"))
    out["double_failures"] = max(
        double_failures,
        sum(1 for row in scored if row["outcome"].get("double_invalidated")))
    latest = scored[0]["outcome"]
    out["latest"] = latest
    out["mistake"] = latest.get("mistake") or latest.get("lesson") or \
        "No mistake: direction, limits and projected levels held."
    out["latest_verdict"] = latest.get("verdict") or (
        "MISSED" if latest.get("mistake") else "MET")
    out["root_cause"] = latest.get("root_cause") or out["mistake"]
    out["rectification_summary"] = latest.get("rectification_summary") or \
        "No Audit Team rectification recorded."
    out["logbook"] = logbook
    calibration = get_calibrated_sigma_multiplier(store, horizon)
    out["calibration_multiplier"] = calibration["sigma_multiplier"]
    out["drift_bias_adjustment"] = calibration["drift_bias_adjustment"]
    out["velocity_elasticity"] = calibration["velocity_elasticity"]
    out["velocity_expansion_factor"] = latest.get("velocity_expansion_factor")
    out["htf_clamp_weight"] = latest.get("htf_clamp_weight")
    out["effective_sigma_mult"] = latest.get("effective_sigma_mult")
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
    verdict = str(outcome.get("verdict") or "").upper()
    if verdict not in ("MET", "MISSED", "INVALIDATED"):
        verdict = ("MET" if outcome.get("high_hit") and outcome.get("low_hit")
                   and close is not None and close >= 99.5 else "MISSED")
    met = verdict == "MET"
    payload = row.get("payload") or {}
    return {
        "horizon": horizon,
        "window_open_ms": int(row.get("window_open_ms") or 0),
        "window_close_ms": int(row.get("window_close_ms") or 0),
        "met": met,
        "verdict": verdict,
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
            return row
    if prebuilt_payload is None:
        prebuilt_payload = qf_horizons.build_horizon_bundle(
            m, now_ms, daily_plan=daily_plan, store=store).get(horizon)
    payload = prebuilt_payload or {}
    if not payload.get("available"):
        return None
    payload = qf_horizons.json_safe_copy(payload)
    payload["window_open_ms"], payload["window_close_ms"] = open_ms, close_ms
    frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
    base_candle = qf_horizons.HORIZONS[horizon].base_candle
    if _horizon_plan_issue(payload, open_ms, frames, base_candle) is not None:
        return None
    if store is None:
        return {"horizon": horizon, "window_open_ms": open_ms, "window_close_ms": close_ms,
                "version": 0, "status": "SCENARIO A ACTIVE", "payload": payload}
    store.put_qf_horizon_plan(
        horizon, open_ms, close_ms, now_ms, 0, payload, status="SCENARIO A ACTIVE")
    return store.qf_horizon_plan(horizon, open_ms)


def _level_label(levels: dict) -> str:
    return " / ".join(
        f"{side} ${float(value):,.2f}" for side, value in (levels or {}).items())


def _queue_scenario_b_activation_alert(store, row: dict, payload: dict,
                                       breach_ms: int, breach_price: float | None) -> None:
    if store is None or not hasattr(store, "add_market_alert"):
        return
    from core import qf_horizons

    view = qf_horizons.active_scenario_view(payload, "SCENARIO B ACTIVE")
    target = (view.get("target") or {}).get("price")
    zone = view.get("trade_zone") or {}
    invalidation_a = (payload.get("weekly_invalidation") if row.get("horizon") == "1w"
                      else None) or payload.get("invalidation_a") or payload.get("invalidation") or {}
    invalidation_b = view.get("invalidation") or {}
    zone_label = (f"${float(zone['low']):,.2f}–${float(zone['high']):,.2f}"
                  if zone.get("low") is not None and zone.get("high") is not None else "unavailable")
    time_label = datetime.fromtimestamp(
        int(breach_ms) / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    price_label = f"${float(breach_price):,.2f}" if breach_price is not None else "unavailable"
    horizon = str(row.get("horizon") or "").upper()
    opened = int(row.get("window_open_ms") or 0)
    version = int(row.get("version") or 0)
    headline = (
        f"{horizon} SCENARIO B ACTIVE · Scenario A invalidation "
        f"{_level_label(invalidation_a)} breached at {price_label} ({time_label}). "
        f"Active {view.get('direction')} target "
        f"{f'${float(target):,.2f}' if target is not None else 'unavailable'} "
        f"· Scenario B invalidation {_level_label(invalidation_b)} "
        f"· reversal zone {zone_label}.")
    store.add_market_alert(
        int(breach_ms), "qf_scenario_b_active",
        f"qf-horizon:{row.get('horizon')}:{opened}:v{version}:SCENARIO_B_ACTIVE",
        headline, breach_price)


def _queue_double_invalidation_reanchor_alert(store, row: dict, now_ms: int) -> None:
    if store is None or not hasattr(store, "add_market_alert"):
        return
    payload = row.get("payload") or {}
    horizon = str(row.get("horizon") or "")
    opened = int(row.get("window_open_ms") or 0)
    version = int(row.get("version") or 0)
    target = payload.get("exact_target_price")
    target_text = f"${float(target):,.2f}" if target is not None else "unavailable"
    origin = payload.get("origin")
    origin_text = f"${float(origin):,.2f}" if origin is not None else "unavailable"
    store.add_market_alert(
        int(now_ms), "qf_double_invalidation_reanchor",
        f"qf-horizon:{horizon}:{opened}:v{version}:DOUBLE_INVALIDATION_REANCHOR",
        f"{horizon.upper()} DOUBLE INVALIDATION · calibrated v{version} re-anchor active "
        f"at {origin_text}; new Scenario A destination {target_text}. "
        f"Scheduled window anchor {opened}.",
        float(origin) if origin is not None else None)


def _recover_double_invalidated_plan(store, m, row: dict, postmortem: dict,
                                     now_ms: int, daily_plan: dict | None) -> dict:
    """Persist a failed version and create an idempotent replacement for its window."""
    from core import qf_horizons

    horizon = str(row["horizon"])
    open_ms, close_ms = int(row["window_open_ms"]), int(row["window_close_ms"])
    version = int(row.get("version") or 0)
    if not store.update_qf_horizon_plan(
            row["id"], "DOUBLE INVALIDATION — DRAWING BOARD", now_ms,
            postmortem, score=True):
        raise RuntimeError(f"Could not persist {horizon} double-invalidation post-mortem.")

    lesson = (
        f"{horizon} DOUBLE INVALIDATION: Scenario A breached at "
        f"{postmortem.get('scenario_a_breach_ms')}; Scenario B breached at "
        f"{postmortem.get('scenario_b_breach_ms')}. "
        f"{postmortem.get('root_cause', 'Root cause unavailable.')}"
    )
    store.put_qf_selfaudit(
        "horizon_double", horizon, open_ms, version, now_ms, postmortem, lesson)
    record_audit_lesson(
        summary=lesson,
        root_cause=str(postmortem.get("root_cause") or "DOUBLE INVALIDATION"),
        helpful_clues=[f"scenario A breach: {postmortem.get('scenario_a_breach_ms')}",
                       f"scenario B breach: {postmortem.get('scenario_b_breach_ms')}"],
        entry_id=f"horizon-double:{horizon}:{open_ms}:v{version}",
        details={"failed_plan": row.get("payload") or {}, "postmortem": postmortem},
        preserve=True,
    )

    latest = store.qf_horizon_plan(horizon, open_ms)
    latest_payload = (latest or {}).get("payload") or {}
    recovery = latest_payload.get("auto_recovery")
    if latest is not None and latest.get("id") != row.get("id") and isinstance(recovery, dict):
        if recovery.get("failed_version") == version:
            _queue_double_invalidation_reanchor_alert(store, latest, now_ms)
            return latest

    existing_horizons: dict[str, dict] = {}
    for name in ("1M", "1w", "1d", "4h", "1h"):
        if name == horizon:
            continue
        other_open_ms, _ = qf_horizons.window_bounds(name, now_ms)
        other = store.qf_horizon_plan(name, other_open_ms)
        if other is not None and (other.get("payload") or {}).get("available"):
            existing_horizons[name] = other["payload"]
    rebuilt = qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=daily_plan, store=store,
        existing_horizons=existing_horizons,
    )
    replacement = rebuilt.get(horizon) or {}
    if not replacement.get("available") or replacement.get("origin") is None:
        raise RuntimeError(f"Could not build an anchored replacement {horizon} plan.")

    replacement = qf_horizons.json_safe_copy(replacement)
    replacement["window_open_ms"], replacement["window_close_ms"] = open_ms, close_ms
    frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
    if _horizon_plan_issue(
            replacement, open_ms, frames, qf_horizons.HORIZONS[horizon].base_candle):
        raise RuntimeError(f"Refusing to persist an invalid replacement {horizon} plan.")
    replacement["auto_recovery"] = {
        "source": "horizon_double",
        "failed_version": version,
        "recovered_at_ms": int(now_ms),
        "breach_timestamps": postmortem.get("breach_timestamps", {}),
        "root_cause": postmortem.get("root_cause"),
        "velocity_elasticity": postmortem.get("velocity_elasticity"),
    }
    versions = store.qf_horizon_plans(horizon=horizon, limit=10000)
    next_version = max(
        (int(item["version"]) for item in versions
         if int(item["window_open_ms"]) == open_ms),
        default=version,
    ) + 1
    store.put_qf_horizon_plan(
        horizon, open_ms, close_ms, now_ms, next_version, replacement,
        status="SCENARIO A ACTIVE",
    )
    active = store.qf_horizon_plan(horizon, open_ms)
    if active is None or not isinstance((active.get("payload") or {}).get("auto_recovery"), dict):
        raise RuntimeError(f"Replacement {horizon} plan was not persisted.")
    _queue_double_invalidation_reanchor_alert(store, active, now_ms)
    return active


def recalibrate_horizon_anchors_once(store, m, now_ms: int,
                                     daily_plan: dict | None = None) -> dict:
    """Create one replacement version of the active Monday and daily horizon anchors."""
    from core import qf_horizons
    if store is None:
        raise ValueError("A persistent store is required to recalibrate locked anchors.")
    horizons = ("1w", "1d")
    anchors = {name: qf_horizons.window_bounds(name, now_ms) for name in horizons}
    existing = {
        name: store.qf_horizon_plan(name, anchors[name][0])
        for name in horizons
    }
    needs_rebuild = []
    blocked = []
    for name in horizons:
        row = existing[name]
        if row is not None:
            payload = row.get("payload") or {}
            marker = (row.get("payload") or {}).get("recalibration")
            if isinstance(marker, dict) and marker.get("anchor_open_ms") == anchors[name][0]:
                continue
            outcome = row.get("outcome") or {}
            both_invalidated = (
                bool(outcome.get("double_invalidated"))
                or bool(outcome.get("invalidation_a_breached")
                        and outcome.get("invalidation_b_breached"))
            )
            if isinstance(payload.get("auto_recovery"), dict):
                continue
            if not both_invalidated:
                blocked.append(name)
                continue
        if anchors[name][1] > int(now_ms):
            needs_rebuild.append(name)
    if not needs_rebuild:
        return {"recalibrated": (), "rows": existing, "blocked": tuple(blocked)}

    rebuilt = qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=daily_plan, store=store)
    recalibrated = []
    for name in needs_rebuild:
        payload = rebuilt.get(name) or {}
        if not payload.get("available"):
            continue
        open_ms, close_ms = anchors[name]
        previous = existing[name]
        previous_version = int(previous.get("version") or 0) if previous else -1
        if previous is not None:
            store.update_qf_horizon_plan(
                previous["id"], "SUPERSEDED", now_ms,
                {"state": "SUPERSEDED", "reason": "one-time anchor recalibration",
                 "superseded_by_version": previous_version + 1})
        payload = qf_horizons.json_safe_copy(payload)
        payload["window_open_ms"] = open_ms
        payload["window_close_ms"] = close_ms
        frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
        if _horizon_plan_issue(
                payload, open_ms, frames, qf_horizons.HORIZONS[name].base_candle):
            raise RuntimeError(f"Refusing to persist an invalid recalibrated {name} plan.")
        payload["recalibration"] = {
            "anchor_open_ms": open_ms,
            "recalibrated_at_ms": int(now_ms),
            "source_version": previous_version if previous is not None else None,
        }
        store.put_qf_horizon_plan(
            name, open_ms, close_ms, now_ms, previous_version + 1, payload,
            status="SCENARIO A ACTIVE")
        existing[name] = store.qf_horizon_plan(name, open_ms)
        recalibrated.append(name)
    return {"recalibrated": tuple(recalibrated), "rows": existing,
            "blocked": tuple(blocked)}


def monitor_horizon_plan(store, m, horizon: str, now_ms: int,
                         daily_plan: dict | None = None) -> tuple[dict | None, str | None]:
    """Advance the locked scenario state without changing its anchor payload."""
    from core import qf_audit_team
    row = ensure_horizon_plan(store, m, horizon, now_ms, daily_plan)
    if row is None:
        return None, None
    if store is None:
        return row, None
    if int(row.get("window_close_ms") or 0) <= int(now_ms):
        return row, None
    payload = row.get("payload") or {}
    status = str(row.get("status") or "SCENARIO A ACTIVE").upper()
    if status == "DOUBLE INVALIDATION — DRAWING BOARD":
        recovered = _recover_double_invalidated_plan(
            store, m, row, row.get("outcome") or {}, now_ms, daily_plan)
        return recovered, "DOUBLE INVALIDATION — DRAWING BOARD"
    if status in ("SCENARIO B TARGET HIT", "CLOSED", "GRADED", "SUPERSEDED"):
        return row, None
    price = getattr(getattr(m, "spot", None), "last", None)
    candle_tf = {
        "1h": "15m", "4h": "1h", "1d": "4h", "1w": "1d", "1M": "1d",
    }[horizon]
    candle_ms = {
        "15m": 900_000, "1h": 3_600_000,
        "4h": 14_400_000, "1d": 86_400_000,
    }[candle_tf]
    candles = (getattr(getattr(m, "spot", None), "frames", None) or {}).get(candle_tf)
    observed = None
    closed_observed = None
    if candles is not None and not candles.empty:
        ts = candles["timestamp"].astype("int64")
        created = max(int(row["window_open_ms"]),
                      int(row.get("created_ms") or row["window_open_ms"]))
        observed = candles[(ts >= created) & (
            ts < min(int(now_ms), int(row["window_close_ms"])))]
        observed = observed[
            observed["timestamp"].astype("int64") + candle_ms
            <= int(row["window_close_ms"])
        ]
        closed_observed = observed[
            observed["timestamp"].astype("int64") + candle_ms <= int(now_ms)
        ]

    def first_close_breach(levels: dict, earliest_ms: int | None = None):
        observations = closed_observed
        if observations is not None and earliest_ms is not None:
            observations = observations[
                observations["timestamp"].astype("int64") >= int(earliest_ms)]
        if observations is None or observations.empty:
            return None
        below = levels.get("below")
        above = levels.get("above")
        for _, candle in observations.iterrows():
            close_price = float(candle["close"])
            if below is not None and close_price <= float(below):
                return (int(candle["timestamp"]) + candle_ms, close_price, "below", float(below))
            if above is not None and close_price >= float(above):
                return (int(candle["timestamp"]) + candle_ms, close_price, "above", float(above))
        return None

    def first_wick_warning(levels: dict, earliest_ms: int | None = None):
        observations = observed
        if observations is not None and earliest_ms is not None:
            observations = observations[
                observations["timestamp"].astype("int64") >= int(earliest_ms)]
        if observations is not None and not observations.empty:
            for _, candle in observations.iterrows():
                if levels.get("below") is not None and float(candle["low"]) <= float(levels["below"]):
                    return (
                        min(int(candle["timestamp"]) + candle_ms, int(now_ms)),
                        float(candle["low"]), "below", float(levels["below"]),
                    )
                if levels.get("above") is not None and float(candle["high"]) >= float(levels["above"]):
                    return (
                        min(int(candle["timestamp"]) + candle_ms, int(now_ms)),
                        float(candle["high"]), "above", float(levels["above"]),
                    )
        if price is not None and (earliest_ms is None or int(now_ms) > earliest_ms):
            live = float(price)
            if levels.get("below") is not None and live <= float(levels["below"]):
                return (int(now_ms), live, "below", float(levels["below"]))
            if levels.get("above") is not None and live >= float(levels["above"]):
                return (int(now_ms), live, "above", float(levels["above"]))
        return None

    def target_hit_ms(target: dict, earliest_ms: int | None = None) -> int | None:
        if not target or target.get("price") is None:
            return None
        target_price = float(target["price"])
        name = str(target.get("name") or "").lower()
        anchor_price = payload.get("origin") or price or target_price
        high_target = "high" in name or (
            not name and target_price >= float(anchor_price))
        observations = observed
        if observations is not None and earliest_ms is not None:
            observations = observations[
                observations["timestamp"].astype("int64") >= int(earliest_ms)]
        if observations is not None and not observations.empty:
            touched = (observations["high"].astype(float) >= target_price if high_target
                       else observations["low"].astype(float) <= target_price)
            matches = observations.loc[touched]
            if not matches.empty:
                return min(
                    int(matches["timestamp"].astype("int64").iloc[0]) + candle_ms,
                    int(now_ms), int(row["window_close_ms"]))
        if (price is not None and (earliest_ms is None or int(now_ms) > earliest_ms)
                and high_target and float(price) >= target_price):
            return int(now_ms)
        if (price is not None and (earliest_ms is None or int(now_ms) > earliest_ms)
                and not high_target and float(price) <= target_price):
            return int(now_ms)
        return None

    invalidation_a = (
        payload.get("weekly_invalidation") if horizon == "1w" else None
    ) or payload.get("invalidation_a") or payload.get("invalidation") or {}
    invalidation_b = payload.get("invalidation_b") or {}
    current_price = round(float(price), 2) if price is not None else None
    if status in ("ON-TRACK", "TARGET HIT", "INVALIDATED"):
        status = "SCENARIO A ACTIVE"

    if status in ("SCENARIO A ACTIVE", "SCENARIO A TARGET HIT"):
        a_breach = first_close_breach(invalidation_a)
        if a_breach is not None:
            a_breach_ms, a_breach_price, a_breach_side, a_breach_level = a_breach
            prior_outcome = row.get("outcome") or {}
            store.update_qf_horizon_plan(
                row["id"], "SCENARIO B ACTIVE", now_ms,
                {"state": "SCENARIO B ACTIVE", "scenario_b_activated_ms": a_breach_ms,
                 "scenario_a_breach_ms": a_breach_ms,
                 "scenario_a_breach_price": a_breach_price,
                 "scenario_a_breach_level": {a_breach_side: a_breach_level},
                 "invalidation_a_breached": True,
                 "price": current_price})
            row = store.qf_horizon_plan(horizon, row["window_open_ms"]) or row
            status = "SCENARIO B ACTIVE"
            invalidated = "INVALIDATED"
        else:
            invalidated = None
            warning = first_wick_warning(invalidation_a)
            prior_outcome = row.get("outcome") or {}
            if warning is not None and prior_outcome.get("scenario_a_wick_warning_ms") is None:
                warning_ms, warning_price, warning_side, warning_level = warning
                store.update_qf_horizon_plan(
                    row["id"], status, now_ms,
                    {"scenario_a_wick_warning_ms": warning_ms,
                     "scenario_a_wick_warning_price": warning_price,
                     "scenario_a_wick_warning_level": {warning_side: warning_level}})
                row = store.qf_horizon_plan(horizon, row["window_open_ms"]) or row
    else:
        invalidated = None

    scenario_b_activation = int(
        (row.get("outcome") or {}).get("scenario_b_activated_ms") or now_ms)
    if status == "SCENARIO B ACTIVE":
        prior_outcome = row.get("outcome") or {}
        activation_ms = int(
            prior_outcome.get("scenario_b_activated_ms")
            or prior_outcome.get("scenario_a_breach_ms") or scenario_b_activation)
        alert_price = prior_outcome.get("scenario_a_breach_price", current_price)
        _queue_scenario_b_activation_alert(
            store, row, payload, activation_ms,
            float(alert_price) if alert_price is not None else None)
    if status == "SCENARIO B ACTIVE":
        b_breach = first_close_breach(invalidation_b, scenario_b_activation)
        if b_breach is not None:
            b_breach_ms, b_breach_price, b_breach_side, b_breach_level = b_breach
        else:
            warning = first_wick_warning(invalidation_b, scenario_b_activation)
            prior_outcome = row.get("outcome") or {}
            if warning is not None and prior_outcome.get("scenario_b_wick_warning_ms") is None:
                warning_ms, warning_price, warning_side, warning_level = warning
                store.update_qf_horizon_plan(
                    row["id"], status, now_ms,
                    {"scenario_b_wick_warning_ms": warning_ms,
                     "scenario_b_wick_warning_price": warning_price,
                     "scenario_b_wick_warning_level": {warning_side: warning_level}})
                row = store.qf_horizon_plan(horizon, row["window_open_ms"]) or row
            b_breach_ms = None
        if b_breach is not None:
            prior_outcome = row.get("outcome") or {}
            actual_high = (float(observed["high"].astype(float).max())
                           if observed is not None and not observed.empty else None)
            actual_low = (float(observed["low"].astype(float).min())
                          if observed is not None and not observed.empty else None)
            if price is not None:
                actual_high = max(actual_high, float(price)) if actual_high is not None else float(price)
                actual_low = min(actual_low, float(price)) if actual_low is not None else float(price)
            outcome = {
                "state": "DOUBLE INVALIDATION — DRAWING BOARD",
                "double_invalidated": True,
                "price": current_price,
                "invalidation_a": invalidation_a,
                "invalidation_b": invalidation_b,
                "scenario_a_breach_ms": prior_outcome.get("scenario_a_breach_ms")
                or prior_outcome.get("scenario_b_activated_ms"),
                "scenario_b_breach_ms": b_breach_ms,
                "scenario_b_breach_price": b_breach_price,
                "scenario_b_breach_level": {b_breach_side: b_breach_level},
                "breach_timestamps": {
                    "scenario_a": prior_outcome.get("scenario_a_breach_ms")
                    or prior_outcome.get("scenario_b_activated_ms"),
                    "scenario_b": b_breach_ms,
                },
                "closed_ms": b_breach_ms,
                "actual_high": actual_high,
                "actual_low": actual_low,
                "actual_close": b_breach_price,
                "close": b_breach_price,
                "root_cause": "double_invalidation_regime_shock",
                "mistake": "Both pre-committed scenarios were invalidated; stand down until the next anchor.",
            }
            audit = qf_audit_team.rectify(
                store, horizon, payload, outcome, "DOUBLE INVALIDATION — DRAWING BOARD", now_ms)
            outcome.update(audit)
            failed_row = store.qf_horizon_plan(horizon, row["window_open_ms"]) or row
            recovered = _recover_double_invalidated_plan(
                store, m, failed_row, outcome, now_ms, daily_plan)
            return recovered, "DOUBLE INVALIDATION — DRAWING BOARD"

    if status == "SCENARIO B ACTIVE":
        b_target = payload.get("scenario_b_target") or (
            payload.get("scenario_b_plan") or {}).get("target") or {}
        b_hit_ms = target_hit_ms(b_target, scenario_b_activation)
        if b_hit_ms is not None:
            store.update_qf_horizon_plan(
                row["id"], "SCENARIO B TARGET HIT", now_ms,
                {"state": "SCENARIO B TARGET HIT", "target": b_target,
                 "price": current_price}, target_hit_ms=b_hit_ms)
            return store.qf_horizon_plan(horizon, row["window_open_ms"]) or row, invalidated
        return row, invalidated

    if status == "SCENARIO A ACTIVE":
        a = payload.get("scenario_a") or {}
        exact_target = payload.get("exact_target_price")
        if horizon in ("4h", "1d", "1w") and exact_target is not None:
            target_name = ("projected_high" if float(exact_target) >= float(
                payload.get("origin") or price or exact_target) else "projected_low")
            targets = [{"name": target_name, "price": exact_target}]
        else:
            targets = [a.get("first_target") or {}, a.get("second_target") or {}]
        if not any(targets):
            sequence = payload.get("path_sequence") or {}
            targets = [
                sequence.get("first_target") or {
                    "name": "projected_high", **(payload.get("projected_high") or {})},
                sequence.get("second_target") or {
                    "name": "projected_low", **(payload.get("projected_low") or {})},
            ]
        if not any(targets) and row.get("target_hit_ms"):
            return row, None
        hit = next(((target, target_hit_ms(target)) for target in targets
                    if target_hit_ms(target) is not None), None)
        if hit:
            target, hit_ms = hit
            store.update_qf_horizon_plan(
                row["id"], "SCENARIO A TARGET HIT", hit_ms,
                {"state": "SCENARIO A TARGET HIT", "target": target,
                 "price": current_price}, target_hit_ms=hit_ms)
            return store.qf_horizon_plan(horizon, row["window_open_ms"]) or row, None
    return row, invalidated


def persist_and_grade(store, m, now_ms: int, daily_plan: dict | None = None) -> dict:
    """Grade expired windows before creating or monitoring current-window anchors."""
    persisted = []
    from core import qf_horizons
    cleanup_broken_audit_rows(store)
    from core import quant_forecast as qf
    frames = getattr(getattr(m, "spot", None), "frames", {}) or {}
    daily_graded = []
    for row in store.qf_due(now_ms):
        outcome = qf.score_plan(row["payload"], frames.get("1h"), row.get("closed_ms"))
        if outcome is not None and store.score_qf_plan(row["id"], outcome, now_ms):
            daily_graded.append(row["id"])
            if outcome.get("scored"):
                self_audit({**row, "outcome": outcome}, store=store)
    daily_decision_graded = []
    for row in store.qf_daily_decisions_due(now_ms):
        outcome = grade_daily_decision(row, frames)
        if outcome is None:
            continue
        if store.score_qf_daily_decision(row["id"], outcome, now_ms):
            daily_decision_graded.append(row["id"])
            lesson = (
                f"Daily decision {outcome['verdict'].lower()}: "
                f"{', '.join(outcome['miss_reasons']) or 'direction and destination matched'}."
            )
            store.put_qf_selfaudit(
                "daily_decision", "1d", int(row["window_open_ms"]), 0,
                int(row.get("created_ms") or now_ms), outcome, lesson)
    graded = []
    for row in store.qf_horizon_plan_due(now_ms):
        if str(row.get("status") or "").upper() == "SUPERSEDED":
            continue
        outcome = grade_horizon_forecast(row, frames)
        if outcome is not None:
            status = str(row.get("status") or "").upper()
            if outcome.get("double_invalidated"):
                final_status = "DOUBLE INVALIDATION — DRAWING BOARD"
            elif outcome.get("invalidation_a_breached"):
                final_status = ("SCENARIO B TARGET HIT" if outcome.get("scenario_b_recovery")
                                else "SCENARIO B ACTIVE")
            elif outcome.get("scenario_a_hit"):
                final_status = "SCENARIO A TARGET HIT"
            elif status == "TARGET HIT" or outcome.get("target_hit_ms"):
                final_status = "SCENARIO A TARGET HIT"
            else:
                final_status = "CLOSED"
            outcome["scenario_state"] = final_status
            lesson = outcome.get("lesson") or outcome.get("mistake") or \
                "The forecast matched direction, levels, close, sequence and volatility."
            from core import qf_audit_team
            audit = qf_audit_team.rectify(
                store, str(row.get("horizon") or ""), row.get("payload") or {},
                outcome, final_status, now_ms)
            outcome.update(audit)
            store.update_qf_horizon_plan(row["id"], final_status, now_ms, outcome, score=True,
                                         target_hit_ms=outcome.get("target_hit_ms"))
            graded.append(row["id"])
            inserted = store.put_qf_selfaudit(
                "horizon", str(row.get("horizon") or ""), int(row.get("window_open_ms") or 0),
                int(row.get("version") or 0), int(row.get("created_ms") or now_ms), outcome, lesson)
            if inserted:
                record_audit_lesson(summary=lesson,
                                    root_cause=str(outcome.get("root_cause") or lesson),
                                    hit=outcome.get("verdict") == "MET")

    order = ("1M", "1w", "1d", "4h", "1h")
    existing = {}
    missing = []
    for horizon in order:
        open_ms, _ = qf_horizons.window_bounds(horizon, now_ms)
        row = store.qf_horizon_plan(horizon, open_ms)
        if row is None:
            missing.append(horizon)
        else:
            existing[horizon] = {
                **(row.get("payload") or {}),
                "plan_status": row.get("status") or "SCENARIO A ACTIVE",
            }
    bundle = (qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=daily_plan, existing_horizons=existing, store=store) if missing else {})
    for horizon in order:
        row = ensure_horizon_plan(store, m, horizon, now_ms, daily_plan,
                                  prebuilt_payload=bundle.get(horizon))
        if row is not None and row.get("version") == 0:
            persisted.append(row["id"])
        if row is not None and int(row.get("window_close_ms") or 0) > int(now_ms):
            monitor_horizon_plan(store, m, horizon, now_ms, daily_plan)

    daily_open, daily_close = qf_horizons.window_bounds("1d", now_ms)
    decision_created = False
    if store.qf_daily_decision(daily_open) is None:
        parent_order = {
            "1M": (), "1w": ("1M",), "1d": ("1w", "1M"),
            "4h": ("1d", "1w", "1M"),
            "1h": ("4h", "1d", "1w", "1M"),
        }
        locked_bundle = {}
        current_price = getattr(getattr(m, "spot", None), "last", None)
        for horizon in order:
            open_ms, _ = qf_horizons.window_bounds(horizon, now_ms)
            row = store.qf_horizon_plan(horizon, open_ms)
            if row is None:
                continue
            payload = qf_horizons.json_safe_copy(row.get("payload") or {})
            if not payload.get("available"):
                continue
            payload["plan_status"] = row.get("status") or "SCENARIO A ACTIVE"
            if current_price is not None:
                payload["live_origin"] = round(float(current_price), 2)
                payload["current_price"] = round(float(current_price), 2)
            parents = {
                name: locked_bundle[name]
                for name in parent_order[horizon] if name in locked_bundle
            }
            qf_horizons.apply_active_scenario(
                payload, payload["plan_status"], parents)
            locked_bundle[horizon] = payload
        if locked_bundle:
            decision = qf_horizons.build_daily_decision(
                locked_bundle, m, store, now_ms)
            decision["window_open_ms"] = daily_open
            decision["window_close_ms"] = daily_close
            decision_created = store.put_qf_daily_decision(
                daily_open, daily_close, now_ms, decision)
    return {
        "persisted": persisted,
        "graded": graded,
        "daily_graded": daily_graded,
        "daily_decision_graded": daily_decision_graded,
        "daily_decision_created": decision_created,
    }


def latest(store, now_ms: int) -> dict | None:
    """The audit of the most recent scored morning plan within LOOKBACK_DAYS, or None."""
    since = int(now_ms) - LOOKBACK_DAYS * 86_400_000
    for row in store.qf_plans(limit=20):
        if row.get("version") == 0 and row.get("outcome") and int(row.get("day_ms") or 0) >= since:
            return self_audit(row, persist=hasattr(store, "put_qf_selfaudit"), store=store)
    return None
