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


def calibration_text(plan: dict) -> str:
    """What the plan did to its multipliers, for the card: the sigma scale it was built with."""
    c = plan.get("calibration") or {}
    if not c.get("days") or c.get("ratio") is None:
        return NO_CALIBRATION
    return (f"auto-calibrated (sigma x{c['scale']:.2f}: the last {c['days']} days traded "
            f"{c['ratio']:.2f}x the range the model expected, bounded {c['bounds'][0]}-{c['bounds'][1]})")


def self_audit(row: dict, persist: bool = False, memory_path: Path | None = None) -> dict | None:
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
    if persist:
        record_audit_lesson(
            summary=note,
            root_cause=root,
            hit=False,
            misleading_clues=misleading,
            path=memory_path,
        )
    return {"day_ms": plan.get("day_ms"), "side": side, "missed_pct": round(abs(pct), 2), "projected": projected,
            "actual": actual, "beyond": beyond, "range_ratio": None if ratio is None else round(ratio, 2),
            "root_cause": root, "calibration": calibration_text(plan),
            "note": note}


def grade_horizon_forecast(row: dict, frames: dict) -> dict | None:
    """Grade one closed 4h/1d/1w/1M horizon forecast against actual spot candles."""
    payload = row.get("payload") or {}
    horizon = str(row.get("horizon") or payload.get("horizon") or "")
    tf = {"4h": "1h", "1d": "4h", "1w": "1d", "1M": "1w"}[horizon]
    df = frames.get(tf)
    if df is None or df.empty:
        return None
    start = int(row.get("window_open_ms") or payload.get("window_open_ms") or 0)
    close = int(row.get("window_close_ms") or payload.get("window_close_ms") or 0)
    if not start or not close:
        return None
    bar_ms = {"1h": 3_600_000, "4h": 14_400_000,
              "1d": 86_400_000, "1w": 604_800_000}[tf]
    candle_start = df["timestamp"].astype("int64")
    actual = df[(candle_start < close) & (candle_start + bar_ms > start)]
    if actual.empty:
        return None
    hi = float(actual["high"].astype(float).max())
    lo = float(actual["low"].astype(float).min())
    end = float(actual["close"].astype(float).iloc[-1])
    origin = float(payload.get("origin") or actual["close"].astype(float).iloc[0])
    projected_hi = float((payload.get("projected_high") or {}).get("price") or origin)
    projected_lo = float((payload.get("projected_low") or {}).get("price") or origin)
    inv = payload.get("invalidation") or {}
    invalidation_held = True
    if inv.get("below") is not None:
        invalidation_held &= lo >= float(inv["below"])
    if inv.get("above") is not None:
        invalidation_held &= hi <= float(inv["above"])
    directional = "bullish" if end > origin else "bearish" if end < origin else "neutral"
    predicted = str(payload.get("directional_regime") or payload.get("regime") or "neutral").lower()
    direction_hit = directional == predicted if predicted in ("bullish", "bearish") else invalidation_held
    tolerance = max((projected_hi - projected_lo) * 0.25, origin * 0.002)
    high_hit = abs(hi - projected_hi) <= tolerance
    low_hit = abs(lo - projected_lo) <= tolerance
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
    outcome = {
        "direction_hit": bool(direction_hit),
        "invalidation_held": bool(invalidation_held),
        "high_hit": bool(high_hit),
        "low_hit": bool(low_hit),
        "volatility_tier_hit": bool(tier_hit),
        "predicted_volatility_tier": predicted_tier,
        "actual_volatility_tier": actual_tier,
        "high": round(hi, 2),
        "low": round(lo, 2),
        "close": round(end, 2),
        "projected_high": round(projected_hi, 2),
        "projected_low": round(projected_lo, 2),
        "mistake": None if direction_hit and invalidation_held and high_hit and low_hit and tier_hit
                   else ("Projection missed the actual high or low."
                         if not high_hit or not low_hit
                         else "Actual volatility tier differed from the forecast."
                         if not tier_hit
                         else "Direction or invalidation missed."),
    }
    return outcome


def horizon_audit(store, horizon: str, frames: dict) -> dict:
    """Latest closed-window summary and plain mistake review for one horizon."""
    rows = store.qf_horizon_plans(horizon=horizon, limit=50)
    scored = [row for row in rows if row.get("outcome")]
    if not scored:
        return {"horizon": horizon, "windows": 0, "direction_hit": 0,
                "invalidation_held": 0, "high_hit": 0, "low_hit": 0,
                "latest": None, "mistake": "No closed-window result yet."}
    keys = ("direction_hit", "invalidation_held", "high_hit", "low_hit", "volatility_tier_hit")
    out = {"horizon": horizon, "windows": len(scored)}
    out.update({key: sum(1 for row in scored if row["outcome"].get(key)) for key in keys})
    latest = scored[0]["outcome"]
    out["latest"] = latest
    out["mistake"] = latest.get("mistake") or "No mistake: direction, limits and projected levels held."
    return out


def ensure_horizon_plan(store, m, horizon: str, now_ms: int,
                        daily_plan: dict | None = None,
                        prebuilt_payload: dict | None = None) -> dict | None:
    """Return the immutable plan for the current UTC window, creating it only once."""
    from core import qf_horizons
    open_ms, close_ms = qf_horizons.window_bounds(horizon, now_ms)
    if store is not None:
        row = store.qf_horizon_plan(horizon, open_ms)
        if row is not None:
            return row
    if horizon == "1d" and daily_plan is None:
        return None
    if prebuilt_payload is None:
        prebuilt_payload = qf_horizons.build_horizon_bundle(
            m, now_ms, daily_plan=daily_plan).get(horizon)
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
    payload = row.get("payload") or {}
    price = getattr(getattr(m, "spot", None), "last", None)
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
            m, now_ms, daily_plan=daily_plan).get(horizon) or {}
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

    high = (payload.get("projected_high") or {}).get("price")
    low = (payload.get("projected_low") or {}).get("price")
    status = "TARGET HIT" if (high is not None and price >= float(high)) or (
        low is not None and price <= float(low)) else "ON-TRACK"
    if status != row.get("status"):
        store.update_qf_horizon_plan(row["id"], status, now_ms)
        row["status"] = status
    return row, None


def persist_and_grade(store, m, now_ms: int, daily_plan: dict | None = None) -> dict:
    """Create pinned horizon plans once per window, then grade completed windows."""
    persisted = []
    from core import qf_horizons
    order = ("1M", "1w", "1d", "4h")
    existing = {}
    missing = []
    for horizon in order:
        if horizon == "1d" and daily_plan is None:
            continue
        open_ms, _ = qf_horizons.window_bounds(horizon, now_ms)
        row = store.qf_horizon_plan(horizon, open_ms)
        if row is None:
            missing.append(horizon)
        else:
            existing[horizon] = row.get("payload") or {}
    bundle = (qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=daily_plan, existing_horizons=existing) if missing else {})
    for horizon in order:
        row = ensure_horizon_plan(store, m, horizon, now_ms, daily_plan,
                                  prebuilt_payload=bundle.get(horizon))
        if row is not None and row.get("version") == 0:
            persisted.append(row["id"])
    graded = []
    for row in store.qf_horizon_plan_due(now_ms):
        outcome = grade_horizon_forecast(row, getattr(getattr(m, "spot", None), "frames", {}) or {})
        if outcome is not None:
            store.update_qf_horizon_plan(row["id"], "CLOSED", now_ms, outcome, score=True)
            graded.append(row["id"])
    return {"persisted": persisted, "graded": graded}


def latest(store, now_ms: int) -> dict | None:
    """The audit of the most recent scored morning plan within LOOKBACK_DAYS, or None."""
    since = int(now_ms) - LOOKBACK_DAYS * 86_400_000
    for row in store.qf_plans(limit=20):
        if row.get("version") == 0 and row.get("outcome") and int(row.get("day_ms") or 0) >= since:
            return self_audit(row)
    return None
