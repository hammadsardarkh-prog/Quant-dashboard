"""Deterministic Papu desk scripts with optional, numbers-preserving Gemini phrasing."""
from __future__ import annotations

import os
import re
from copy import deepcopy


HOUR_MS = 3_600_000


def _money(value) -> str:
    return f"${float(value):,.2f}"


def _time(target: dict) -> str:
    return str(target.get("time_pkt") or target.get("t_pkt") or
               (f"{int(target['t_ms'])} ms" if target.get("t_ms") is not None else "time not supplied"))


def _bias(forecast: dict) -> str:
    scenario = forecast.get("scenario_a") or {}
    bias = str(scenario.get("direction") or forecast.get("directional_regime") or "").upper()
    if bias in ("BULLISH", "BEARISH"):
        return bias
    side = str(forecast.get("primary_target_side") or "").upper()
    if side in ("UP", "DOWN"):
        return "BULLISH" if side == "UP" else "BEARISH"
    close = float((forecast.get("projected_close") or {}).get("price") or
                  forecast.get("origin") or 0.0)
    origin = float(forecast.get("origin") or close)
    return "BULLISH" if close > origin else "BEARISH" if close < origin else "NEUTRAL"


def _hard_invalidation(forecast: dict, bias: str) -> float | None:
    levels = ((forecast.get("scenario_a") or {}).get("invalidation_a") or
              forecast.get("invalidation") or {})
    value = levels.get("below") if bias == "BULLISH" else levels.get("above")
    return float(value) if value is not None else None


def _structure_summary(puzzle: dict) -> str:
    pieces = {piece.get("key"): piece for piece in puzzle.get("pieces", [])}
    details = []
    options = (pieces.get("dealer_walls_gamma") or {}).get("evidence") or {}
    walls = []
    for label, key in (("call", "call_wall"), ("put", "put_wall")):
        if options.get(key) is not None:
            walls.append(f"{label} wall {_money(options[key])}")
    if walls:
        details.append("dealer " + " / ".join(walls))

    liquidation = (pieces.get("liquidation_magnets") or {}).get("evidence") or {}
    pools = []
    for label, key in (("long", "long_clusters"), ("short", "short_clusters")):
        clusters = liquidation.get(key) or []
        if clusters and clusters[0].get("price") is not None:
            pools.append(f"{label} pool {_money(clusters[0]['price'])}")
    if pools:
        details.append("liquidation " + " / ".join(pools))

    flow = (pieces.get("order_flow_leverage") or {}).get("evidence") or {}
    flow_parts = []
    if flow.get("delta_trend") and flow["delta_trend"] != "unavailable":
        flow_parts.append(f"taker flow {flow['delta_trend']}")
    if flow.get("funding_rate") is not None:
        flow_parts.append(f"funding {float(flow['funding_rate']):+.4%}")
    if flow.get("oi_change_24h_pct") is not None:
        flow_parts.append(f"OI {float(flow['oi_change_24h_pct']):+.2f}%")
    if flow_parts:
        details.append(", ".join(flow_parts))

    macro = (pieces.get("macro_session") or {}).get("evidence") or {}
    event_regime = macro.get("event_regime") or {}
    macro_label = (event_regime.get("regime") or event_regime.get("state")
                   or event_regime.get("phase"))
    events = [str(event.get("title")) for event in macro.get("upcoming_fomc_cpi", [])
              if event.get("title")]
    weekend = macro.get("weekend") or {}
    if events:
        details.append("macro window " + ", ".join(events[:2]))
    elif macro_label:
        details.append(f"macro regime {macro_label}")
    if weekend.get("weekend") or weekend.get("phase") == "starting":
        details.append("thin weekend liquidity")
    return "Structural read: " + "; ".join(details) + "." if details else ""


def _make_script(mode: str, now_ms: int, forecast: dict, puzzle: dict) -> dict | None:
    if not forecast.get("available"):
        return None
    bias = _bias(forecast)
    if bias not in ("BULLISH", "BEARISH"):
        return None
    high = forecast.get("projected_high") or {}
    low = forecast.get("projected_low") or {}
    close = forecast.get("projected_close") or {}
    if high.get("price") is None or low.get("price") is None:
        return None
    upper, lower = float(high["price"]), float(low["price"])
    invalidation = _hard_invalidation(forecast, bias)
    if invalidation is None:
        return None

    sequence = forecast.get("path_sequence") or {}
    first = sequence.get("first_target") or (forecast.get("targets") or {}).get("scenario_a", {}).get("first") or {}
    second = sequence.get("second_target") or (forecast.get("targets") or {}).get("scenario_a", {}).get("second") or {}
    pkt_labels = (forecast.get("targets") or {}).get("pkt") or {}
    if first.get("price") is None:
        first = {"name": "projected_high" if bias == "BULLISH" else "projected_low",
                 "price": upper if bias == "BULLISH" else lower}
    if not first.get("time_pkt") and pkt_labels.get("scenario_a_first"):
        first = {**first, "time_pkt": pkt_labels["scenario_a_first"]}
    if second.get("price") is None:
        second = {"name": "projected_close", "price": close.get("price") or forecast.get("origin")}
    if not second.get("time_pkt") and pkt_labels.get("scenario_a_second"):
        second = {**second, "time_pkt": pkt_labels["scenario_a_second"]}

    if puzzle.get("matched_playbook") == "HIGH_VELOCITY_SIGMA_BREAKOUT":
        trap_action = "do not fade a clean hold beyond the wall"
    else:
        trap_action = "wait for the sweep to be rejected before committing"
    trap = (f"Phase 1 — Trap / sweep window: expect a test of {first.get('name', 'the first target')} "
            f"at {_money(first['price'])} ({_time(first)}); {trap_action}.")
    rows = forecast.get("step_breakdown") or []
    expected_direction = "Bullish" if bias == "BULLISH" else "Bearish"
    confirmation = next((row for row in rows
                         if str(row.get("direction") or "").lower() == expected_direction.lower()
                         and row.get("close") is not None), None)
    if confirmation:
        trigger = (f"Phase 2 — Momentum shift & confirmation: {confirmation.get('step', 'projected step')} "
                   f"confirms on a {expected_direction.lower()} close at {_money(confirmation['close'])}.")
    else:
        trigger = (f"Phase 2 — Momentum shift & confirmation: require price to hold the "
                   f"{expected_direction.lower()} side of {_money(first['price'])}.")
    landing = (f"Phase 3 — Landing zone & stabilization: target {second.get('name', 'the next QF level')} "
               f"at {_money(second['price'])} ({_time(second)}); stabilize there before extending.")

    opposing = [piece for piece in puzzle.get("pieces", [])
                if piece.get("alignment") == "conflicting"]
    conflict_note = None
    if opposing:
        labels = ", ".join(piece["label"] for piece in opposing)
        trigger_label = ("below" if bias == "BULLISH" else "above")
        conflict_note = (f"Conflict: {labels} oppose the {bias.lower()} Quant Forecast path. "
                         f"Flip trigger: trade through the hard invalidation at {_money(invalidation)} "
                         f"({trigger_label}); until then the desk remains {bias.lower()}.")

    volatility = (forecast.get("volatility_tier") or
                  (forecast.get("raw") or {}).get("volatility_tier") or "unavailable")
    velocity = forecast.get("velocity_ratio")
    velocity_text = f"{float(velocity):.2f}x" if velocity is not None else "unavailable"
    archetype = puzzle.get("matched_playbook") or "QF_PATH_WITH_STRUCTURAL_CONFIRMATION"
    summary = (f"{mode.title()} desk: commit {bias.lower()} from {_money(forecast.get('origin') or 0)}. "
               f"Volatility outlook: {volatility}; realized velocity {velocity_text}. "
               f"Bounds {_money(upper)} high / {_money(lower)} low. "
               f"Hard invalidation {_money(invalidation)}.")
    structure_summary = _structure_summary(puzzle)
    window_open_ms = int((forecast.get("raw") or {}).get("window_open_ms") or now_ms)
    duration_ms = {
        "WEEKLY_1W": 7 * 24 * HOUR_MS,
        "SWING_1_2D": 48 * HOUR_MS,
        "INTRADAY": 4 * HOUR_MS,
    }[mode]
    close_ms = window_open_ms + duration_ms
    return {
        "horizon_mode": mode,
        "window_open_ms": window_open_ms,
        "window_close_ms": close_ms,
        "regime": str((forecast.get("raw") or {}).get("volatility_regime") or volatility),
        "archetype": archetype,
        "primary_bias": bias,
        "script_summary": summary,
        "structure_summary": structure_summary,
        "phase_1_trap": trap,
        "phase_2_trigger": trigger,
        "phase_3_landing": landing,
        "upper_bound": upper,
        "lower_bound": lower,
        "invalidation_level": invalidation,
        "conflict_note": conflict_note,
        "confluence": {
            "structure_summary": structure_summary,
            "origin": forecast.get("origin"),
            "puzzle": puzzle,
            "qf_horizon": forecast.get("horizon"),
            "scenario_a": forecast.get("scenario_a"),
            "scenario_b_plan": forecast.get("scenario_b_plan"),
            "velocity_ratio": velocity,
            "active_sigma_band": forecast.get("active_sigma_band"),
            "step_breakdown": forecast.get("step_breakdown") or [],
            "garch": forecast.get("garch"),
            "rv_ann": forecast.get("rv_ann"),
            "iv_ann": forecast.get("iv_ann"),
            "iv_skew": forecast.get("iv_skew"),
            "factor_attribution": forecast.get("factor_attribution"),
        },
        "created_ms": int(now_ms),
    }


def build_scripts(now_ms: int, forecasts: dict, puzzles: dict) -> list[dict]:
    """Build weekly, 1–2 day, and intraday scripts without model/API dependencies."""
    specs = (("WEEKLY_1W", "1w"), ("SWING_1_2D", "1d"), ("INTRADAY", "4h"))
    scripts = []
    for mode, horizon in specs:
        forecast = forecasts.get(horizon) or {}
        puzzle = puzzles.get(mode) or {}
        script = _make_script(mode, now_ms, forecast, puzzle)
        if script is not None:
            scripts.append(script)
    return scripts


def active_market_narrative(scripts: list[dict], self_correction: str | None = None) -> str:
    """Join the available horizons into one plain, single-sided market path."""
    by_mode = {script["horizon_mode"]: script for script in scripts}
    anchor_mode = next((mode for mode in ("WEEKLY_1W", "SWING_1_2D", "INTRADAY")
                        if mode in by_mode), None)
    if anchor_mode is None:
        return "No directional Quant Forecast path is available; Papu will not invent levels."
    anchor = by_mode[anchor_mode]
    anchor_bias = str(anchor["primary_bias"]).lower()
    anchor_heading = {"WEEKLY_1W": "weekly", "SWING_1_2D": "1–2 day",
                      "INTRADAY": "intraday"}[anchor_mode]
    stance = f"Desk stance: {anchor_bias} on the {anchor_heading} path."
    if anchor.get("invalidation_level") is not None:
        stance += f" Thesis invalidation: {_money(anchor['invalidation_level'])}."
    sections = []
    for mode, heading in (("WEEKLY_1W", "Weekly path"),
                          ("SWING_1_2D", "1–2 day swing"),
                          ("INTRADAY", "Intraday path")):
        script = by_mode.get(mode)
        if script is None:
            continue
        if str(script["primary_bias"]).lower() == anchor_bias:
            path_summary = script["script_summary"]
        else:
            path_summary = (
                f"The {str(script['primary_bias']).lower()} {heading} projection is a "
                f"countertrend sweep/pullback inside the {anchor_bias} {anchor_heading} thesis, "
                "not a trend reversal."
            )
        sections.append(
            f"{heading}: {path_summary} {script['phase_1_trap']} "
            f"{script['phase_2_trigger']} {script['phase_3_landing']} "
            f"{script.get('structure_summary', '')}"
        )
    narrative = stance + " " + " ".join(sections)
    if self_correction:
        narrative += f"\n\nSelf-correction: {self_correction}"
    return narrative


def gemini_api_key() -> str | None:
    def secret_value(name: str) -> str | None:
        try:
            import streamlit as st
            key = str(st.secrets.get(name, "")).strip()
            if key:
                return key
            for section in st.secrets.values():
                if hasattr(section, "get"):
                    key = str(section.get(name, "")).strip()
                    if key:
                        return key
            return None
        except Exception:  # No Streamlit secrets is expected outside a configured deployment.
            return None

    for name in ("PAPU_GEMINI_API_KEY", "GEMINI_API_KEY"):
        key = os.environ.get(name, "").strip()
        if key:
            return key
        key = secret_value(name)
        if key:
            return key
    return None


def polish_summary(script: dict, api_key: str | None = None) -> tuple[dict, str | None]:
    """Optionally rephrase only the prose; retain every deterministic numeric field unchanged."""
    key = api_key or gemini_api_key()
    if not key:
        return script, None
    try:
        from google import genai
    except ImportError:
        return script, "Gemini phrasing skipped: optional google-genai package is not installed."

    price_tokens = re.findall(r"\$[\d,]+(?:\.\d+)?", script["script_summary"])
    prompt = (
        "Rewrite the following deterministic desk summary as one crisp, single-sided trader sentence. "
        "Preserve the exact bias and include every price token verbatim. Do not add a forecast, price, "
        "invalidation, condition, or hedge. Return only the rewritten sentence.\n\n"
        f"Required exact price tokens: {', '.join(price_tokens)}\n"
        f"Summary: {script['script_summary']}"
    )
    try:
        client = genai.Client(api_key=key)
    except Exception as exc:
        return script, f"Gemini phrasing skipped: {type(exc).__name__}; deterministic script retained."
    errors = []
    for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            text = str(getattr(response, "text", "") or "").strip()
            output_tokens = re.findall(r"\$[\d,]+(?:\.\d+)?", text)
            if (text and output_tokens == price_tokens
                    and script["primary_bias"].lower() in text.lower()):
                polished = deepcopy(script)
                polished["script_summary"] = text
                return polished, None
            errors.append(f"{model} omitted or changed a required price token")
        except Exception as exc:  # Provider/model errors retain the deterministic script.
            errors.append(f"{model}: {type(exc).__name__}")
    return script, "Gemini phrasing skipped; deterministic script retained (" + "; ".join(errors) + ")."
