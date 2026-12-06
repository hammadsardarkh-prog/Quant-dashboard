"""Deterministic Papu desk scripts with optional, numbers-preserving Gemini phrasing."""
from __future__ import annotations

import os
import re
from copy import deepcopy


HOUR_MS = 3_600_000


def _money(value) -> str:
    return f"${float(value):,.2f}"


def _finite(value) -> float | None:
    try:
        number = float(value)
        return number if number == number and abs(number) != float("inf") else None
    except (TypeError, ValueError):
        return None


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
    selected = puzzle.get("selected_confluences") or [
        piece for piece in pieces.values() if piece.get("alignment") == "aligned"
    ]
    details = []
    for piece in selected[:3]:
        evidence = piece.get("evidence") or {}
        if piece.get("key") == "dealer_walls_gamma":
            walls = list(dict.fromkeys(
                float(wall) for wall in (evidence.get("call_wall"), evidence.get("put_wall"))
                if wall is not None
            ))
            levels = " and ".join(_money(wall) for wall in walls)
            if levels:
                details.append(f"options dealer levels near {levels}")
        elif piece.get("key") == "liquidation_magnets":
            bullish = str(puzzle.get("bias") or "").upper() == "BULLISH"
            cluster_key = "short_clusters" if bullish else "long_clusters"
            clusters = evidence.get(cluster_key) or []
            if clusters:
                side = "above" if bullish else "below"
                details.append(
                    f"{'short' if bullish else 'long'} liquidations cluster {side} near "
                    f"{_money(clusters[0].get('price'))}"
                )
        elif piece.get("key") == "order_flow_leverage":
            trend = evidence.get("delta_trend")
            trend_text = {
                "buying": "buyers are active",
                "selling": "sellers are active",
                "balanced": "order flow is balanced",
                "buying_fading": "buying pressure is easing",
                "selling_fading": "selling pressure is easing",
            }.get(trend)
            if trend_text:
                details.append(trend_text)
        elif piece.get("key") == "long_short_oi_funding":
            ratio = evidence.get("long_short_ratio")
            oi_change = evidence.get("oi_change_24h_pct")
            funding = evidence.get("funding_rate")
            values = []
            if ratio is not None:
                values.append(f"Long/Short ratio {float(ratio):.2f}")
            if oi_change is not None:
                values.append(f"open interest {float(oi_change):+.1f}%")
            if funding is not None:
                values.append(f"funding {float(funding) * 100:.3f}%")
            if values:
                details.append("positioning confirms with " + ", ".join(values))
        elif piece.get("key") == "stoch_rsi_htf":
            reads = evidence.get("stoch_rsi") or {}
            latest = next(iter(reads.values()), {})
            if latest:
                details.append(
                    f"Stoch RSI at {float(latest['value']):.0f} confirms the higher-timeframe trend")
        elif piece.get("key") == "macro_session":
            details.append("the macro and session regime is confirming")
    return "; ".join(details) + "." if details else ""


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

    trap_action = "a clean hold beyond the level keeps the move open"
    trap = (f"The next test lands near {_money(first['price'])} around {_time(first)}; "
            f"{trap_action}.")
    rows = forecast.get("step_breakdown") or []
    expected_direction = "Bullish" if bias == "BULLISH" else "Bearish"
    confirmation = next((row for row in rows
                         if str(row.get("direction") or "").lower() == expected_direction.lower()
                         and row.get("close") is not None), None)
    if confirmation:
        trigger = (f"Momentum shifts {expected_direction.lower()} at {_money(confirmation['close'])}; "
                   f"{confirmation.get('step', 'the projected step')} is the key confirmation.")
    else:
        trigger = (f"The momentum handoff comes when price holds the "
                   f"{expected_direction.lower()} side of {_money(first['price'])}.")
    landing = (f"The landing zone is {_money(second['price'])} around {_time(second)}.")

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
                  (forecast.get("raw") or {}).get("volatility_tier") or "moderate")
    velocity = forecast.get("velocity_ratio")
    velocity_text = f"{float(velocity):.2f}x" if velocity is not None else "steady"
    archetype = puzzle.get("matched_playbook") or "QF_PATH_WITH_STRUCTURAL_CONFIRMATION"
    summary = (
        f"Over the next 24 hours, the market remains {bias.lower()} with {_money(lower)} as "
        f"the low and {_money(upper)} as the high. The primary momentum handoff is "
        f"{_money(first['price'])} around {_time(first)}, and {_money(second['price'])} "
        f"around {_time(second)} is the landing zone. Volatility is {str(volatility).lower()} "
        f"with {velocity_text} realized velocity. The read is invalid below {_money(invalidation)} "
        f"for the bullish case." if bias == "BULLISH" else
        f"Over the next 24 hours, the market remains bearish with {_money(upper)} as "
        f"the high and {_money(lower)} as the low. The primary momentum handoff is "
        f"{_money(first['price'])} around {_time(first)}, and {_money(second['price'])} "
        f"around {_time(second)} is the landing zone. Volatility is {str(volatility).lower()} "
        f"with {velocity_text} realized velocity. The read is invalid above {_money(invalidation)} "
        f"for the bearish case."
    )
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
            "live_spot": forecast.get("live_spot"),
            "momentum_12h_pct": forecast.get("momentum_12h_pct"),
            "realized_range_24h_pct": forecast.get("realized_range_24h_pct"),
            "step_breakdown": forecast.get("step_breakdown") or [],
            "garch": forecast.get("garch"),
            "rv_ann": forecast.get("rv_ann"),
            "iv_ann": forecast.get("iv_ann"),
            "iv_skew": forecast.get("iv_skew"),
            "factor_attribution": forecast.get("factor_attribution"),
                "quantitative_shape": forecast.get("quantitative_shape") or {},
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


def _level_line(label: str, levels: list[tuple[str, float | None]]) -> str:
    grouped: dict[float, list[str]] = {}
    for description, value in levels:
        if value is None:
            continue
        price = float(value)
        grouped.setdefault(round(price, 2), []).append(description)
    if not grouped:
        return f"{label} unavailable"
    values = [
        f"{' / '.join(descriptions)} {_money(price)}"
        for price, descriptions in grouped.items()
    ]
    return f"{label} " + "; ".join(values)


def _selected_clusters(puzzle: dict, key: str) -> list[dict]:
    for piece in puzzle.get("selected_confluences") or []:
        if piece.get("key") == "liquidation_magnets":
            return (piece.get("evidence") or {}).get(key) or []
    return []


def active_market_narrative(
        scripts: list[dict], spot_price: float | None = None) -> str:
    """Render a concise live-spot and Quant Forecast partner update."""
    by_mode = {script["horizon_mode"]: script for script in scripts}
    anchor = by_mode.get("SWING_1_2D") or by_mode.get("INTRADAY") or by_mode.get("WEEKLY_1W")
    if anchor is None:
        return (
            "Market Update:\n"
            "BTC live pricing and a confirmed directional Quant Forecast path are unavailable on this refresh.\n"
            "Volatility speed and the current sigma test cannot be measured until live price and projected bands load.\n"
            "The next 12–24 hours remain unclassified, and the projected recovery or continuation window is not set.\n"
            "Dashboard confluences cannot confirm exact resistance, support, or liquidation levels without the forecast path.\n\n"
            "Upside: unavailable\n"
            "Downside: unavailable"
        )

    confluence = anchor.get("confluence") or {}
    puzzle = confluence.get("puzzle") or {}
    bias = str(anchor.get("primary_bias") or "NEUTRAL").upper()
    bullish = bias == "BULLISH"
    direction = "bullish" if bullish else "bearish"
    if spot_price is None:
        spot_price = confluence.get("live_spot")
    try:
        live_spot = float(spot_price) if spot_price is not None else None
    except (TypeError, ValueError):
        live_spot = None

    reference = confluence.get("origin")
    try:
        reference = float(reference) if reference is not None else None
    except (TypeError, ValueError):
        reference = None
    momentum = confluence.get("momentum_12h_pct")
    try:
        momentum = float(momentum) if momentum is not None else None
    except (TypeError, ValueError):
        momentum = None

    if live_spot is None:
        first_sentence = (
            f"BTC's live price is unavailable, so current momentum cannot be anchored "
            f"against the {direction} Quant Forecast path."
        )
    else:
        if momentum is not None and momentum > 0.1:
            price_behavior = "buyers have lifted price"
        elif momentum is not None and momentum < -0.1:
            price_behavior = "sellers have pressed price"
        else:
            price_behavior = "price has held steady"
        if reference is None:
            first_sentence = (
                f"BTC is trading at {_money(live_spot)}; {price_behavior} over 12 hours."
            )
        else:
            location = "above" if live_spot >= reference else "below"
            first_sentence = (
                f"BTC is trading at {_money(live_spot)}; {price_behavior} over 12 hours, "
                f"{location} Quant Forecast's {_money(reference)} reference."
            )

    upper = anchor.get("upper_bound")
    lower = anchor.get("lower_bound")
    projected_close = confluence.get("projected_close")
    if isinstance(projected_close, dict):
        projected_close = projected_close.get("price")
    try:
        upper = float(upper) if upper is not None else None
        lower = float(lower) if lower is not None else None
        projected_close = float(projected_close) if projected_close is not None else None
    except (TypeError, ValueError):
        projected_close = None

    realized_range = confluence.get("realized_range_24h_pct")
    try:
        realized_range = float(realized_range) if realized_range is not None else None
    except (TypeError, ValueError):
        realized_range = None
    forecast_range = (
        (upper - lower) / reference * 100.0
        if upper is not None and lower is not None and reference not in (None, 0)
        else None
    )
    shape = confluence.get("quantitative_shape") or {}
    weekly_script = next((script for script in scripts
                          if script.get("horizon_mode") == "WEEKLY_1W"), None)
    weekly_shape = ((weekly_script or {}).get("confluence") or {}).get("quantitative_shape") or {}
    if weekly_shape.get("dominant_leg_days") is not None and weekly_shape["dominant_leg_days"] >= 3:
        shape = weekly_shape
    driver = str(shape.get("volatility_driver") or "balanced")
    speed = _finite(shape.get("velocity_ratio"))
    speed_text = f"{speed:.2f}x" if speed is not None else "steady"
    rv = _finite(shape.get("rv_ann"))
    iv = _finite(shape.get("iv_ann"))
    vol_inputs = (f" (GARCH {rv:.0%}, options IV {iv:.0%})"
                  if rv is not None and iv is not None else "")
    if realized_range is not None and forecast_range is not None and forecast_range > 0:
        ratio = realized_range / forecast_range
        volatility_alignment = (
            "running wider than" if ratio > 1.25 else
            "running quieter than" if ratio < 0.75 else
            "tracking within"
        )
        volatility_sentence = (
            f"Realized volatility is {volatility_alignment} the forecast range; {driver} "
            f"velocity at {speed_text}{vol_inputs} drives the {direction} path."
        )
    else:
        volatility_sentence = (
            f"Volatility comparison is unavailable; {driver} velocity at {speed_text}"
            f"{vol_inputs} drives the {direction} path."
        )

    target = upper if bullish else lower
    target_text = _money(target) if target is not None else "the forecast boundary"
    close_text = _money(projected_close) if projected_close is not None else target_text
    path_text = "recovery" if bullish else "downside continuation"
    tomorrow_text = "continuation" if bullish else "recovery"
    sigma_hit = shape.get("projected_first_sigma_hit") or {}
    sigma_text = str(sigma_hit.get("level") or "the ±1σ band")
    if sigma_hit.get("price") is not None:
        sigma_text += f" at {_money(sigma_hit['price'])}"
    duration = shape.get("duration_bucket") or "1–2D"
    path_sentence = (
        f"Over the next 12–24 hours, Quant Forecast favors {path_text} toward {target_text}; "
        f"{sigma_text} is first, with a {duration} leg before tomorrow's {tomorrow_text} "
        f"window near {close_text}."
    )

    structure = _structure_summary(puzzle).rstrip(".")
    confluence_sentence = (
        f"Confluences confirm: {structure}."
        if structure else
        "Quant Forecast is the primary guide, with no secondary confluence confirmed yet."
    )
    market_update = "\n".join((
        "Market Update:",
        first_sentence,
        volatility_sentence,
        path_sentence,
        confluence_sentence,
    ))

    selected = puzzle.get("selected_confluences") or []
    pieces = {piece.get("key"): piece for piece in selected}
    walls = (pieces.get("dealer_walls_gamma") or {}).get("evidence") or {}
    call_wall, put_wall = walls.get("call_wall"), walls.get("put_wall")
    invalidation = anchor.get("invalidation_level")
    upside_levels = [
        ("Quant Forecast resistance", upper),
        ("options call wall", call_wall),
    ]
    downside_levels = [
        ("Quant Forecast target and support", lower),
        ("options put wall", put_wall),
    ]
    short_clusters = _selected_clusters(puzzle, "short_clusters")
    long_clusters = _selected_clusters(puzzle, "long_clusters")
    if short_clusters and short_clusters[0].get("price") is not None:
        upside_levels.append(("short-liquidation pool", short_clusters[0]["price"]))
    if long_clusters and long_clusters[0].get("price") is not None:
        downside_levels.append(("long-liquidation pool", long_clusters[0]["price"]))
    if invalidation is not None:
        (downside_levels if bullish else upside_levels).append(
            (f"{direction} invalidation", float(invalidation)))
    if bullish and projected_close is not None:
        upside_levels.append(("projected recovery", projected_close))
    elif not bullish and projected_close is not None:
        downside_levels.append(("projected close", projected_close))

    return (
        market_update + "\n\n"
        + _level_line("Upside:", upside_levels) + "\n"
        + _level_line("Downside:", downside_levels)
    )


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

    required_tokens = re.findall(r"\$[\d,]+(?:\.\d+)?", script["script_summary"])
    required_tokens += [
        _money(script["upper_bound"]), _money(script["lower_bound"]),
        _money(script["invalidation_level"]),
    ]
    required_tokens = sorted(set(required_tokens))
    prompt = (
        "Write a senior prop-desk partner read for the next 24 hours. "
        "Use one cohesive, authoritative human narrative. "
        "Never use headers, bullets, snake_case tokens, robotic phase labels, raw metric dumps, "
        "trade orders, or hedging language. "
        "Explain where liquidity is swept or tested, the exact PKT momentum-shift windows, "
        "the exact high and low landing levels, volatility, and the exact invalidation level. "
        "Woven naturally, use only 2 to 3 aligned confluences and never dump more. "
        "Do not add or change any price level. Lock every exact Quant Forecast level verbatim. "
        f"Required exact price tokens: {', '.join(required_tokens)}\n\n"
        f"Deterministic source: {script['script_summary']}\n"
        f"Sweep and test: {script.get('phase_1_trap', '')}\n"
        f"Momentum shift: {script.get('phase_2_trigger', '')}\n"
        f"Landing zone: {script.get('phase_3_landing', '')}\n"
        f"Aligned confluence: {script.get('structure_summary', '')}"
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
            if (text and all(token in output_tokens for token in required_tokens)
                    and script["primary_bias"].lower() in text.lower()
                    and not re.search(r"(?:Phase \d|Structural read|projected_high|projected_low|Weekly_1W|Swing_1_2D|selling_fading)", text, re.I)):
                polished = deepcopy(script)
                polished["script_summary"] = text
                return polished, None
            errors.append(f"{model} omitted or changed a required price token")
        except Exception as exc:  # Provider/model errors retain the deterministic script.
            errors.append(f"{model}: {type(exc).__name__}")
    return script, "Gemini phrasing skipped; deterministic script retained (" + "; ".join(errors) + ")."
