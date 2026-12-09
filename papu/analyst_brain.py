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
    active_view = forecast.get("active_scenario_view") or {}
    scenario = forecast.get("scenario_a") or {}
    bias = str(active_view.get("direction") or scenario.get("direction")
               or forecast.get("directional_regime") or "").upper()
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
    levels = ((forecast.get("active_scenario_view") or {}).get("invalidation") or
              (forecast.get("scenario_a") or {}).get("invalidation_a") or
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
            if evidence.get("gamma_flip") is not None:
                levels += (" with gamma flip at " if levels else "gamma flip at ") + _money(
                    evidence["gamma_flip"])
            if levels:
                details.append(f"options dealer levels near {levels}")
        elif piece.get("key") == "order_book_depth_sweeps":
            imbalance = evidence.get("imbalance_025")
            if imbalance is not None:
                detail = f"25bp book imbalance {float(imbalance):+.2f}"
                sweeps = evidence.get("sweeps") or []
                if sweeps:
                    detail += (f" and a {sweeps[-1].get('direction', 'unknown')} sweep "
                               f"of {sweeps[-1].get('move_bps', '—')} bps")
                details.append(detail)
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
    active_view = forecast.get("active_scenario_view") or {}
    bias = _bias(forecast)
    if bias not in ("BULLISH", "BEARISH"):
        return None
    high = active_view.get("projected_high") or forecast.get("projected_high") or {}
    low = active_view.get("projected_low") or forecast.get("projected_low") or {}
    close = active_view.get("projected_close") or forecast.get("projected_close") or {}
    if high.get("price") is None or low.get("price") is None:
        return None
    upper, lower = float(high["price"]), float(low["price"])
    invalidation = _hard_invalidation(forecast, bias)
    if invalidation is None:
        return None

    sequence = forecast.get("path_sequence") or {}
    scenario_b_active = str(forecast.get("plan_status") or "").upper().startswith("SCENARIO B")
    active_target = active_view.get("target") or {}
    first = sequence.get("first_target") or (forecast.get("targets") or {}).get("scenario_a", {}).get("first") or {}
    second = sequence.get("second_target") or (forecast.get("targets") or {}).get("scenario_a", {}).get("second") or {}
    if scenario_b_active:
        first = {"name": "active_scenario_target",
                 "price": active_target.get("price") or forecast.get("exact_target_price"),
                 "t_ms": active_target.get("t_ms") or forecast.get("exact_target_time_ms")}
        second = {"name": "active_scenario_close",
                  "price": active_view.get("expected_close") or close.get("price"),
                  "t_ms": (active_view.get("projected_close") or {}).get("t_ms")}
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
    raw_forecast = forecast.get("raw") or {}
    window_open_ms = int(raw_forecast.get("window_open_ms") or now_ms)
    duration_ms = {
        "WEEKLY_1W": 7 * 24 * HOUR_MS,
        "SWING_1_2D": 48 * HOUR_MS,
        "INTRADAY": 4 * HOUR_MS,
    }[mode]
    close_ms = int(raw_forecast.get("window_close_ms") or window_open_ms + duration_ms)
    exact_target = active_target.get("price")
    if exact_target is None:
        exact_target = forecast.get("exact_target_price") or close.get("price")
    return {
        "horizon_mode": mode,
        "window_open_ms": window_open_ms,
        "window_close_ms": close_ms,
        "regime": str((forecast.get("raw") or {}).get("volatility_regime") or volatility),
        "archetype": archetype,
        "primary_bias": bias,
        "active_scenario": "Scenario B" if scenario_b_active else "Scenario A",
        "exact_target_price": exact_target,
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
    alignment = {}
    for horizon in ("1h", "4h", "1d", "1w", "1M"):
        forecast = forecasts.get(horizon) or {}
        active = forecast.get("active_scenario_view") or {}
        target = active.get("target") or {}
        exact_target = target.get("price")
        if exact_target is None:
            exact_target = forecast.get("exact_target_price")
        alignment[horizon] = {
            "available": bool(forecast.get("available")),
            "scenario": forecast.get("active_scenario") or "Scenario A",
            "status": forecast.get("plan_status") or "SCENARIO A ACTIVE",
            "direction": str(active.get("direction") or forecast.get("directional_regime") or "unavailable").upper(),
            "target": exact_target,
            "invalidation": active.get("invalidation") or forecast.get("invalidation") or {},
        }
    raw_puzzle = (puzzles.get("SWING_1_2D") or puzzles.get("INTRADAY")
                  or puzzles.get("WEEKLY_1W") or {})
    raw_confluences = raw_puzzle.get("raw_market_confluences") or {}
    for script in scripts:
        script["confluence"]["quant_forecast_alignment"] = alignment
        script["confluence"]["raw_market_confluences"] = raw_confluences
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
    """Render a five-part prop-desk brief from active QF levels and raw market data only."""
    by_mode = {script["horizon_mode"]: script for script in scripts}
    anchor = by_mode.get("SWING_1_2D") or by_mode.get("INTRADAY") or by_mode.get("WEEKLY_1W")
    if anchor is None:
        return (
            "Market Update:\n"
            "BTC spot and the active Quant Forecast scenario are unavailable; no directional call is confirmed.\n\n"
            "Quant Forecast Alignment:\n1H unavailable · 4H unavailable · 1D unavailable · 1W unavailable · 1M unavailable\n\n"
            "Raw Confluences:\nOrder book unavailable · Gamma walls/flip unavailable · Liquidation clusters unavailable · OI/Funding unavailable\n\n"
            "Upside: unavailable\n\n"
            "Downside: unavailable"
        )

    confluence = anchor.get("confluence") or {}
    puzzle = confluence.get("puzzle") or {}
    alignment = confluence.get("quant_forecast_alignment") or {}
    raw = confluence.get("raw_market_confluences") or {}
    daily = alignment.get("1d") or {}
    focus = daily if daily.get("available") else alignment.get("4h") or {}
    bias = str(focus.get("direction") or anchor.get("primary_bias") or "NEUTRAL").upper()
    bullish = bias == "BULLISH"
    direction = "bullish" if bullish else "bearish" if bias == "BEARISH" else "range-bound"
    scenario = str(focus.get("scenario") or anchor.get("active_scenario") or "Scenario A")
    target = _finite(focus.get("target"))
    invalidation = focus.get("invalidation") or anchor.get("invalidation_level")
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

    def invalidation_text(levels) -> str:
        if isinstance(levels, (int, float)):
            return _money(levels)
        if not isinstance(levels, dict) or not levels:
            return "unavailable"
        return ", ".join(f"{side} {_money(value)}" for side, value in levels.items()
                          if value is not None) or "unavailable"

    def target_text(value) -> str:
        return _money(value) if _finite(value) is not None else "unavailable"

    spot_text = _money(live_spot) if live_spot is not None else "unavailable"
    target_text_1d = target_text(target)
    rationale = (f"spot is {('above' if live_spot >= reference else 'below')} the {('1D' if daily.get('available') else '4H')} origin"
                 if live_spot is not None and reference is not None else
                 "the locked 1D path is the primary anchor")
    market_update = (
        "Market Update:\n"
        f"BTC {spot_text}; {direction} 24–48h bias, {scenario} active on 1D toward "
        f"{target_text_1d}, invalidated {invalidation_text(invalidation)}; {rationale}."
    )

    labels = (("1h", "1H"), ("4h", "4H"), ("1d", "1D"), ("1w", "1W"), ("1M", "1M"))
    alignment_lines = []
    for key, label in labels:
        item = alignment.get(key) or {}
        if not item.get("available"):
            alignment_lines.append(f"{label} unavailable")
            continue
        alignment_lines.append(
            f"{label} {item.get('scenario', 'Scenario A')} {item.get('direction', 'unavailable')} "
            f"target {target_text(item.get('target'))}; invalidation "
            f"{invalidation_text(item.get('invalidation'))}"
        )
    alignment_section = "Quant Forecast Alignment:\n" + "\n".join(alignment_lines)

    order_book = raw.get("order_book") or {}
    imbalance = _finite(order_book.get("imbalance_025"))
    book_line = "Order book unavailable"
    if imbalance is not None:
        book_line = (f"Order book: 25bp imbalance {imbalance:+.2f}; "
                     f"bid/ask depth {order_book.get('bid_025', '—')}/"
                     f"{order_book.get('ask_025', '—')} BTC")
        sweeps = order_book.get("sweeps") or []
        if sweeps:
            recent = sweeps[-1]
            book_line += (f"; latest {recent.get('direction', 'unknown')} sweep "
                          f"{recent.get('move_bps', '—')} bps, "
                          f"{recent.get('cleared_btc', '—')} BTC cleared")
    gamma = raw.get("options_gamma") or {}
    gamma_line = (
        f"Gamma walls/flip: call {target_text(gamma.get('call_wall'))}, "
        f"put {target_text(gamma.get('put_wall'))}, flip {target_text(gamma.get('gamma_flip'))}"
    )
    liquidation = raw.get("liquidation_clusters") or {}
    long_clusters = liquidation.get("long_clusters") or []
    short_clusters = liquidation.get("short_clusters") or []
    def cluster_text(clusters):
        return ", ".join(target_text(item.get("price")) for item in clusters[:3]) or "unavailable"
    liquidation_line = (f"Liquidation magnets: long {cluster_text(long_clusters)}; "
                        f"short {cluster_text(short_clusters)}")
    oi_funding = raw.get("oi_funding") or {}
    oi = _finite(oi_funding.get("oi_change_24h_pct"))
    funding = _finite(oi_funding.get("funding_rate"))
    ratio = _finite(oi_funding.get("long_short_ratio"))
    oi_line = ("OI/Funding: OI 24h " + (f"{oi:+.2f}%" if oi is not None else "unavailable")
               + "; funding " + (f"{funding * 100:+.4f}%" if funding is not None else "unavailable")
               + "; long/short " + (f"{ratio:.2f}" if ratio is not None else "unavailable"))
    raw_section = "Raw Confluences:\n" + "\n".join(
        (book_line, gamma_line, liquidation_line, oi_line))

    horizons = [alignment.get(key) or {} for key, _ in labels]
    upside = []
    downside = []
    for item in horizons:
        if not item.get("available") or item.get("target") is None:
            continue
        (upside if str(item.get("direction")).upper() == "BULLISH" else downside).append(
            f"{target_text(item['target'])} ({item.get('scenario', 'Scenario A')})")
    if gamma.get("call_wall") is not None:
        upside.insert(0, f"call-wall resistance {target_text(gamma['call_wall'])}")
    if bias == "BEARISH" and invalidation:
        upside.append(f"bull-trap invalidation trigger {invalidation_text(invalidation)}")
    elif bias == "BULLISH" and invalidation:
        downside.append(f"bull invalidation trigger {invalidation_text(invalidation)}")
    for item in short_clusters[:2]:
        if item.get("price") is not None:
            upside.append(f"short-liquidation magnet {target_text(item['price'])}")
    for item in long_clusters[:3]:
        if item.get("price") is not None:
            downside.append(f"long-liquidation target {target_text(item['price'])}")
    upside_section = "Upside: " + ("; ".join(upside) if upside else "resistance unavailable")
    downside_section = "Downside: " + ("; ".join(downside) if downside else "staged targets unavailable")
    return "\n\n".join((market_update, alignment_section, raw_section,
                          upside_section, downside_section))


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
