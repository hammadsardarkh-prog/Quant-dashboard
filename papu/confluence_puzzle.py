"""Four-piece, deterministic market-structure confluence puzzle."""
from __future__ import annotations

def _value(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _num(value):
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def _within(value, low, high, tolerance=0.0):
    return value is not None and low is not None and high is not None and low - tolerance <= value <= high + tolerance


def _flow(m) -> dict:
    flow = getattr(m, "taker_flow", None)
    frames = _value(flow, "frames", {}) or {}
    df = frames.get("1h") if hasattr(frames, "get") else None
    delta, delta_trend = None, "unavailable"
    if df is not None and not df.empty and "delta" in df:
        recent = float(df["delta"].tail(4).sum())
        prior = float(df["delta"].iloc[-8:-4].sum()) if len(df) >= 8 else 0.0
        delta = recent
        delta_trend = "buying" if recent > 0 else "selling" if recent < 0 else "balanced"
        if len(df) >= 8 and (recent - prior) * (1 if recent >= 0 else -1) < 0:
            delta_trend = "buying_fading" if recent >= 0 else "selling_fading"
    return {"available": bool(_value(flow, "available", False)),
            "delta_btc_recent": delta, "delta_trend": delta_trend}


def _nearest_clusters(snapshot, key: str, limit: int = 3) -> list[dict]:
    clusters = _value(snapshot, key, []) or []
    out = []
    for cluster in clusters:
        out.append({
            "price": _num(_value(cluster, "price")),
            "notional_usd": _num(_value(cluster, "notional_usd")),
            "distance_pct": _num(_value(cluster, "distance_pct")),
            "wallets": _value(cluster, "wallets"),
        })
    return sorted(out, key=lambda item: abs(item["distance_pct"] or 0))[:limit]


def _event_info(m, now_ms: int) -> dict:
    calendar = getattr(m, "calendar", None)
    events = (_value(calendar, "events", []) or []) if _value(calendar, "available", False) else []
    from core.indicators.event_regime import read as read_event_regime
    from core.indicators.weekend import read as read_weekend

    regime = read_event_regime(events, now_ms).to_state()
    weekend = read_weekend(now_ms).to_state()
    relevant = []
    for event in events:
        title = str(event.get("title") or "")
        title_upper = title.upper()
        if not any(term in title_upper for term in ("FOMC", "CPI")):
            continue
        if event.get("time_ms") is None:
            continue
        days = (int(event["time_ms"]) - now_ms) / 86_400_000
        if 0 <= days <= 10:
            relevant.append({"title": title, "time_ms": int(event["time_ms"]),
                             "days_until": round(days, 2)})
    return {"event_regime": regime, "upcoming_fomc_cpi": relevant,
            "weekend": weekend}


def _match_playbook(m, forecasts: dict, mode: str, now_ms: int,
                    walls: dict, flow: dict, bias: str) -> str | None:
    horizon = ("4h" if mode == "INTRADAY" else
               "1w" if mode in ("WEEKLY", "WEEKLY_1W") else "1d")
    forecast = forecasts.get(horizon) or {}
    velocity = _num(forecast.get("velocity_ratio")) or 0.0
    high = _num((forecast.get("projected_high") or {}).get("price"))
    low = _num((forecast.get("projected_low") or {}).get("price"))
    delta = _num(flow.get("delta_btc_recent"))
    futures = getattr(m, "futures", None)
    oi_change = _num(_value(futures, "oi_change_24h_pct"))
    funding = _num(_value(futures, "funding_rate"))
    ls_ratio = _num(_value(futures, "long_short_ratio"))
    origin = _num(forecast.get("origin"))
    call_wall, put_wall = walls.get("call_wall"), walls.get("put_wall")

    if (velocity >= 1.35 and delta is not None and
            ((bias == "BULLISH" and delta > 0) or (bias == "BEARISH" and delta < 0)) and
            oi_change is not None and oi_change > 0 and
            ((bias == "BULLISH" and call_wall is not None and origin is not None
              and high is not None and origin < call_wall <= high)
             or (bias == "BEARISH" and put_wall is not None and origin is not None
                 and low is not None and low <= put_wall < origin))):
        return "HIGH_VELOCITY_SIGMA_BREAKOUT"

    events = _event_info(m, now_ms)
    if (events["upcoming_fomc_cpi"] and
            any(5 <= item["days_until"] <= 10 for item in events["upcoming_fomc_cpi"])
            and velocity < 0.8 and call_wall is not None and put_wall is not None
            and high is not None and low is not None and low >= put_wall and high <= call_wall):
        return "PRE_EVENT_RANGE_COMPRESSION"

    if events["weekend"].get("weekend") or events["weekend"].get("phase") == "starting":
        return "FRIDAY_WEEKEND_LIQUIDITY_DRIFT"

    weekly = (forecasts.get("1w") or {}).get("directional_regime")
    monthly = (forecasts.get("1M") or {}).get("directional_regime")
    htf = str(weekly or monthly or "").upper()
    crowded_longs = (funding is not None and funding >= 0.0005) or (ls_ratio is not None and ls_ratio >= 1.5)
    crowded_shorts = (funding is not None and funding <= -0.0005) or (ls_ratio is not None and ls_ratio <= 0.67)
    if oi_change is not None and oi_change > 0 and (
            (crowded_longs and htf == "BEARISH") or (crowded_shorts and htf == "BULLISH")):
        return "CROWDED_FUNDING_OI_SQUEEZE"

    sequence = forecast.get("path_sequence") or {}
    first = sequence.get("first_target") or {}
    second = sequence.get("second_target") or {}
    origin = _num(forecast.get("origin"))
    is_v_recovery = (str(first.get("name", "")).endswith("high")
                     and str(second.get("name", "")).endswith("low")
                     and forecast.get("directional_regime") == "bullish"
                     and origin is not None and high is not None and low is not None
                     and high > origin > low and call_wall is not None and put_wall is not None
                     and _within(call_wall, low, high) and _within(put_wall, low, high)
                     and (crowded_longs or (funding is not None and funding > 0)))
    if is_v_recovery:
        return "BULL_TRAP_LIQUIDATION_FLUSH_V_RECOVERY"
    return None


def synthesize(m, forecasts: dict, mode: str, now_ms: int) -> dict:
    """Score only dealer walls, liquidation magnets, real flow/leverage, and macro/session state."""
    horizon = ("4h" if mode == "INTRADAY" else
               "1w" if mode in ("WEEKLY", "WEEKLY_1W") else "1d")
    forecast = forecasts.get(horizon) or {}
    high = _num((forecast.get("projected_high") or {}).get("price"))
    low = _num((forecast.get("projected_low") or {}).get("price"))
    origin = _num(forecast.get("origin"))
    side = str(forecast.get("primary_target_side") or "").upper()
    if side not in ("UP", "DOWN"):
        side = "UP" if forecast.get("directional_regime") == "bullish" else \
            "DOWN" if forecast.get("directional_regime") == "bearish" else ""
    bias = "BULLISH" if side == "UP" else "BEARISH" if side == "DOWN" else "NEUTRAL"

    options = getattr(m, "options", None)
    gamma_map = _value(options, "gamma_by_desk", {}) or {}
    gamma_desk = ("live" if mode == "INTRADAY" else
                  "weekly" if mode in ("WEEKLY", "WEEKLY_1W") else "intraday")
    gamma = (gamma_map.get(gamma_desk) or _value(options, "gamma") or {})
    call_wall, put_wall = _num(_value(gamma, "call_wall")), _num(_value(gamma, "put_wall"))
    max_pain = _num(_value(options, "max_pain"))
    gamma_available = bool(_value(options, "available", False) and
                           (call_wall is not None or put_wall is not None or max_pain is not None))
    walls = {"call_wall": call_wall, "put_wall": put_wall, "max_pain": max_pain,
             "regime": _value(gamma, "regime"), "gamma_desk": gamma_desk}
    tolerance = max(0.0, (high - low) * 0.05) if high is not None and low is not None else 0.0
    wall_in_path = (_within(call_wall, low, high, tolerance) or
                    _within(put_wall, low, high, tolerance) or
                    _within(max_pain, low, high, tolerance))
    options_piece = {
        "key": "dealer_walls_gamma", "label": "Options dealer walls & gamma",
        "available": gamma_available, "alignment": "aligned" if wall_in_path else "conflicting" if gamma_available else "neutral",
        "evidence": walls,
    }

    liq = getattr(m, "liq_levels", None)
    long_clusters, short_clusters = _nearest_clusters(liq, "longs"), _nearest_clusters(liq, "shorts")
    liq_prices = [item["price"] for item in long_clusters + short_clusters if item["price"] is not None]
    liquidation_snapshot = getattr(m, "liquidations", None)
    forced = {
        "total_usd": _num(_value(liquidation_snapshot, "total_usd")),
        "long_usd": _num(_value(liquidation_snapshot, "long_usd")),
        "short_usd": _num(_value(liquidation_snapshot, "short_usd")),
        "last_hour_usd": _num(_value(liquidation_snapshot, "last_hour_usd")),
    }
    liq_available = bool(_value(liq, "available", False) or _value(liquidation_snapshot, "available", False))
    liq_match = any(_within(price, low, high, tolerance) for price in liq_prices)
    imbalance_conflict = (forced["long_usd"] is not None and forced["short_usd"] is not None
                          and ((bias == "BULLISH" and forced["long_usd"] > 2 * max(forced["short_usd"], 1))
                               or (bias == "BEARISH" and forced["short_usd"] > 2 * max(forced["long_usd"], 1))))
    liquidation_piece = {
        "key": "liquidation_magnets", "label": "Liquidation magnets & forced liquidations",
        "available": liq_available,
        "alignment": "aligned" if liq_match else "conflicting" if imbalance_conflict else "neutral",
        "evidence": {"long_clusters": long_clusters, "short_clusters": short_clusters,
                     "forced_liquidations": forced},
    }

    flow = _flow(m)
    futures = getattr(m, "futures", None)
    flow.update({
        "funding_rate": _num(_value(futures, "funding_rate")),
        "oi_change_24h_pct": _num(_value(futures, "oi_change_24h_pct")),
        "long_short_ratio": _num(_value(futures, "long_short_ratio")),
    })
    delta = flow["delta_btc_recent"]
    flow_aligned = ((bias == "BULLISH" and delta is not None and delta > 0) or
                    (bias == "BEARISH" and delta is not None and delta < 0))
    flow_conflict = ((bias == "BULLISH" and delta is not None and delta < 0) or
                     (bias == "BEARISH" and delta is not None and delta > 0))
    flow_piece = {
        "key": "order_flow_leverage", "label": "Taker order flow & leverage crowding",
        "available": bool(flow["available"] or _value(futures, "available", False)),
        "alignment": "aligned" if flow_aligned else "conflicting" if flow_conflict else "neutral",
        "evidence": flow,
    }

    macro = _event_info(m, now_ms)
    velocity = _num(forecast.get("velocity_ratio")) or 0.0
    event_or_weekend = bool(macro["event_regime"].get("active") or
                            macro["upcoming_fomc_cpi"] or
                            macro["weekend"].get("weekend") or
                            macro["weekend"].get("phase") == "starting")
    range_compressed = (
        velocity < 0.8 and call_wall is not None and put_wall is not None
        and high is not None and low is not None and put_wall <= low <= high <= call_wall
    )
    event_expansion = bool(macro["event_regime"].get("active") and velocity >= 1.0)
    weekend_phase = (macro["weekend"].get("weekend") or
                     macro["weekend"].get("phase") == "starting")
    weekend_stable = bool(weekend_phase and velocity < 1.35 and
                          origin is not None and low is not None and high is not None
                          and low <= origin <= high)
    macro_alignment = "aligned" if range_compressed or event_expansion or weekend_stable else \
        "conflicting" if event_or_weekend and velocity >= 1.35 and weekend_phase else "neutral"
    macro_piece = {
        "key": "macro_session", "label": "Macro event & session regime",
        "available": bool(_value(getattr(m, "calendar", None), "available", False)),
        "alignment": macro_alignment,
        "evidence": macro,
    }
    pieces = [options_piece, liquidation_piece, flow_piece, macro_piece]
    aligned = sum(piece["alignment"] == "aligned" for piece in pieces)
    conflicting = sum(piece["alignment"] == "conflicting" for piece in pieces)
    priority = ("dealer_walls_gamma", "liquidation_magnets",
                "order_flow_leverage", "macro_session")
    piece_rank = {key: rank for rank, key in enumerate(priority)}
    selected_confluences = sorted(
        (piece for piece in pieces if piece["alignment"] == "aligned"),
        key=lambda piece: piece_rank.get(piece["key"], 99),
    )[:3]
    matched = _match_playbook(m, forecasts, mode, now_ms, walls, flow, bias)
    return {
        "mode": mode, "horizon": horizon, "bias": bias, "origin": origin,
        "projected_high": high, "projected_low": low, "pieces": pieces,
        "selected_confluences": selected_confluences,
        "aligned_pieces": aligned, "conflicting_pieces": conflicting,
        "matched_playbook": matched,
    }
