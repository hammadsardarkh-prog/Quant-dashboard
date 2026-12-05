"""Unified multi-horizon Monte Carlo forecasts for the Quant Forecast sub-pages.

MATHEMATICALLY LOCKED: the core GARCH + Options + Velocity path engine is the
single source of forecast candle math. Future feature work (including Papu, UI
styling, and Discord alerts) must consume ``build_horizon_bundle`` read-only
and must not mutate or replace its candle math.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from core.indicators import garch
from core.indicators.liquidity import volume_profile
from core.indicators.volatility import hurst

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
WEEK_MS = 7 * DAY_MS
PATHS = 3000
SUB_STEPS = 6
SEED = 42
BAND_LOW, BAND_HIGH = 16.0, 84.0
STUDENT_DF = 4.5


@dataclass(frozen=True)
class HorizonSpec:
    label: str
    base_candle: str
    bar_ms: int
    steps: int
    iv_weight: float
    gamma_desk: str
    flow_primary: str
    flow_secondary: str | None
    minimum_history: int
    projected_candle_ms: int
    projected_steps: int
    substeps: int = SUB_STEPS


HORIZONS: dict[str, HorizonSpec] = {
    "4h": HorizonSpec("4-Hour", "15m", 15 * 60_000, 4, 0.35, "live", "15m", "4h", 100,
                      HOUR_MS, 4),
    "1d": HorizonSpec("1-Day (24h)", "1h", HOUR_MS, 6, 0.35, "intraday", "1h", "4h", 100,
                      4 * HOUR_MS, 6),
    "1w": HorizonSpec("1-Week", "4h", 4 * HOUR_MS, 7, 0.50, "weekly", "4h", "1d", 100,
                      DAY_MS, 7),
    "1M": HorizonSpec("1-Month", "1d", DAY_MS, 5, 0.60, "monthly", "1d", "1w", 100,
                      WEEK_MS, 5),
}

FACTOR_WEIGHTS = {
    "Momentum": 0.19,
    "Value Area": 0.19,
    "Taker Delta": 0.19,
    "Open Interest": 0.14,
    "Funding": 0.14,
    "IV Skew": 0.09,
    "Dealer Gamma": 0.02,
    "Liquidation Pressure": 0.02,
    "Price Structure": 0.02,
}


def json_safe_copy(value: Any, _ancestors: set[int] | None = None) -> Any:
    """Return a detached JSON-compatible copy, replacing cycles rather than propagating them."""
    ancestors = set() if _ancestors is None else _ancestors
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, np.generic):
        return json_safe_copy(value.item(), ancestors)
    if isinstance(value, np.ndarray):
        return json_safe_copy(value.tolist(), ancestors)
    if isinstance(value, pd.DataFrame):
        return json_safe_copy(value.to_dict(orient="records"), ancestors)
    if isinstance(value, pd.Series):
        return json_safe_copy(value.tolist(), ancestors)
    if isinstance(value, Mapping):
        identity = id(value)
        if identity in ancestors:
            return "[circular reference omitted]"
        ancestors.add(identity)
        copied = {str(key): json_safe_copy(item, ancestors) for key, item in value.items()}
        ancestors.remove(identity)
        return copied
    if isinstance(value, (list, tuple, set)):
        identity = id(value)
        if identity in ancestors:
            return "[circular reference omitted]"
        ancestors.add(identity)
        copied = [json_safe_copy(item, ancestors) for item in value]
        ancestors.remove(identity)
        return copied
    if hasattr(value, "model_dump"):
        return json_safe_copy(value.model_dump(), ancestors)
    return str(value)


def _clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def candle_open_ms(horizon: str, now_ms: int) -> int:
    spec = HORIZONS[horizon]
    if horizon == "1w":
        epoch_monday = 4 * DAY_MS
        return now_ms - (now_ms - epoch_monday) % WEEK_MS
    if horizon == "1M":
        from datetime import datetime, timezone
        d = datetime.fromtimestamp(now_ms / 1000, timezone.utc)
        return int(datetime(d.year, d.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
    if horizon == "1d":
        return now_ms - now_ms % DAY_MS
    if horizon == "4h":
        return now_ms - now_ms % (4 * HOUR_MS)
    return now_ms - now_ms % spec.bar_ms


def window_bounds(horizon: str, now_ms: int) -> tuple[int, int]:
    """Return the PKT-defined anchor and close as UTC epoch milliseconds."""
    start = candle_open_ms(horizon, now_ms)
    if horizon == "1M":
        d = datetime.fromtimestamp(start / 1000, timezone.utc)
        next_month = datetime(d.year + (d.month == 12), 1 if d.month == 12 else d.month + 1,
                              1, tzinfo=timezone.utc)
        end = int(next_month.timestamp() * 1000)
    elif horizon == "1w":
        end = start + WEEK_MS
    elif horizon == "1d":
        end = start + DAY_MS
    else:
        end = start + 4 * HOUR_MS
    return start, end


def cache_key(horizon: str, candle_open_ms: int, spot: float | None) -> tuple[str, int, int]:
    rounded = int(round(float(spot or 0.0)))
    return (horizon, int(candle_open_ms), rounded)


def _frame(m, horizon: str) -> pd.DataFrame | None:
    spec = HORIZONS[horizon]
    df = (getattr(getattr(m, "spot", None), "frames", None) or {}).get(spec.base_candle)
    if df is None or df.empty:
        return None
    return df.copy()


def _window_open_price(df: pd.DataFrame, window_open_ms: int) -> float:
    timestamps = pd.to_numeric(df["timestamp"], errors="coerce")
    exact = df.loc[timestamps == int(window_open_ms)]
    if not exact.empty:
        return float(exact.iloc[-1]["open"])
    historical = df.loc[timestamps <= int(window_open_ms)]
    row = historical.iloc[-1] if not historical.empty else df.iloc[0]
    return float(row["open"])


def _annualized_rv(closes: np.ndarray, bar_ms: int) -> float | None:
    if len(closes) < 21:
        return None
    r = np.diff(np.log(closes[np.isfinite(closes) & (closes > 0)]))
    if len(r) < 20:
        return None
    sigma = float(np.std(r, ddof=1))
    if not math.isfinite(sigma) or sigma <= 0:
        return None
    bars_per_year = 365 * DAY_MS // bar_ms
    return sigma * math.sqrt(bars_per_year)


def _garch_sigmas(df: pd.DataFrame, spec: HorizonSpec) -> tuple[list[float], dict]:
    closes = df["close"].astype(float).to_numpy()
    returns = garch.log_returns(closes)
    if len(returns) < spec.minimum_history:
        sigma = float(np.std(returns, ddof=1)) if len(returns) > 1 else None
        if sigma is None or not math.isfinite(sigma) or sigma <= 0:
            return [], {"method": "rolling std fallback", "available": False, "reason": "insufficient history"}
        sigmas = [sigma * math.sqrt(spec.projected_candle_ms / spec.bar_ms)] * spec.projected_steps
        rv_ann = sigma * math.sqrt((365 * DAY_MS) / spec.bar_ms)
        return sigmas, {
            "method": "rolling std fallback",
            "available": True,
            "alpha": None,
            "beta": None,
            "rv_ann": rv_ann,
            "fit_bars": len(returns),
        }

    fit = garch.fit(returns, hours=500)
    if fit is None:
        sigma = float(np.std(returns[-500:], ddof=1))
        sigmas = [sigma * math.sqrt(spec.projected_candle_ms / spec.bar_ms)] * spec.projected_steps
        rv_ann = sigma * math.sqrt((365 * DAY_MS) / spec.bar_ms)
        return sigmas, {"method": "rolling std fallback", "available": True, "rv_ann": rv_ann,
                        "alpha": None, "beta": None, "fit_bars": len(returns)}

    base_per_projection = max(1, spec.projected_candle_ms // spec.bar_ms)
    sigmas = []
    for k in range(spec.projected_steps):
        variance = sum(max(fit.var_ahead(k * base_per_projection + j + 1), 0.0)
                       for j in range(base_per_projection))
        sigmas.append(math.sqrt(variance))
    rv_ann = math.sqrt(max(float(fit.var_ahead(1)), 0.0)) * math.sqrt((365 * DAY_MS) / spec.bar_ms)
    return sigmas, {"method": "GARCH(1,1)", "available": True, "alpha": fit.alpha, "beta": fit.beta,
                    "rv_ann": rv_ann, "fit_bars": fit.n,
                    "compression": round(fit.compression, 3)}


def _iv_from_m(m) -> tuple[float | None, float | None]:
    options = getattr(m, "options", None)
    if options is None or not getattr(options, "available", False):
        return None, None
    iv = getattr(options, "iv_atm", None)
    skew = getattr(options, "iv_skew", None)
    iv = float(iv) if iv is not None and math.isfinite(float(iv)) else None
    skew = float(skew) if skew is not None and math.isfinite(float(skew)) else None
    return iv, skew


def _gamma(m, desk: str) -> dict:
    options = getattr(m, "options", None)
    if options is None or not getattr(options, "available", False):
        return {"available": False, "regime": "unknown"}
    own = (getattr(options, "gamma_by_desk", None) or {}).get(desk)
    if isinstance(own, dict) and own.get("available"):
        return own
    gamma = getattr(options, "gamma", None)
    return gamma if isinstance(gamma, dict) else {"available": False, "regime": "unknown"}


def _flow_frame(m, spec: HorizonSpec) -> pd.DataFrame | None:
    flow = getattr(m, "taker_flow", None)
    frames = (getattr(flow, "frames", None) or {}) if getattr(flow, "available", False) else {}
    df = frames.get(spec.flow_primary)
    if df is None or df.empty:
        df = frames.get(spec.flow_secondary) if spec.flow_secondary else None
    return None if df is None or df.empty else df.copy()


def _macro_events_in_window(m, now_ms: int, end_ms: int) -> list[dict]:
    calendar = getattr(m, "calendar", None)
    if calendar is None or not getattr(calendar, "available", False):
        return []
    out = []
    for event in getattr(calendar, "events", []) or []:
        t = event.get("time_ms")
        if (t is not None and now_ms <= int(t) <= end_ms
                and str(event.get("impact", "")).lower() == "high"
                and str(event.get("country", "")).upper() in ("USD", "")):
            out.append(event)
    return out


def _plain_volatility_tier(annualized_vol: float | None, sigma: float | None = None) -> str:
    if annualized_vol is not None:
        if annualized_vol >= 0.80:
            return "Very High"
        if annualized_vol >= 0.55:
            return "High"
        if annualized_vol >= 0.30:
            return "Moderate"
        return "Low"
    if sigma is not None:
        return "Very High" if sigma >= 0.02 else "High" if sigma >= 0.012 else "Moderate" if sigma >= 0.006 else "Low"
    return "Moderate"


def _blended_annual_vol(sim: dict, horizon: str) -> float | None:
    rv, iv = sim.get("rv_ann"), sim.get("iv_ann")
    if rv is None:
        return float(iv) if iv is not None else None
    if iv is None:
        return float(rv)
    weight = float(sim.get("iv_weight", HORIZONS[horizon].iv_weight))
    return math.sqrt((1.0 - weight) * float(rv) ** 2 + weight * float(iv) ** 2)


def _velocity_metrics(df: pd.DataFrame, spec: HorizonSpec, rv_ann: float | None,
                      iv_ann: float | None) -> dict:
    """Compare instantaneous and exponentially decayed impulse with expected step volatility."""
    closes = df["close"].astype(float).to_numpy()
    valid = closes[np.isfinite(closes) & (closes > 0)]
    returns = np.diff(np.log(valid))
    recent = returns[-3:]
    momentum = float(np.sum(recent)) if len(recent) else 0.0
    weight = spec.iv_weight
    if rv_ann is None:
        blended = float(iv_ann) if iv_ann is not None else None
    elif iv_ann is None:
        blended = float(rv_ann)
    else:
        blended = math.sqrt((1.0 - weight) * float(rv_ann) ** 2 + weight * float(iv_ann) ** 2)
    year_ms = 365 * DAY_MS
    expected_step_sigma = (blended * math.sqrt(spec.projected_candle_ms / year_ms)
                           if blended is not None else 0.0)
    expansion = 1.0
    if rv_ann is not None and iv_ann is not None and blended and blended > 0:
        expansion = math.sqrt(max(float(rv_ann), float(iv_ann)) / blended)
    impulse_returns = returns[-12:]
    decay = math.exp(-1.0 / 6.0)
    impulse = sum(float(value) * decay ** (len(impulse_returns) - index - 1)
                  for index, value in enumerate(impulse_returns))
    instantaneous = abs(float(recent[-1])) if len(recent) else 0.0
    impulse_velocity = max(instantaneous, abs(impulse))
    live_step_velocity = (impulse_velocity * math.sqrt(
        spec.projected_candle_ms / spec.bar_ms) * expansion)
    ratio = live_step_velocity / expected_step_sigma if expected_step_sigma > 0 else 0.0
    active_sigma_band = (
        f"{1.0 + 2.0 * max(0.0, math.tanh(math.log(max(ratio, 1e-6)))):.2f}σ")
    return {
        "velocity_ratio": round(float(ratio), 4),
        "velocity_side": "UP" if momentum >= 0 else "DOWN",
        "live_step_velocity": round(float(live_step_velocity), 8),
        "expected_step_sigma": round(float(expected_step_sigma), 8),
        "active_sigma_band": active_sigma_band,
        "velocity_volatility_adjustment": round(float(expansion), 4),
    }


def _higher_bias_direction(context: dict[str, dict] | None,
                            horizon: str | None = None) -> str | None:
    nearest_first = {
        "4h": ("1d", "1w", "1M"),
        "1d": ("1w", "1M"),
        "1w": ("1M",),
        "1M": (),
    }.get(horizon, ("1M", "1w", "1d"))
    for horizon in nearest_first:
        payload = (context or {}).get(horizon) or {}
        if payload.get("available"):
            direction = str(payload.get("directional_regime") or "neutral").lower()
            if direction in ("bullish", "bearish"):
                return direction
    return None


def _continuous_alignment_score(velocity_side: str, iv_skew: float | None,
                               context: dict[str, dict] | None,
                               sigma_log_ratio: float = 0.0,
                               horizon: str | None = None) -> float:
    """Measure directional agreement between velocity, options skew, and weekly/monthly drift."""
    velocity_sign = 1.0 if str(velocity_side).upper() == "UP" else -1.0
    weighted_bias = 0.0
    available_weight = 0.0
    weights = (("1d", 0.5), ("1w", 0.3), ("1M", 0.2)) if horizon == "4h" else (
        ("1w", 0.6), ("1M", 0.4))
    for name, weight in weights:
        payload = (context or {}).get(name) or {}
        if payload.get("available"):
            drift = float(payload.get("net_drift") or 0.0)
            pressure = math.tanh(2.0 * drift)
            if horizon == "4h" and name == "1d":
                parent_velocity = float(payload.get("velocity_ratio") or 0.0)
                parent_side = 1.0 if str(payload.get("velocity_side") or "").upper() == "UP" else -1.0
                pressure = 0.5 * pressure + 0.5 * parent_side * math.tanh(
                    math.log(max(parent_velocity, 1e-6)))
            weighted_bias += weight * pressure
            available_weight += weight
    htf_pressure = weighted_bias / max(available_weight, 1e-6)
    skew_pressure = math.tanh(
        (-float(iv_skew) / 10.0 if iv_skew is not None else 0.0)
        + 0.25 * float(sigma_log_ratio))
    component_weight = 0.5 * (iv_skew is not None) + 0.5 * (available_weight > 0.0)
    directional_pressure = (
        0.5 * skew_pressure + 0.5 * htf_pressure
    ) / max(component_weight, 1e-6)
    return _clip(velocity_sign * directional_pressure)


def _velocity_tail_scaling(velocity_ratio: float, realized_sigma: float,
                           garch_sigma: float, align_score: float,
                           elasticity: float) -> tuple[float, float, float]:
    log_velocity = math.log(max(float(velocity_ratio), 1e-6))
    log_sigma_ratio = math.log(max(
        float(realized_sigma) / max(float(garch_sigma), 1e-6), 1e-6))
    velocity_activation = max(0.0, math.tanh(log_velocity))
    signal = (
        max(0.0, math.tanh(log_velocity + 0.5 * log_sigma_ratio))
        * velocity_activation * max(0.0, float(align_score))
    )
    multiplier = 1.0 + _clip(float(elasticity), 0.25, 1.25) * signal
    return multiplier, _clip(signal, 0.0, 1.0), log_sigma_ratio


def _squeeze_tag(gamma: dict, net_score: float, sigma_ratio: float) -> str:
    if gamma.get("available") and gamma.get("regime") == "positive" and abs(net_score) < 0.35:
        return "High Squeeze"
    if gamma.get("available") and gamma.get("regime") == "negative":
        return "Trend Expansion"
    if sigma_ratio < 0.8:
        return "Low Squeeze"
    if abs(net_score) < 0.20:
        return "Choppy Range"
    return "Trend Expansion"


def _factor_scores(df: pd.DataFrame, m, spec: HorizonSpec, iv_skew: float | None,
                   volume: Any, weight_multipliers: dict[str, float] | None = None,
                   gamma: dict | None = None
                   ) -> dict[str, dict]:
    closes = df["close"].astype(float).to_numpy()
    price = float(closes[-1])
    returns = np.diff(np.log(closes[np.isfinite(closes) & (closes > 0)]))
    bars = max(5, spec.steps // 4)
    momentum_return = math.log(price / float(closes[-bars - 1])) if len(closes) > bars else 0.0
    sigma = float(np.std(returns[-max(50, bars):], ddof=1)) if len(returns) >= 2 else 0.0
    momentum = _clip(math.tanh(momentum_return / (2.0 * sigma)) if sigma > 0 else momentum_return / 0.01)

    if getattr(volume, "available", False):
        poc = float(volume.poc)
        lo, hi = float(volume.value_area_low), float(volume.value_area_high)
        value_score = _clip((price - poc) / max((hi - lo) / 2.0, price * 1e-6))
    else:
        value_score = 0.0

    flow_df = _flow_frame(m, spec)
    flow_score = 0.0
    oi_score = 0.0
    funding_score = 0.0
    if flow_df is not None:
        if "delta" in flow_df and len(flow_df):
            delta = flow_df["delta"].astype(float).tail(24)
            gross = float(delta.abs().sum())
            flow_score = _clip(float(delta.sum()) / gross * 2.0) if gross > 0 else 0.0
        if {"timestamp", "oi_btc"}.issubset(flow_df.columns):
            oi = flow_df["oi_btc"].astype(float).dropna()
            n = max(2, min(24, len(oi) // 2))
            if len(oi) >= n + 1 and float(oi.iloc[-1 - n]) > 0:
                oi_change = float(oi.iloc[-1] / oi.iloc[-1 - n] - 1.0)
                oi_score = _clip(math.copysign(1.0, momentum_return) * math.tanh(oi_change * 100 / 3.0))
        if "funding_rate" in flow_df:
            rates = flow_df["funding_rate"].astype(float).dropna()
            if len(rates):
                rate = float(rates.iloc[-1])
                funding_score = _clip(-math.tanh((rate - 0.0001) / 0.0003))

    skew_score = _clip(-float(iv_skew) / 10.0) if iv_skew is not None else 0.0
    gamma_score = 0.0
    zero_gamma = (gamma or {}).get("zero_gamma_level")
    if zero_gamma is not None and float(zero_gamma) > 0:
        gamma_side = math.tanh(math.log(price / float(zero_gamma)) / 0.02)
        gamma_score = _clip(gamma_side * (
            1.0 if (gamma or {}).get("regime") == "negative" else 0.5))
    liquidation_score = 0.0
    if flow_df is not None and {"long_liq_usd", "short_liq_usd"}.issubset(flow_df.columns):
        long_liq = float(flow_df["long_liq_usd"].astype(float).tail(24).sum())
        short_liq = float(flow_df["short_liq_usd"].astype(float).tail(24).sum())
        total_liq = long_liq + short_liq
        if total_liq > 0:
            liquidation_score = _clip((short_liq - long_liq) / total_liq)
    structure_score = 0.0
    lookback = min(20, max(5, len(closes) // 4))
    if len(closes) > lookback and np.all(closes[-lookback - 1:] > 0):
        structure_return = math.log(price / float(closes[-lookback - 1]))
        structure_sigma = (float(np.std(returns[-lookback:], ddof=1))
                           if len(returns) >= 2 else 0.0)
        structure_scale = max(2.0 * structure_sigma, 0.002)
        structure_score = _clip(math.tanh(structure_return / structure_scale))
    raw = {
        "Momentum": (momentum, "multi-bar log-return momentum"),
        "Value Area": (value_score, "position relative to POC and value area"),
        "Taker Delta": (flow_score, "24-bar taker buy/sell imbalance"),
        "Open Interest": (oi_score, "OI change aligned or opposed to price move"),
        "Funding": (funding_score, "funding stretched against the crowd"),
        "IV Skew": (skew_score, "positive put skew reads downside fear"),
        "Dealer Gamma": (gamma_score, "spot position relative to zero gamma"),
        "Liquidation Pressure": (liquidation_score, "short versus long liquidation imbalance"),
        "Price Structure": (structure_score, "multi-session close-to-close structure"),
    }
    adjusted = {
        name: FACTOR_WEIGHTS[name] * float((weight_multipliers or {}).get(name, 1.0))
        for name in raw
    }
    total_weight = sum(adjusted.values()) or 1.0
    return {
        name: {
            "score": round(score, 3),
            "weight": round(adjusted[name] / total_weight, 4),
            "weight_multiplier": round(float((weight_multipliers or {}).get(name, 1.0)), 4),
            "contribution": round(score * adjusted[name] / total_weight, 3),
            "note": note,
        }
        for name, (score, note) in raw.items()
    }


def _regime(iv_ann: float | None, rv_ann: float | None, skew: float | None) -> str:
    if iv_ann is not None and rv_ann is not None:
        spread = iv_ann - rv_ann
        if spread >= 0.10:
            return "IV CRUSH / OVERPRICED"
        if rv_ann >= 0.50:
            return "VOL EXPANSION"
        if rv_ann <= 0.25:
            return "COMPRESSED"
    if iv_ann is not None and skew is not None and iv_ann <= 0.25:
        return "COMPRESSED"
    return "NORMAL"


def _daily_simulation(plan: dict, daily_plan: dict | None,
                      higher_tf_context: dict[str, dict] | None = None) -> dict:
    origin = float(daily_plan["origin"]) if daily_plan else float(plan.get("origin") or 0)
    ph = (daily_plan or {}).get("projected_high") or {}
    pl = (daily_plan or {}).get("projected_low") or {}
    hi = float(ph.get("price") or origin)
    lo = float(pl.get("price") or origin)
    range68 = (daily_plan or {}).get("range_68") or [origin, origin]
    inv = (daily_plan or {}).get("invalidation") or {}
    steps = (daily_plan or {}).get("hours") or []
    return {
        "available": True,
        "horizon": "1d",
        "horizon_label": "1-Day (24h)",
        "delegated": True,
        "daily_plan": json_safe_copy(daily_plan or {}),
        "origin": origin,
        "projected_high": {"price": hi, "t_ms": int(ph.get("t_ms") or ((daily_plan or {}).get("end_ms") or 0))},
        "projected_low": {"price": lo, "t_ms": int(pl.get("t_ms") or ((daily_plan or {}).get("end_ms") or 0))},
        "range_68": [float(range68[0]), float(range68[1])],
        "range_95": [float(range68[0] - (float(range68[1]) - float(range68[0]))),
                     float(range68[1] + (float(range68[1]) - float(range68[0])))],
        "invalidation": inv,
        "trajectory": [float(h["median"]) for h in steps],
        "band68_low": [float(h["band_low"]) for h in steps],
        "band68_high": [float(h["band_high"]) for h in steps],
        "band95_low": [float(h["band_low"] - (h["band_high"] - h["band_low"])) for h in steps],
        "band95_high": [float(h["band_high"] + (h["band_high"] - h["band_low"])) for h in steps],
        "timestamps": [int(h["t_ms"]) for h in steps],
        "level_odds": [
            {"label": lv["label"], "price": float(lv["price"]), "side": lv["side"],
             "distance_pct": round((float(lv["price"]) / origin - 1.0) * 100.0, 3),
             "p_touch": float(lv["p_touch"])}
            for lv in (daily_plan or {}).get("levels") or []
        ],
        "liquidation_zones": json_safe_copy((daily_plan or {}).get("liquidation_zones") or []),
        "factor_attribution": {
            "net_score": float((daily_plan or {}).get("score") or 0.0),
            "regime": str((daily_plan or {}).get("regime") or "neutral").upper(),
            "weights": FACTOR_WEIGHTS,
            "factors": {},
        },
    }


def enrich_daily_plan(daily_plan: dict | None, sim: dict | None = None) -> dict:
    plan = json_safe_copy(daily_plan or {})
    if sim is not None:
        plan["quantitative"] = json_safe_copy(sim)
    return plan


def volatility_schedule(horizon: str, m, sim: dict, now_ms: int) -> dict:
    """Plain-English volatility schedule; no raw volatility indices or formulas."""
    spec = HORIZONS[horizon]
    df = _frame(m, horizon)
    tier = sim.get("volatility_tier") or _plain_volatility_tier(
        _blended_annual_vol(sim, horizon))
    schedule: list[dict] = []
    if horizon in ("1w", "1M"):
        names = ([f"Week {i + 1}" for i in range(len(sim.get("step_sigmas") or []))]
                 if horizon == "1M" else
                 ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        historical: dict[int, list[float]] = {}
        frames = getattr(getattr(m, "spot", None), "frames", None) or {}
        source = frames.get("1d")
        if source is not None and len(source) >= 2:
            closes = source["close"].astype(float).to_numpy()
            ts = source["timestamp"].astype("int64").to_numpy()
            r = np.diff(np.log(closes))
            count = min(60, len(r))
            for value, stamp in zip(r[-count:], ts[1:][-count:]):
                key = (datetime.fromtimestamp(int(stamp) / 1000, timezone.utc).weekday()
                       if horizon == "1w" else
                       max(0, min(4, (datetime.fromtimestamp(
                           int(stamp) / 1000, timezone.utc).day - 1) // 7)))
                historical.setdefault(key, []).append(abs(float(value)))
        all_vals = [x for values in historical.values() for x in values]
        overall = float(np.mean(all_vals)) if all_vals else 1.0
        step_sigmas = sim.get("step_sigmas") or []
        step_times = sim.get("step_timestamps") or []
        for index, name in enumerate(names):
            sigma = float(step_sigmas[index]) if index < len(step_sigmas) else 0.0
            scaled = sigma * math.sqrt((365 * DAY_MS) / spec.projected_candle_ms)
            historic_key = index if horizon == "1M" else index
            vals = historical.get(historic_key) or []
            if vals:
                scaled *= float(np.mean(vals)) / max(overall, 1e-9)
            blended_ann = _blended_annual_vol(sim, horizon)
            if sigma <= 0 and blended_ann is not None:
                scaled = blended_ann
            label = _plain_volatility_tier(scaled)
            start = int(step_times[index]) if index < len(step_times) else now_ms + index * spec.projected_candle_ms
            end = start + spec.projected_candle_ms
            events = _macro_events_in_window(m, start, end)
            reason = "historical volatility and current forecast"
            if events:
                label = _raise_volatility_tier(label)
                reason = "high-impact macro event in this window"
            schedule.append({"day": name, "label": label, "reason": reason,
                             "text": f"{name} — {label} ({reason})"})
        return {"kind": "week", "schedule": schedule,
                "plain": [f"{x['day']} — {x['label']}" for x in schedule],
                "prime_window": None, "pivot_window": None}

    hi = sim.get("projected_high") or {}
    lo = sim.get("projected_low") or {}
    turns = [int(value) for value in (hi.get("t_ms"), lo.get("t_ms")) if value is not None]
    pivot_t = int(np.median(turns)) if turns else int(now_ms)
    pivot_hour = pivot_t - pivot_t % HOUR_MS
    source = df
    prime_start = ((now_ms + HOUR_MS - 1) // HOUR_MS) * HOUR_MS
    window_hours = 4 if horizon == "4h" else 24
    prime_candidates = [prime_start + i * HOUR_MS for i in range(window_hours)]
    prime_t = prime_candidates[0] if prime_candidates else now_ms
    hour_rms: dict[tuple[int, int], list[float]] = {}
    if source is not None and len(source) >= 48:
        closes = source["close"].astype(float).to_numpy()
        ts = source["timestamp"].astype("int64").to_numpy()
        r = np.diff(np.log(closes))
        keep = ts[1:]
        lookback = max(1, 60 * DAY_MS // spec.bar_ms)
        count = min(lookback, len(r))
        for value, stamp in zip(r[-count:], keep[-count:]):
            dt = datetime.fromtimestamp(int(stamp) / 1000, timezone.utc)
            hour_rms.setdefault((dt.weekday(), dt.hour), []).append(float(value) ** 2)
    if prime_candidates and hour_rms:
        def historical_rms(stamp: int) -> float:
            dt = datetime.fromtimestamp(stamp / 1000, timezone.utc)
            values = hour_rms.get((dt.weekday(), dt.hour))
            if values is None:
                values = [value for (weekday, hour), group in hour_rms.items()
                          if hour == dt.hour for value in group]
            return float(np.mean(values)) if values else 0.0

        prime_t = max(
            prime_candidates,
            key=historical_rms)

    schedule_end = now_ms + window_hours * HOUR_MS
    prime_events = _macro_events_in_window(m, now_ms, schedule_end)
    if prime_events:
        prime_t = int(prime_events[0].get("time_ms") or prime_t)

    def utc_pkt(ms: int) -> dict:
        pkt = datetime.fromtimestamp(ms / 1000 + 5 * 60 * 60, timezone.utc)
        return {
            "pkt": pkt.strftime("%H:%M"),
            "text": f"{pkt.strftime('%H:%M')} PKT",
            "ms": int(ms),
        }
    return {
        "kind": "prime",
        "schedule": [],
        "plain": [],
        "prime_window": utc_pkt(prime_t),
        "pivot_window": utc_pkt(pivot_hour),
        "volatility": tier,
    }


def _raise_volatility_tier(tier: str) -> str:
    tiers = ("Low", "Moderate", "High", "Very High")
    try:
        return tiers[min(tiers.index(tier) + 1, len(tiers) - 1)]
    except ValueError:
        return "Moderate"


def _pkt_time(ms: int, include_date: bool = False) -> str:
    pkt = datetime.fromtimestamp(ms / 1000 + 5 * 60 * 60, timezone.utc)
    if include_date:
        return f"{pkt:%a %d · %H:%M} PKT"
    return f"{pkt:%H:%M} PKT"


def _market_structure(origin: float, close: float, range68: list[float] | tuple[float, float]) -> str:
    sigma_width = max(0.0, float(range68[1]) - float(range68[0]))
    drift = close - origin
    if abs(drift) <= sigma_width / 2:
        return "CHOPPY / RANGE-BOUND"
    return "TRENDING (BULLISH)" if drift > 0 else "TRENDING (BEARISH)"


def _path_sequence(projected_high: dict, projected_low: dict, close: float,
                   horizon: str = "4h", velocity_side: str | None = None) -> dict:
    high = {"name": "projected_high", **projected_high}
    low = {"name": "projected_low", **projected_low}
    first, second = sorted((high, low), key=lambda target: int(target["t_ms"]))
    include_date = horizon in ("1w", "1M")
    first["time_pkt"] = _pkt_time(int(first["t_ms"]), include_date)
    second["time_pkt"] = _pkt_time(int(second["t_ms"]), include_date)
    sequence_text = (
        f"First {'rallies' if first['name'] == 'projected_high' else 'dips'} to "
        f"${float(first['price']):,.0f} at {first['time_pkt']}, then "
        f"{'reverses down' if second['name'] == 'projected_low' else 'reverses up'} toward "
        f"${float(second['price']):,.0f} by {second['time_pkt']}."
    )
    return {
        "first_target": first,
        "second_target": {**second, "final_close": round(float(close), 2)},
        "final_close": round(float(close), 2),
        "sequence_text": sequence_text,
    }


def _precommit_scenarios(sim: dict) -> None:
    high = sim.get("projected_high") or {}
    low = sim.get("projected_low") or {}
    close = (sim.get("projected_close") or {}).get("price")
    if high.get("price") is None or low.get("price") is None or close is None:
        return
    regime = str(sim.get("directional_regime") or "neutral").lower()
    side = str(sim.get("primary_target_side") or sim.get("velocity_side") or "").upper()
    direction = ("BULLISH" if side == "UP" else "BEARISH" if side == "DOWN" else
                 "BULLISH" if regime == "bullish" else
                 "BEARISH" if regime == "bearish" else "RANGE")
    invalidation_a = dict(sim.get("invalidation") or {})
    a_sequence = sim.get("path_sequence") or _path_sequence(
        high, low, float(close), str(sim.get("horizon") or "4h"), side)
    if direction == "BULLISH":
        b_direction, b_target, b_invalidation = "BEARISH", dict(low), {
            "above": round(float(sim.get("origin") or close), 2)}
        if invalidation_a.get("below") is not None:
            b_target["price"] = round(min(
                float(low["price"]),
                float(invalidation_a["below"]) - 0.25 * (
                    float(high["price"]) - float(low["price"]))), 2)
    else:
        b_direction, b_target, b_invalidation = "BULLISH", dict(high), {
            "below": round(float(sim.get("origin") or close), 2)}
        if invalidation_a.get("above") is not None:
            b_target["price"] = round(max(
                float(high["price"]),
                float(invalidation_a["above"]) + 0.25 * (
                    float(high["price"]) - float(low["price"]))), 2)
    origin = float(sim.get("origin") or close)
    b_close = round(0.80 * float(b_target["price"]) + 0.20 * origin, 2)
    scenario_a = {
        "direction": direction,
        "sigma_band": str(sim.get("active_sigma_band") or "1σ"),
        "exact_target_price": float(sim.get("exact_target_price") or close),
        "exact_target_time_pkt": str(sim.get("exact_target_time_pkt") or "—"),
        "expected_close": round(float(close), 2),
        "invalidation": invalidation_a,
        "invalidation_a": invalidation_a,
    }
    if str(sim.get("horizon") or "") not in ("4h", "1d", "1w"):
        scenario_a["first_target"] = dict(a_sequence.get("first_target") or {})
        scenario_a["second_target"] = dict(a_sequence.get("second_target") or {})
    scenario_b = {
        "direction": b_direction,
        "trigger": {"condition": "invalidation_a breached",
                    "levels": invalidation_a},
        "target": dict(b_target),
        "expected_close": b_close,
        "invalidation_b": b_invalidation,
    }
    sim["scenario_a"] = scenario_a
    sim["scenario_b_plan"] = scenario_b
    sim["scenario_b_target"] = dict(b_target)
    sim["scenario_b_close"] = b_close
    sim["invalidation_a"] = invalidation_a
    sim["invalidation_b"] = b_invalidation


def _trade_zones(projected_high: dict, projected_low: dict, invalidation: dict,
                 range_width: float) -> dict:
    half_width = max(float(range_width) * 0.08, float(projected_high["price"]) * 0.0005)
    short_low = round(float(projected_high["price"]) - half_width, 2)
    short_high = round(float(projected_high["price"]) + half_width, 2)
    long_low = round(float(projected_low["price"]) - half_width, 2)
    long_high = round(float(projected_low["price"]) + half_width, 2)
    short_invalidation = invalidation.get("above", short_high)
    long_invalidation = invalidation.get("below", long_low)
    return {
        "short_zone": {
            "low": short_low, "high": short_high,
            "directive": f"Look for Short rejection if price sweeps into ${short_low:,.0f}–${short_high:,.0f} and stalls.",
        },
        "long_zone": {
            "low": long_low, "high": long_high, "invalidation": round(float(long_invalidation), 2),
            "directive": f"Look for Long reversal if price sweeps into ${long_low:,.0f}–${long_high:,.0f} "
                         f"and holds above ${float(long_invalidation):,.0f}.",
        },
    }


def _sync_reversal_zones(sim: dict) -> None:
    high = sim.get("projected_high") or {}
    low = sim.get("projected_low") or {}
    if high.get("price") is None or low.get("price") is None:
        return
    close = float((sim.get("projected_close") or {}).get(
        "price", (float(high["price"]) + float(low["price"])) / 2.0))
    range_width = max(
        0.0, float(high["price"]) - float(low["price"]),
        abs(float(high["price"]) - close), abs(float(low["price"]) - close))
    zones = _trade_zones(high, low, sim.get("invalidation") or {}, range_width)
    sim["reversal_zones"] = json_safe_copy(zones)
    sim["trade_zones"] = zones


def _weekly_velocity_blocks(sim: dict, now_ms: int) -> list[dict]:
    candles = sim.get("projected_candles") or []
    if len(candles) != 7:
        return []
    variances = [max(float(candle.get("step_sigma") or 0.0) ** 2, 1e-12)
                 for candle in candles]
    total_variance = sum(variances)
    weights = [variance / total_variance for variance in variances]
    origin = float(sim.get("origin") or 0.0)
    prior_close = origin
    cumulative_weight = 0.0
    weekly_close = float((sim.get("projected_close") or {}).get("price") or origin)
    monthly_structure = float(sim.get("monthly_structure_drift") or 0.0)
    structure_signal = math.tanh(2.0 * (
        0.6 * float(sim.get("net_drift") or 0.0) + 0.4 * monthly_structure))
    expansion = max(float(sim.get("velocity_expansion_factor") or 1.0), 0.0)
    displacement = (weekly_close - origin) + (
        origin * math.sqrt(total_variance) * (expansion - 1.0) * structure_signal)
    half_width = max(origin * math.sqrt(total_variance), 0.01)
    midpoint = (origin + weekly_close) / 2.0
    exact_level = midpoint + half_width * math.tanh(
        (origin + displacement - midpoint) / half_width)
    blocks = []
    week_open, _ = window_bounds("1w", now_ms)
    day_open, _ = window_bounds("1d", now_ms)
    active_index = max(0, min(6, (day_open - week_open) // DAY_MS))
    day_names = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    for index, (day_name, weight, variance) in enumerate(zip(day_names, weights, variances)):
        cumulative_weight += weight
        target = origin + (exact_level - origin) * cumulative_weight
        sigma = origin * math.sqrt(variance)
        blocks.append({
            "day": day_name,
            "day_index": index,
            "window_open_ms": week_open + index * DAY_MS,
            "window_close_ms": week_open + (index + 1) * DAY_MS,
            "variance_weight": weight,
            "exact_level": round(exact_level if index == 6 else target, 2),
            "block_range": [round(max(0.0, min(prior_close, target) - sigma), 2),
                            round(max(prior_close, target) + sigma, 2)],
            "status": ("COMPLETE" if index < active_index else
                       "ACTIVE" if index == active_index else "UPCOMING"),
        })
        prior_close = target
    sim["weekly_variance_budget"] = total_variance
    sim["weekly_displacement_budget"] = exact_level - origin
    sim["weekly_structure_signal"] = structure_signal
    sim["exact_level"] = round(exact_level, 2)
    sim["exact_target_time_ms"] = week_open + WEEK_MS
    pkt_close = datetime.fromtimestamp(
        (week_open + WEEK_MS) / 1000 + 5 * 60 * 60, timezone.utc)
    sim["exact_target_time_pkt"] = f"{pkt_close:%Y-%m-%d %H:%M} PKT"
    sim["weekly_invalidation"] = json_safe_copy(sim.get("invalidation") or {})
    sim["daily_velocity_blocks"] = blocks
    return blocks


def _structural_zones(m, horizon: str, spot: float, range_width: float) -> dict:
    timeframe = "1d" if horizon in ("4h", "1d") else horizon
    frames = getattr(getattr(m, "spot", None), "frames", None) or {}
    frame = frames.get(timeframe)
    if frame is None or frame.empty or not {"high", "low"}.issubset(frame.columns):
        return {}
    window = frame.tail(30 if timeframe == "1d" else 12)
    highs = window["high"].astype(float).to_numpy()
    lows = window["low"].astype(float).to_numpy()
    supports = lows[np.isfinite(lows) & (lows <= spot)]
    resistances = highs[np.isfinite(highs) & (highs >= spot)]
    half_width = max(float(range_width) * 0.04, spot * 0.001)
    zones = {"timeframe": timeframe}
    if len(supports):
        level = float(supports.max())
        zones["support"] = {"low": round(max(0.0, level - half_width), 2),
                            "high": round(level + half_width, 2)}
    if len(resistances):
        level = float(resistances.min())
        zones["resistance"] = {"low": round(max(0.0, level - half_width), 2),
                               "high": round(level + half_width, 2)}
    return zones


def _candle_formation(open_price: float, high: float, low: float, close: float) -> str:
    body = abs(close - open_price)
    total = max(high - low, 0.01)
    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low
    if close >= open_price and lower_wick > max(body * 1.5, total * 0.25):
        return "Hammer Reversal"
    if close < open_price and upper_wick > max(body * 1.5, total * 0.25):
        return "Shooting Star"
    if body / total >= 0.75:
        return ("Bullish" if close > open_price else "Bearish") + " Marubozu / Expansion"
    return ("Bullish Expansion" if close > open_price else
            "Bearish Rejection / Sweep")


def _three_line_directive(sim: dict) -> list[str]:
    sequence = sim.get("path_sequence") or {}
    first = sequence.get("first_target") or {}
    second = sequence.get("second_target") or {}
    horizon = str(sim.get("horizon") or "4h")
    side = str(sim.get("primary_target_side") or sim.get("velocity_side") or
               ("UP" if str(sim.get("directional_regime") or "").lower() == "bullish" else "DOWN"))
    bullish = side == "UP"
    regime = str(sim.get("directional_regime") or "neutral").lower()
    direction = "RANGE" if regime not in ("bullish", "bearish") else (
        "BULLISH" if bullish else "BEARISH")
    band = str(sim.get("active_sigma_band") or "1σ")
    target = sim.get("primary_target") or {}
    secondary = sim.get("secondary_target") or {}
    primary_price = target.get("price", first.get("price"))
    primary_time = target.get("t_ms", first.get("t_ms"))
    secondary_price = secondary.get("price", second.get("price"))
    secondary_time = secondary.get("t_ms", second.get("t_ms"))
    include_date = horizon in ("1w", "1M")

    def directive_time(timestamp_ms: int | None) -> str:
        if timestamp_ms is None:
            return "—"
        if not include_date:
            return _pkt_time(int(timestamp_ms))
        pkt = datetime.fromtimestamp(int(timestamp_ms) / 1000 + 5 * 60 * 60, timezone.utc)
        return f"{pkt:%Y-%m-%d %H:%M} PKT"

    first_time = directive_time(int(primary_time)) if primary_time else "—"
    second_time = directive_time(int(secondary_time)) if secondary_time else "—"
    exact_price = sim.get("exact_target_price")
    exact_time = str(sim.get("exact_target_time_pkt") or "—")
    elasticity = max(float(sim.get("velocity_elasticity") or 0.65), 1e-6)
    expansion_weight = max(0.0, min(
        1.0, (float(sim.get("velocity_expansion_factor") or 1.0) - 1.0) / elasticity))
    sigma2 = float(sim.get("sigma2_up" if bullish else "sigma2_dn")
                   or sim.get("origin") or 0.0)
    sigma3 = float(sim.get("sigma3_up" if bullish else "sigma3_dn")
                   or sigma2)
    trigger_price = sigma2 + expansion_weight * (sigma3 - sigma2)
    trigger_band = f"{2.0 + expansion_weight:.2f}σ"
    invalidation = sim.get("invalidation") or {}
    invalidation_price = invalidation.get("below" if bullish else "above")
    if invalidation_price is None:
        invalidation_price = sim.get("sigma1_dn" if bullish else "sigma1_up", sim.get("origin"))
    velocity = float(sim.get("velocity_ratio") or 0.0)
    velocity_label = (
        f"Continuous tail expansion Eᵥ={float(sim.get('velocity_expansion_factor') or 1.0):.2f}x")
    higher_bias = str(sim.get("higher_timeframe_bias") or "unavailable").upper()
    alignment = str(sim.get("higher_tf_alignment") or "unavailable")
    money = lambda value: f"${float(value):,.0f}" if value is not None else "—"
    close = (sim.get("projected_close") or {}).get("price")
    if close is None:
        close = sequence.get("final_close", sim.get("origin"))
    refresh_ms = sim.get("window_close_ms")
    refresh = directive_time(int(refresh_ms)) if refresh_ms else "— PKT"
    invalidation_side = "below" if bullish else "above"
    primary_line = (
        f"1. Primary Call: {direction} ±{band}; one locked exact destination "
        f"{money(exact_price)} at {exact_time}; expected close {money(close)}. "
        f"HTF bias: {higher_bias} ({alignment})."
        if horizon in ("4h", "1d", "1w") and exact_price is not None else
        f"1. Primary Call: {direction} ±{band}; first touch {money(primary_price)} around "
        f"{first_time}; second rotation {money(secondary_price)} by {second_time}; "
        f"expected close {money(close)}. HTF bias: {higher_bias} ({alignment}).")
    return [
        primary_line,
        f"2. Velocity & Sigma Escalation: {velocity:.2f}x normal — {velocity_label}; "
        f"{money(trigger_price)} triggers continuation into ±{trigger_band}.",
        f"3. Hard Invalidation & Refresh Anchor: thesis fails {invalidation_side} "
        f"{money(invalidation_price)}; anchor refreshes at {refresh}.",
    ]


def three_line_directive(sim: dict) -> list[str]:
    """Return the committed velocity-led primary call and its escalation levels."""
    return _three_line_directive(sim)


def _anchor_projected_candle_times(horizon: str, candles: list[dict],
                                  now_ms: int) -> list[int]:
    start, end = window_bounds(horizon, now_ms)
    interval = HORIZONS[horizon].projected_candle_ms
    return [min(start + (index if horizon == "1d" else index + 1) * interval, end)
            for index in range(len(candles))]


def _sync_targets_from_candles(sim: dict) -> None:
    candles = sim.get("projected_candles") or []
    if not candles:
        return
    horizon = str(sim.get("horizon") or "4h")
    high_candle = max(candles, key=lambda candle: float(candle.get("high") or 0.0))
    low_candle = min(candles, key=lambda candle: float(candle.get("low") or 0.0))
    high_ms = int(high_candle.get("end_ms") or high_candle.get("timestamp_ms") or 0)
    low_ms = int(low_candle.get("end_ms") or low_candle.get("timestamp_ms") or 0)
    sim["projected_high"] = {"price": round(float(high_candle["high"]), 2), "t_ms": high_ms}
    sim["projected_low"] = {"price": round(float(low_candle["low"]), 2), "t_ms": low_ms}
    sim["step_breakdown"] = _step_breakdown(
        horizon, candles, sim.get("volatility_schedule") or {})


def _sync_horizon_outputs(sim: dict) -> None:
    candles = sim.get("projected_candles") or []
    if not candles:
        return
    high_candle = max(candles, key=lambda candle: float(candle["high"]))
    low_candle = min(candles, key=lambda candle: float(candle["low"]))
    close_candle = candles[-1]
    close = round(float(close_candle["close"]), 2)
    sim["projected_high"] = {
        "price": round(float(high_candle["high"]), 2),
        "t_ms": int(high_candle.get("end_ms") or high_candle.get("timestamp_ms") or 0),
    }
    sim["projected_low"] = {
        "price": round(float(low_candle["low"]), 2),
        "t_ms": int(low_candle.get("end_ms") or low_candle.get("timestamp_ms") or 0),
    }
    close_ms = int(close_candle.get("end_ms") or close_candle.get("timestamp_ms") or 0)
    sim["projected_close"] = {"price": close, "t_ms": close_ms}
    sim["exact_target_price"] = close
    sim["expected_close"] = close
    sim["exact_target_time_ms"] = close_ms
    sim["exact_target_time_pkt"] = _pkt_time(
        close_ms, str(sim.get("horizon") or "") == "1w")
    origin = float(sim.get("origin") or close)
    sigmas = [float(value) for value in (sim.get("sigma_per_bar") or [])]
    horizon_sigma_dollars = abs(origin) * math.sqrt(sum(value * value for value in sigmas))
    if close < origin:
        sim["directional_regime"] = "bearish"
        sim["primary_target_side"] = "DOWN"
        sim["invalidation"] = {"above": round(origin + 1.5 * horizon_sigma_dollars, 2)}
    elif close > origin:
        sim["directional_regime"] = "bullish"
        sim["primary_target_side"] = "UP"
        sim["invalidation"] = {"below": round(origin - 1.5 * horizon_sigma_dollars, 2)}
    else:
        sim["directional_regime"] = "neutral"
        sim["primary_target_side"] = "NEUTRAL"
        sim["invalidation"] = {}
    sim["step_breakdown"] = _step_breakdown(
        str(sim.get("horizon") or "4h"), candles, sim.get("volatility_schedule") or {})


def _sync_session_windows(sim: dict) -> None:
    if str(sim.get("horizon") or "") != "1d":
        return
    candles = sim.get("projected_candles") or []
    day_open = int(sim.get("window_open_ms") or 0)
    if not candles or not day_open:
        sim["session_windows"] = []
        return
    now_ms = int(sim.get("live_projection_now_ms") or sim.get("created_ms") or day_open)
    specs = (
        ("05:00–09:00 PKT", 0, 4 * HOUR_MS),
        ("09:00–18:00 PKT", 4 * HOUR_MS, 13 * HOUR_MS),
        ("18:00–21:00 PKT", 13 * HOUR_MS, 16 * HOUR_MS),
        ("21:00–01:00 PKT", 16 * HOUR_MS, 20 * HOUR_MS),
    )
    invalidation = json_safe_copy(sim.get("invalidation") or {})
    windows = []
    for label, start_offset, end_offset in specs:
        start_ms = day_open + start_offset
        end_ms = day_open + end_offset
        overlapping = [
            candle for candle in candles
            if int(candle.get("timestamp_ms") or 0) < end_ms
            and int(candle.get("end_ms") or 0) > start_ms
        ]
        if not overlapping:
            continue
        high_candle = max(overlapping, key=lambda candle: float(candle.get("high") or 0.0))
        low_candle = min(overlapping, key=lambda candle: float(candle.get("low") or 0.0))
        high_time = _clip(
            float(high_candle.get("end_ms") or start_ms), start_ms, end_ms)
        low_time = _clip(
            float(low_candle.get("end_ms") or start_ms), start_ms, end_ms)
        windows.append({
            "label": label,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "status": ("ACTIVE" if start_ms <= now_ms < end_ms
                       else "PENDING" if now_ms < start_ms else "COMPLETE"),
            "projected_high": {
                "price": round(float(high_candle["high"]), 2),
                "t_ms": int(high_time),
            },
            "projected_low": {
                "price": round(float(low_candle["low"]), 2),
                "t_ms": int(low_time),
            },
            "invalidation": json_safe_copy(invalidation),
            "target_timestamps": {"high": int(high_time), "low": int(low_time)},
        })
    sim["session_windows"] = windows


def _reconcile_horizon_bundle(bundle: dict[str, dict], now_ms: int,
                              newly_built: set[str] | None = None) -> None:
    for sim in bundle.values():
        if sim.get("available"):
            _sync_horizon_outputs(sim)
            close = float((sim.get("projected_close") or {}).get(
                "price", sim.get("origin") or 0.0))
            sim["path_sequence"] = _path_sequence(
                sim.get("projected_high") or {}, sim.get("projected_low") or {},
                close, str(sim.get("horizon") or "4h"),
                sim.get("primary_target_side") or sim.get("velocity_side"))
            sim["primary_target"] = dict(sim["path_sequence"]["first_target"])
            sim["secondary_target"] = dict(sim["path_sequence"]["second_target"])
            if str(sim.get("horizon") or "") in (newly_built or set()):
                _precommit_scenarios(sim)
            _sync_reversal_zones(sim)
            sim["three_line_directive"] = _three_line_directive(sim)


def _step_breakdown(horizon: str, candles: list[dict], schedule: dict) -> list[dict]:
    if horizon == "4h":
        labels = [f"H{i + 1}" for i in range(len(candles))]
    elif horizon == "1d":
        labels = [f"{hour:02d}–{(hour + 4) % 24:02d}" for hour in range(0, 24, 4)]
    elif horizon == "1w":
        labels = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    else:
        labels = [f"Week {i + 1}" for i in range(len(candles))]
    rows = []
    scheduled = schedule.get("schedule") or []
    for index, candle in enumerate(candles):
        direction = "Bullish" if candle.get("close", 0) >= candle.get("open", 0) else "Bearish"
        step = labels[index] if index < len(labels) else f"Step {index + 1}"
        if horizon == "4h":
            step = f"{step} · {candle.get('time_pkt', '')}"
        elif horizon == "1d":
            start = datetime.fromtimestamp(int(candle.get("timestamp_ms") or 0) / 1000
                                            + 5 * 60 * 60, timezone.utc)
            end = start + timedelta(hours=4)
            step = f"{start:%H:%M}–{end:%H:%M} PKT"
        elif horizon in ("1w", "1M"):
            step = f"{step} · {candle.get('time_pkt', '')}"
        end_ms = int(candle.get("end_ms") or (
            int(candle.get("timestamp_ms") or 0)
            + (HORIZONS[horizon].projected_candle_ms if horizon == "1d" else 0)))
        target_time = _pkt_time(end_ms, horizon in ("1w", "1M")) if end_ms else None
        step_sigma = max(float(candle.get("step_sigma") or 0.0), 1e-9)
        baseline_sigma = max(float(candle.get("baseline_sigma") or step_sigma), 1e-9)
        sigma_ratio = step_sigma / baseline_sigma
        tier_score = 1.5 + 1.5 * math.tanh(math.log(max(sigma_ratio, 1e-6)))
        row = {"step": step,
               "high": candle.get("high"), "low": candle.get("low"),
               "close": candle.get("close"), "direction": direction,
               "candle_type": candle.get("formation") or direction,
               "time_pkt": candle.get("time_pkt"),
               "high_time_pkt": target_time, "low_time_pkt": target_time,
               "volatility": candle.get("vol_label") or "Moderate",
               "volatility_tier": tier_score,
               "step_sigma_ratio": sigma_ratio}
        if index < len(scheduled):
            row["volatility"] = scheduled[index].get("label", row["volatility"])
            row["reason"] = scheduled[index].get("reason", "")
        rows.append(row)
    return rows


def _higher_tf_alignment(horizon: str, net_score: float,
                         context: dict[str, dict] | None) -> tuple[str, float]:
    order = {"4h": ("1d", "1w", "1M"), "1d": ("1w", "1M"),
             "1w": ("1M",), "1M": ()}[horizon]
    available = [(name, context[name]) for name in order
                 if context and context.get(name, {}).get("available")]
    if not available:
        return ("Top timeframe; no higher-horizon alignment" if horizon == "1M"
                else "No higher-timeframe context"), 1.0
    own = "bullish" if net_score >= 0.20 else "bearish" if net_score <= -0.20 else "neutral"
    labels = []
    opposing = []
    for name, payload in available:
        direction = str(payload.get("directional_regime") or "neutral").lower()
        symbol = {"bullish": "Bullish", "bearish": "Bearish"}.get(direction, "Range")
        labels.append(f"{name.upper()} {symbol}")
        if direction in ("bullish", "bearish") and net_score:
            if (net_score > 0) != (direction == "bullish"):
                opposing.append((name, symbol))
    if own == "neutral":
        return "Higher-timeframe context: " + " & ".join(labels), 1.0
    if opposing and own in ("bullish", "bearish"):
        first_name, first_direction = opposing[0]
        text = f"Counter-trend {own} move inside {first_name.upper()} {first_direction}"
        return text, 0.85
    aligned = [payload for _, payload in available
               if str(payload.get("directional_regime") or "neutral").lower() == own
               and own in ("bullish", "bearish")]
    if aligned:
        return "Aligned with " + " & ".join(labels), 1.15
    return "Higher-timeframe context: " + " & ".join(labels), 1.0


def _live_forward_overlay(initial: dict, forward: dict, horizon: str,
                          now_ms: int, spot: float) -> dict:
    """Overlay a live remaining-window projection without changing the saved anchor."""
    opening, closing = window_bounds(horizon, now_ms)
    window_duration = max(closing - opening, 1)
    remaining_fraction = max(0.0, min(
        1.0, (closing - int(now_ms)) / window_duration))
    original = json_safe_copy(initial)
    anchor = forward.get("origin", original.get("origin"))
    if anchor is None:
        raise ValueError(f"{horizon} recalibration has no window-open origin")
    forward_origin = float(anchor)
    baseline = original.get("initial_audit_baseline") or {
        "origin": original.get("origin"),
        "window_open_ms": original.get("window_open_ms", opening),
        "window_close_ms": original.get("window_close_ms", closing),
        "projected_high": json_safe_copy(original.get("projected_high") or {}),
        "projected_low": json_safe_copy(original.get("projected_low") or {}),
        "projected_close": json_safe_copy(original.get("projected_close") or {}),
    }
    baseline["origin"] = round(forward_origin, 2)
    baseline["window_open_ms"] = opening
    original["origin"] = round(forward_origin, 2)
    original["initial_audit_baseline"] = baseline

    original_candles = original.get("projected_candles") or []
    if horizon == "4h":
        elapsed_steps = int(max(0, min(4, (int(now_ms) - opening) // HOUR_MS)))
        completed = json_safe_copy(original_candles[:elapsed_steps])
        for index, candle in enumerate(completed):
            end_ms = opening + (index + 1) * HOUR_MS
            candle["timestamp_ms"] = end_ms
            candle["end_ms"] = end_ms
            candle["time_pkt"] = _pkt_time(end_ms)
    elif horizon == "1d":
        step_ms = 4 * HOUR_MS
        elapsed_steps = int(max(
            0, min(len(original_candles), (int(now_ms) - opening) // step_ms)))
        completed = json_safe_copy(original_candles[:elapsed_steps])
        for index, candle in enumerate(completed):
            start_ms = opening + index * step_ms
            end_ms = min(start_ms + step_ms, closing)
            candle["timestamp_ms"] = start_ms
            candle["end_ms"] = end_ms
            candle["time_pkt"] = _pkt_time(start_ms)
    else:
        completed = [
            candle for candle in original_candles
            if int(candle.get("end_ms") or candle.get("timestamp_ms") or 0) <= now_ms
        ]
    forward_candles = forward.get("projected_candles") or []
    remaining_count = max(1, len(original_candles) - len(completed))
    completed_count = len(completed)
    distance_scale = math.sqrt(remaining_fraction)

    def transform(value: float) -> float:
        return spot + (float(value) - forward_origin) * distance_scale

    tail = []
    for index in range(remaining_count):
        source_index = completed_count + index if horizon in ("4h", "1d") else index
        source = (forward_candles[min(source_index, len(forward_candles) - 1)]
                  if forward_candles else {})
        if horizon == "4h":
            end_ms = opening + (completed_count + index + 1) * HOUR_MS
            start_ms = end_ms - HOUR_MS
        elif horizon == "1d":
            slot = original_candles[
                min(completed_count + index, len(original_candles) - 1)]
            start_ms = int(slot["timestamp_ms"])
            end_ms = int(slot.get("end_ms") or (start_ms + HORIZONS["1d"].projected_candle_ms))
        else:
            start_ms = int(now_ms + (closing - now_ms) * index / remaining_count)
            end_ms = int(now_ms + (closing - now_ms) * (index + 1) / remaining_count)
        if horizon == "4h" and index == 0 and completed:
            open_price = float(completed[-1].get("close") or spot)
        elif horizon == "1d" and index == 0:
            open_price = float(
                (original_candles[completed_count].get("open") if completed_count
                 < len(original_candles) else source.get("open")) or spot)
        elif horizon in ("4h", "1d") and index > 0:
            open_price = float(tail[-1]["close"])
        else:
            open_price = transform(source.get("open", forward_origin))
        close_price = transform(source.get("close", forward_origin))
        source_open = float(source.get("open") or forward_origin)
        high_price = max(
            transform(source.get("high", forward_origin)) + open_price - transform(source_open),
            open_price, close_price)
        low_price = min(
            transform(source.get("low", forward_origin)) + open_price - transform(source_open),
            open_price, close_price)
        if horizon == "1d" and index == 0:
            high_price = max(high_price, spot)
            low_price = min(low_price, spot)
        source_sigma = float(source.get("step_sigma") or 0.0)
        source_baseline_sigma = float(source.get("baseline_sigma") or source_sigma)
        tail.append({
            **json_safe_copy(source),
            "timestamp_ms": start_ms if horizon == "1d" else end_ms,
            "end_ms": end_ms,
            "open": round(open_price, 2),
            "high": round(high_price, 2),
            "low": round(low_price, 2),
            "close": round(close_price, 2),
            "step_sigma": source_sigma * distance_scale,
            "baseline_sigma": source_baseline_sigma * distance_scale,
            "bullish": close_price >= open_price,
            "time_pkt": _pkt_time(start_ms if horizon == "1d" else end_ms,
                                  horizon in ("1w", "1M")),
        })

    candles = completed + tail
    original_high = float(
        (baseline.get("projected_high") or {}).get("price")
        or (original.get("projected_high") or {}).get("price") or spot)
    original_low = float(
        (baseline.get("projected_low") or {}).get("price")
        or (original.get("projected_low") or {}).get("price") or spot)
    projected_high = max(
        [spot, original_high, *[float(candle["high"]) for candle in candles]])
    projected_low = min(
        [spot, original_low, *[float(candle["low"]) for candle in candles]])
    high_candle = max(candles, key=lambda candle: float(candle["high"]))
    low_candle = min(candles, key=lambda candle: float(candle["low"]))
    original_high_time = int(
        (baseline.get("projected_high") or {}).get("t_ms")
        or (original.get("projected_high") or {}).get("t_ms") or closing)
    original_low_time = int(
        (baseline.get("projected_low") or {}).get("t_ms")
        or (original.get("projected_low") or {}).get("t_ms") or closing)
    high_time = (original_high_time if original_high >=
                 max(float(candle["high"]) for candle in candles)
                 else int(high_candle.get("end_ms") or closing))
    low_time = (original_low_time if original_low <=
                min(float(candle["low"]) for candle in candles)
                else int(low_candle.get("end_ms") or closing))
    forward_close = float(
        (forward.get("projected_close") or {}).get("price") or spot)
    projected_close = spot + remaining_fraction * (forward_close - spot)
    projected_close = min(max(projected_close, projected_low), projected_high)
    for key in ("trajectory", "band68_low", "band68_high", "band95_low",
                "band95_high", "band997_low", "band997_high"):
        initial_values = list(original.get(key) or [])
        forward_values = list(forward.get(key) or [])
        if not initial_values or not forward_values:
            continue
        for index in range(completed_count, len(initial_values)):
            forward_index = min(index - completed_count, len(forward_values) - 1)
            initial_values[index] = round(transform(forward_values[forward_index]), 2)
        original[key] = initial_values
    for key in ("timestamps", "step_timestamps"):
        initial_times = list(original.get(key) or [])
        if initial_times:
            future_times = [int(candle.get("end_ms") or closing) for candle in tail]
            original[key] = initial_times[:completed_count] + future_times
    for key in ("range_68", "range_95", "range997"):
        initial_range = list(original.get(key) or [])
        forward_range = list(forward.get(key) or [])
        if len(initial_range) < 2 or len(forward_range) < 2:
            continue
        live_range = [transform(forward_range[0]), transform(forward_range[1])]
        original[key] = [
            round(min(float(initial_range[0]), *live_range, projected_low), 2),
            round(max(float(initial_range[1]), *live_range, projected_high), 2),
        ]

    original.update({
        "live_origin": round(spot, 2),
        "live_forward_projection": True,
        "live_projection_now_ms": int(now_ms),
        "remaining_time_fraction": remaining_fraction,
        "projected_candles": candles,
        "projected_high": {
            **(original.get("projected_high") or {}),
            "price": round(projected_high, 2),
            "t_ms": high_time,
        },
        "projected_low": {
            **(original.get("projected_low") or {}),
            "price": round(projected_low, 2),
            "t_ms": low_time,
        },
        "projected_close": {
            **(original.get("projected_close") or {}),
            "price": round(projected_close, 2),
            "t_ms": closing,
        },
    })
    for key in ("velocity_ratio", "velocity_side", "velocity_expansion_factor",
                "velocity_elasticity", "align_score", "effective_sigma_mult",
                "rho_live", "htf_clamp_weight", "sigma_per_bar", "step_sigmas",
                "step_timestamps", "volatility_schedule", "step_breakdown",
                "active_sigma_band", "primary_target_side", "primary_target_price",
                "net_drift", "directional_regime", "higher_timeframe_bias",
                "higher_tf_alignment", "momentum_persistence",
                "follow_through_discount", "z_follow_through",
                "drift_bias_adjustment", "sigma_calibration_multiplier",
                "invalidation"):
        if key in forward:
            original[key] = json_safe_copy(forward[key])
    if horizon in ("4h", "1d"):
        fixed_times = [int(candle.get("end_ms") or closing) for candle in candles]
        original["timestamps"] = fixed_times
        original["step_timestamps"] = fixed_times
    _sync_horizon_outputs(original)
    if horizon == "4h":
        _precommit_scenarios(original)
        projected_close = float(
            (original.get("projected_close") or {}).get("price") or spot)
    elif horizon == "1d":
        _sync_session_windows(original)
    original["range_68"] = list(original.get("range_68") or [projected_low, projected_high])
    original["range_95"] = list(original.get("range_95") or [projected_low, projected_high])
    original["range997"] = list(original.get("range997") or [projected_low, projected_high])
    original["sigma1_dn"], original["sigma1_up"] = original["range_68"]
    original["sigma2_dn"], original["sigma2_up"] = original["range_95"]
    original["sigma3_dn"], original["sigma3_up"] = original["range997"]
    original["primary_target_price"] = round(
        projected_high if str(original.get("primary_target_side") or "").upper() == "UP"
        else projected_low, 2)
    original["step_breakdown"] = _step_breakdown(
        horizon, candles, original.get("volatility_schedule") or {})
    original["path_sequence"] = _path_sequence(
        original["projected_high"], original["projected_low"], projected_close,
        horizon, original.get("primary_target_side") or original.get("velocity_side"))
    original["primary_target"] = dict(original["path_sequence"]["first_target"])
    original["secondary_target"] = dict(original["path_sequence"]["second_target"])
    original["three_line_directive"] = _three_line_directive(original)
    return original


def build_horizon_bundle(m, now_ms: int, daily_plan: dict | None = None,
                         existing_horizons: dict[str, dict] | None = None,
                         store=None) -> dict[str, dict]:
    """Build the four QF horizons in high-to-low order so lower views inherit higher-timeframe bias."""
    bundle: dict[str, dict] = {}
    newly_built: set[str] = set()
    for horizon in ("1M", "1w", "1d", "4h"):
        existing = (existing_horizons or {}).get(horizon)
        if (existing and existing.get("available")
                and not (horizon == "1d" and existing.get("delegated"))):
            bundle[horizon] = json_safe_copy(existing)
            continue
        context = {key: bundle[key] for key in ("1M", "1w", "1d") if key in bundle}
        sim = build_horizon(horizon, m, now_ms, daily_plan=daily_plan,
                            higher_tf_context=context, store=store)
        bundle[horizon] = sim
        newly_built.add(horizon)
    directions = {key: str(value.get("directional_regime") or "neutral").lower()
                  for key, value in bundle.items() if value.get("available")}
    arrows = {"bullish": "↑", "bearish": "↓", "neutral": "↔"}
    correlation = " · ".join(
        f"{key.upper()} {arrows.get(directions[key], '↔')}" if key in directions
        else f"{key.upper()} unavailable"
        for key in ("1M", "1w", "1d", "4h"))
    for sim in bundle.values():
        sim["cross_horizon_correlation"] = correlation
    for horizon, sim in bundle.items():
        higher = {name: bundle[name] for name in
                  {"4h": ("1d", "1w", "1M"), "1d": ("1w", "1M"),
                   "1w": ("1M",), "1M": ()}[horizon] if name in bundle}
        alignment, scale = _higher_tf_alignment(
            horizon, float(sim.get("net_drift") or 0.0), higher)
        sim["higher_tf_alignment"] = alignment
        sim["higher_tf_drift_scale"] = scale
        candles = sim.get("projected_candles") or []
        if candles:
            new_times = _anchor_projected_candle_times(horizon, candles, now_ms)
            interval = HORIZONS[horizon].projected_candle_ms
            _, window_end = window_bounds(horizon, now_ms)
            end_times = [min(time_ms + interval if horizon == "1d" else time_ms,
                             window_end) for time_ms in new_times]
            for key in ("timestamps", "step_timestamps"):
                old_stamps = sim.get(key) or []
                if old_stamps:
                    sim[key] = end_times[:len(old_stamps)]
            schedule = sim.get("volatility_schedule") or {}
            for key in ("prime_window", "pivot_window"):
                marker = schedule.get(key) or {}
                if marker.get("ms") is not None:
                    marker["pkt"] = datetime.fromtimestamp(
                        int(marker["ms"]) / 1000 + 5 * 60 * 60, timezone.utc).strftime("%H:%M")
                    marker["text"] = f"{marker['pkt']} PKT"
                marker.pop("utc", None)
            for index, candle in enumerate(candles):
                candle["timestamp_ms"] = new_times[index]
                candle["end_ms"] = (new_times[index] + interval
                                    if horizon == "1d" else new_times[index])
                candle["time_pkt"] = _pkt_time(
                    int(candle.get("timestamp_ms") or 0), horizon in ("1w", "1M"))
                candle.pop("time_utc_pkt", None)
            _sync_horizon_outputs(sim)
            previous = float(sim["projected_close"]["price"])
            sim["market_structure"] = _market_structure(
                float(sim.get("origin") or previous), previous,
                sim.get("range_68") or [previous, previous])
            sim["path_sequence"] = _path_sequence(
                sim.get("projected_high") or {}, sim.get("projected_low") or {}, previous,
                horizon, sim.get("primary_target_side") or sim.get("velocity_side"))
            sim["primary_target"] = dict(sim["path_sequence"]["first_target"])
            sim["secondary_target"] = dict(sim["path_sequence"]["second_target"])
        sim["three_line_directive"] = _three_line_directive(sim)
    _reconcile_horizon_bundle(bundle, now_ms, newly_built)
    for horizon in ("1M", "1w", "1d", "4h"):
        initial = (existing_horizons or {}).get(horizon)
        if not initial or not initial.get("available"):
            continue
        _, window_end = window_bounds(horizon, now_ms)
        if int(now_ms) >= window_end:
            continue
        context = {
            key: bundle[key]
            for key in {"1M": (), "1w": ("1M",), "1d": ("1w", "1M"),
                        "4h": ("1d", "1w", "1M")}[horizon]
            if key in bundle
        }
        forward = build_horizon(
            horizon, m, now_ms, daily_plan=daily_plan,
            higher_tf_context=context, store=store)
        if forward.get("available"):
            spot = float(getattr(getattr(m, "spot", None), "last", None)
                         or forward.get("origin") or 0.0)
            bundle[horizon] = _live_forward_overlay(
                initial, forward, horizon, now_ms, spot)
    for sim in bundle.values():
        if sim.get("available"):
            _sync_horizon_outputs(sim)
            if sim.get("horizon") == "4h":
                close = float((sim.get("projected_close") or {}).get(
                    "price", sim.get("origin") or 0.0))
                sim["path_sequence"] = _path_sequence(
                    sim.get("projected_high") or {}, sim.get("projected_low") or {},
                    close, "4h", sim.get("primary_target_side") or sim.get("velocity_side"))
                sim["primary_target"] = dict(sim["path_sequence"]["first_target"])
                sim["secondary_target"] = dict(sim["path_sequence"]["second_target"])
                _precommit_scenarios(sim)
                sim["three_line_directive"] = _three_line_directive(sim)
            elif sim.get("horizon") == "1d":
                close = float((sim.get("projected_close") or {}).get(
                    "price", sim.get("origin") or 0.0))
                sim["path_sequence"] = _path_sequence(
                    sim.get("projected_high") or {}, sim.get("projected_low") or {},
                    close, "1d", sim.get("primary_target_side") or sim.get("velocity_side"))
                sim["primary_target"] = dict(sim["path_sequence"]["first_target"])
                sim["secondary_target"] = dict(sim["path_sequence"]["second_target"])
                _precommit_scenarios(sim)
                sim["three_line_directive"] = _three_line_directive(sim)
                _sync_session_windows(sim)
            _sync_reversal_zones(sim)
    return bundle


def build_horizon(horizon: str, m, now_ms: int, daily_plan: dict | None = None,
                  higher_tf_context: dict[str, dict] | None = None, store=None) -> dict:
    """Build one horizon with the same Monte Carlo engine and top-down context."""
    if horizon not in HORIZONS:
        raise KeyError(f"unknown horizon {horizon}")
    if horizon == "4h":
        context = dict(higher_tf_context or {})
        for parent, ancestors in (
                ("1M", ()),
                ("1w", ("1M",)),
                ("1d", ("1w", "1M"))):
            if (context.get(parent) or {}).get("available"):
                continue
            parent_context = {
                name: context[name] for name in ancestors
                if (context.get(name) or {}).get("available")
            }
            context[parent] = build_horizon(
                parent, m, now_ms, daily_plan=daily_plan,
                higher_tf_context=parent_context, store=store)
        higher_tf_context = context
    from core.qf_selfaudit import (
        effective_sigma_calibration,
        get_calibrated_sigma_multiplier,
    )
    calibration = get_calibrated_sigma_multiplier(store, horizon)
    calibration_multiplier = float(calibration["sigma_multiplier"])
    velocity_elasticity = float(calibration.get("velocity_elasticity") or 0.65)
    drift_bias_adjustment = float(calibration["drift_bias_adjustment"])
    spec = HORIZONS[horizon]
    df = _frame(m, horizon)
    if df is None or len(df) < 3:
        return {"available": False, "horizon": horizon, "reason":
                f"needs at least 3 {spec.base_candle} candles"}
    spot = float(getattr(getattr(m, "spot", None), "last", None) or df["close"].iloc[-1])
    window_open_ms, window_close_ms = window_bounds(horizon, now_ms)
    origin = _window_open_price(df, window_open_ms)
    closes = df["close"].astype(float).to_numpy()
    sigmas, garch_meta = _garch_sigmas(df, spec)
    if not sigmas:
        return {"available": False, "horizon": horizon, "reason": garch_meta.get("reason", "volatility unavailable")}

    iv_atm, iv_skew = _iv_from_m(m)
    iv_ann = iv_atm / 100.0 if iv_atm is not None else None
    rv_ann = garch_meta.get("rv_ann")
    velocity = _velocity_metrics(df, spec, rv_ann, iv_ann)
    top_down_velocity = {}
    if horizon == "4h":
        daily = (higher_tf_context or {}).get("1d") or {}
        if daily.get("available"):
            daily_velocity_ratio = float(daily.get("velocity_ratio") or 0.0)
            local_log_velocity = math.log(max(float(velocity["velocity_ratio"]), 1e-6))
            daily_log_velocity = math.log(max(daily_velocity_ratio, 1e-6))
            daily_weight = 0.25 * (1.0 + math.tanh(daily_log_velocity))
            velocity["velocity_ratio"] = math.exp(
                (1.0 - daily_weight) * local_log_velocity
                + daily_weight * daily_log_velocity)
            top_down_velocity = {
                "daily_velocity_ratio": daily_velocity_ratio,
                "daily_velocity_expansion_factor": float(
                    daily.get("velocity_expansion_factor") or 1.0),
                "daily_velocity_weight": daily_weight,
            }

    if iv_ann is not None:
        iv_bar_var = iv_ann ** 2 / ((365 * DAY_MS) / spec.projected_candle_ms)
        sigmas = [
            math.sqrt((1.0 - spec.iv_weight) * s * s + spec.iv_weight * iv_bar_var)
            for s in sigmas
        ]

    gamma = _gamma(m, spec.gamma_desk)
    gamma_scale = 0.88 if gamma.get("available") and gamma.get("regime") == "positive" else \
                  1.12 if gamma.get("available") and gamma.get("regime") == "negative" else 1.0
    sigmas = [s * gamma_scale for s in sigmas]
    baseline_sigmas = list(sigmas)
    base_terminal_sigma = math.sqrt(sum(s * s for s in sigmas))
    expected_projected_range = spot * (
        math.exp(min(base_terminal_sigma, 20.0))
        - math.exp(-min(base_terminal_sigma, 20.0)))
    live_calibration = effective_sigma_calibration(
        store, horizon, m, now_ms, expected_projected_range)
    calibration_multiplier = float(live_calibration["effective_sigma_mult"])
    velocity_elasticity = float(live_calibration["velocity_elasticity"])
    drift_bias_adjustment = float(
        live_calibration["effective_drift_bias_adjustment"])
    sigmas = [s * calibration_multiplier for s in sigmas]

    skew_tail = _clip((iv_skew or 0.0) / 40.0, -0.25, 0.25)
    terminal_sigma = math.sqrt(sum(s * s for s in sigmas))
    profile_frame = df if "volume" in df.columns else df.assign(volume=0.0)
    vp = volume_profile(profile_frame, lookback=min(200, len(df)))
    factors = _factor_scores(
        df, m, spec, iv_skew, vp,
        calibration.get("factor_weight_multipliers") or {}, gamma)
    net_score = sum(f["contribution"] for f in factors.values())
    net_score = _clip(net_score)
    net_score = _clip(net_score + drift_bias_adjustment)
    higher_bias = _higher_bias_direction(higher_tf_context, horizon)
    velocity_direction = "bullish" if velocity["velocity_side"] == "UP" else "bearish"
    log_velocity = math.log(max(float(velocity["velocity_ratio"]), 1e-6))
    velocity_activation = max(0.0, math.tanh(log_velocity))
    counter_trend_pullback = (
        horizon != "1M" and higher_bias is not None
        and velocity_direction != higher_bias
        and velocity_activation > 0.0
    )
    realized_sigma_ann = _annualized_rv(closes, spec.bar_ms)
    realized_sigma_ann = realized_sigma_ann if realized_sigma_ann is not None else rv_ann
    sigma_log_ratio = math.log(max(
        float(realized_sigma_ann or 0.0) / max(float(rv_ann or 0.0), 1e-6), 1e-6))
    align_score = _continuous_alignment_score(
        velocity["velocity_side"], iv_skew, higher_tf_context, sigma_log_ratio,
        horizon=horizon)
    velocity_expansion_factor, velocity_sigma_signal, _ = (
        _velocity_tail_scaling(
            float(velocity["velocity_ratio"]),
            float(realized_sigma_ann or 0.0), float(rv_ann or 0.0),
            align_score, velocity_elasticity)
    )
    if top_down_velocity:
        daily_expansion = max(
            top_down_velocity["daily_velocity_expansion_factor"], 1e-6)
        daily_weight = top_down_velocity["daily_velocity_weight"]
        velocity_expansion_factor = math.exp(
            (1.0 - daily_weight) * math.log(max(velocity_expansion_factor, 1e-6))
            + daily_weight * math.log(daily_expansion))
    velocity_tail_weight = _clip(velocity_sigma_signal, 0.0, 1.0)
    if higher_bias is not None:
        net_score = math.copysign(max(abs(net_score), 0.20), 1.0 if higher_bias == "bullish" else -1.0)
    else:
        net_score = _clip(
            net_score + velocity_activation
            * (1.0 if velocity_direction == "bullish" else -1.0) * 0.20)
    alignment, drift_scale = _higher_tf_alignment(horizon, net_score, higher_tf_context)
    regime = "bullish" if net_score >= 0.20 else "bearish" if net_score <= -0.20 else "neutral"
    primary_side = velocity["velocity_side"]
    if higher_bias is not None and not counter_trend_pullback:
        primary_side = "UP" if higher_bias == "bullish" else "DOWN"
    if regime in ("bullish", "bearish"):
        regime = "bullish" if primary_side == "UP" else "bearish"
    carry = np.array(sigmas) ** 2
    drift = np.zeros(len(sigmas))
    if carry.sum() > 0:
        drift = (net_score * drift_scale * velocity_expansion_factor * 0.5
                 * terminal_sigma * carry / carry.sum())
    context_order = {
        "4h": ("1d", "1w", "1M"), "1d": ("1w", "1M"),
        "1w": ("1M",), "1M": (),
    }[horizon]
    parent_contexts = [
        (higher_tf_context or {}).get(name) or {} for name in context_order
    ]
    dealer_call_wall = gamma.get("call_wall")
    dealer_put_wall = gamma.get("put_wall")
    if dealer_call_wall is None:
        dealer_call_wall = next(
            (parent.get("dealer_call_wall") or
             (parent.get("gamma") or {}).get("call_wall")
             for parent in parent_contexts
             if parent.get("dealer_call_wall") is not None
             or (parent.get("gamma") or {}).get("call_wall") is not None),
            None)
    if dealer_put_wall is None:
        dealer_put_wall = next(
            (parent.get("dealer_put_wall") or
             (parent.get("gamma") or {}).get("put_wall")
             for parent in parent_contexts
             if parent.get("dealer_put_wall") is not None
             or (parent.get("gamma") or {}).get("put_wall") is not None),
            None)
    wall = dealer_call_wall if primary_side == "UP" else dealer_put_wall
    if wall is not None and float(wall) > 0 and terminal_sigma > 0:
        wall_direction = 1.0 if float(wall) >= origin else -1.0
        if wall_direction * net_score > 0:
            wall_distance = abs(math.log(float(wall) / origin))
            wall_proximity = math.exp(-0.5 * (wall_distance / terminal_sigma) ** 2)
            drift *= 1.0 - 0.35 * wall_proximity

    rng = np.random.default_rng(SEED)
    steps = spec.projected_steps
    if horizon == "1M":
        from datetime import datetime, timezone
        d = datetime.fromtimestamp(now_ms / 1000, timezone.utc)
        if d.month == 12:
            next_month = datetime(d.year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            next_month = datetime(d.year, d.month + 1, 1, tzinfo=timezone.utc)
        days = max(28, (next_month - d.replace(day=1)).days)
        steps = max(4, min(5, int(math.ceil(days / 7.0))))
    substeps = spec.substeps
    total_substeps = steps * substeps
    repeated = np.repeat(np.asarray(sigmas[:steps]) / math.sqrt(substeps), substeps)
    drift_full = drift[:steps]
    mu = np.repeat(drift_full / substeps, substeps)

    student = rng.standard_t(STUDENT_DF, (PATHS, total_substeps))
    student /= math.sqrt(STUDENT_DF / (STUDENT_DF - 2.0))
    z = student
    if skew_tail:
        z = z - skew_tail * np.abs(z)

    funding_stretched = abs(factors["Funding"]["score"]) >= 0.60
    oi_stretched = abs(factors["Open Interest"]["score"]) >= 0.60
    macro_events = _macro_events_in_window(m, now_ms,
                                           now_ms + steps * spec.projected_candle_ms)
    jump_trigger = (
        (gamma.get("available") and gamma.get("regime") == "negative")
        or funding_stretched
        or oi_stretched
        or bool(macro_events)
    )
    jump = np.zeros((PATHS, total_substeps), dtype=float)
    if jump_trigger:
        jump_mask = rng.random((PATHS, total_substeps)) < 0.015
        jump_sign = rng.choice(np.array([-1.0, 1.0]), size=(PATHS, total_substeps),
                               p=[0.50, 0.50])
        if net_score < 0:
            jump_sign = np.where(jump_sign < 0, jump_sign, rng.choice([-1.0, 1.0],
                                                                       size=(PATHS, total_substeps)))
        jump = jump_mask * jump_sign * rng.uniform(2.5, 4.5,
                                                   size=(PATHS, total_substeps))
    log_moves = z * repeated[None, :] + mu[None, :] + jump * repeated[None, :]
    log_path = np.concatenate([np.zeros((PATHS, 1)), np.cumsum(log_moves, axis=1)], axis=1)
    prices = origin * np.exp(log_path)

    timestamp_steps = [window_open_ms]
    for step in range(steps):
        step_start = window_open_ms + step * spec.projected_candle_ms
        step_end = min(step_start + spec.projected_candle_ms, window_close_ms)
        if step_end <= step_start:
            step_end = step_start + spec.projected_candle_ms
        timestamp_steps.extend(
            np.linspace(step_start, step_end, substeps + 1, dtype=np.int64)[1:].tolist())
    timestamps = np.asarray(timestamp_steps, dtype=np.int64)
    endpoint_cols = np.arange(substeps, total_substeps + 1, substeps)
    endpoints = prices[:, endpoint_cols]
    trajectory_quantile = {"bullish": 62.0, "bearish": 38.0}.get(regime, 50.0)
    trajectory = np.percentile(endpoints, trajectory_quantile, axis=0)
    band68_low = np.percentile(endpoints, BAND_LOW, axis=0)
    band68_high = np.percentile(endpoints, BAND_HIGH, axis=0)
    band95_low = np.percentile(endpoints, 2.5, axis=0)
    band95_high = np.percentile(endpoints, 97.5, axis=0)
    band997_low = np.percentile(endpoints, 0.15, axis=0)
    band997_high = np.percentile(endpoints, 99.85, axis=0)
    path_times = timestamps[endpoint_cols]

    running_high = prices.max(axis=1)
    running_low = prices.min(axis=1)
    projected_high = float(np.median(running_high))
    projected_low = float(np.median(running_low))
    hi_idx = int(np.median(np.argmax(prices, axis=1)))
    lo_idx = int(np.median(np.argmin(prices, axis=1)))
    hi_t = int(timestamps[max(0, min(len(timestamps) - 1, hi_idx))])
    lo_t = int(timestamps[max(0, min(len(timestamps) - 1, lo_idx))])

    forecast_vol_ann = math.sqrt(float(np.mean(np.square(sigmas)))) * math.sqrt(
        (365 * DAY_MS) / spec.projected_candle_ms)
    vol_tier = _plain_volatility_tier(forecast_vol_ann)
    squeeze = _squeeze_tag(gamma, net_score,
                           float(np.mean(sigmas) / max(float(np.std(closes[-min(50, len(closes)):], ddof=1)), 1e-9)))
    schedule_probe = {"rv_ann": rv_ann, "iv_ann": iv_ann, "iv_weight": spec.iv_weight,
                      "volatility_tier": vol_tier,
                      "step_sigmas": [float(x) for x in sigmas[:steps]],
                      "step_timestamps": [int(x) for x in path_times],
                      "projected_high": {"price": round(projected_high, 2), "t_ms": hi_t},
                      "projected_low": {"price": round(projected_low, 2), "t_ms": lo_t}}
    schedule = volatility_schedule(horizon, m, schedule_probe, now_ms)

    projected_candles = []
    candle_open = origin
    for k in range(steps):
        seg = prices[:, k * substeps:(k + 1) * substeps + 1]
        t_ms = int(path_times[k])
        candle_time_ms = (t_ms - spec.projected_candle_ms
                          if horizon == "1d" else t_ms)
        candle_close = float(trajectory[k])
        body_high = np.maximum(seg[:, 0], seg[:, -1])
        body_low = np.minimum(seg[:, 0], seg[:, -1])
        up_excursions = (seg.max(axis=1) - body_high)
        down_excursions = (body_low - seg.min(axis=1))
        up_excursions = up_excursions[up_excursions > 0]
        down_excursions = down_excursions[down_excursions > 0]
        upper_wick = float(np.percentile(up_excursions, 75)) if len(up_excursions) else 0.0
        lower_wick = float(np.percentile(down_excursions, 75)) if len(down_excursions) else 0.0
        min_wick = max(0.35 * float(sigmas[k]) * abs(candle_close), 0.01)
        open_r, close_r = round(candle_open, 2), round(candle_close, 2)
        candle_high = round(max(open_r, close_r) + max(upper_wick, min_wick), 2)
        candle_low = round(min(open_r, close_r) - max(lower_wick, min_wick), 2)
        candle_formation = _candle_formation(
            open_r, candle_high, candle_low, close_r)
        prime_t = (schedule.get("prime_window") or {}).get("ms")
        pivot_t = (schedule.get("pivot_window") or {}).get("ms")
        is_prime = prime_t is not None and abs(t_ms - int(prime_t)) <= spec.projected_candle_ms
        is_pivot = abs(t_ms - hi_t) <= spec.projected_candle_ms or abs(t_ms - lo_t) <= spec.projected_candle_ms
        projected_candles.append({
            "timestamp_ms": candle_time_ms,
            "open": open_r,
            "end_ms": t_ms,
            "high": candle_high,
            "low": candle_low,
            "close": close_r,
            "step_sigma": float(sigmas[k]),
            "baseline_sigma": float(baseline_sigmas[k]),
            "bullish": bool(close_r >= open_r),
            "vol_label": vol_tier,
            "formation": candle_formation,
            "projected_close_label": f"Close ~${close_r:,.0f}",
            "time_pkt": _pkt_time(candle_time_ms, horizon in ("1w", "1M")),
            "is_prime_window": bool(is_prime),
            "is_pivot_window": bool(is_pivot),
        })
        candle_open = close_r

    projected_high_candle = max(projected_candles, key=lambda candle: candle["high"])
    projected_low_candle = min(projected_candles, key=lambda candle: candle["low"])
    projected_high = float(projected_high_candle["high"])
    projected_low = float(projected_low_candle["low"])
    hi_t = int(projected_high_candle["end_ms"])
    lo_t = int(projected_low_candle["end_ms"])
    projected_close_price = float(projected_candles[-1]["close"])
    projected_close_time = int(projected_candles[-1]["end_ms"])

    if primary_side == "UP":
        invalidation = {"below": round(
            origin - 1.5 * abs(origin) * math.sqrt(sum(s * s for s in sigmas[:steps])), 2)}
    else:
        invalidation = {"above": round(
            origin + 1.5 * abs(origin) * math.sqrt(sum(s * s for s in sigmas[:steps])), 2)}

    levels: list[dict] = []
    for label, key in (
        ("Call Wall", "call_wall"), ("Put Wall", "put_wall"), ("Zero Gamma Flip", "zero_gamma_level")
    ):
        value = gamma.get(key) if gamma.get("available") else None
        if value:
            levels.append(_level_odds(label, float(value), spot, running_high, running_low))
    if getattr(vp, "available", False):
        for label, value in (
            ("Volume POC", vp.poc), ("Value Area High", vp.value_area_high),
            ("Value Area Low", vp.value_area_low),
        ):
            if value:
                levels.append(_level_odds(label, float(value), spot, running_high, running_low))
    from core.quant_forecast import estimated_liquidation_zones
    flow_for_liquidations = _flow_frame(m, spec)
    liquidation_zones = estimated_liquidation_zones(profile_frame, flow_for_liquidations)

    end = prices[:, -1]
    for label, band in (("±1σ", band68_high), ("±2σ", band95_high)):
        levels.append(_level_odds(f"{label} Upper", float(band[-1]), spot, running_high, running_low))
    for label, band in (("±1σ", band68_low), ("±2σ", band95_low)):
        levels.append(_level_odds(f"{label} Lower", float(band[-1]), spot, running_high, running_low))

    iv_rv_spread = iv_ann - rv_ann if iv_ann is not None and rv_ann is not None else None
    end_low68, end_high68 = float(np.percentile(end, BAND_LOW)), float(np.percentile(end, BAND_HIGH))
    end_low95, end_high95 = float(np.percentile(end, 2.5)), float(np.percentile(end, 97.5))
    end_low997, end_high997 = float(np.percentile(end, 0.15)), float(np.percentile(end, 99.85))
    sigma_prices = {
        "1σ": (end_low68, end_high68),
        "2σ": (end_low95, end_high95),
        "3σ": (end_low997, end_high997),
    }
    one_low, one_high = sigma_prices["1σ"]
    three_low, three_high = sigma_prices["3σ"]
    one_sigma_tail = one_high if primary_side == "UP" else one_low
    three_sigma_tail = three_high if primary_side == "UP" else three_low
    legacy_primary = one_sigma_tail
    primary_price = one_sigma_tail + velocity_tail_weight * (
        three_sigma_tail - one_sigma_tail)
    primary_price = max(origin + 0.01, primary_price) if primary_side == "UP" else \
                    min(origin - 0.01, primary_price)
    monthly_context = (higher_tf_context or {}).get("1M") or {}
    inherited_levels = {}
    if dealer_call_wall is not None:
        inherited_levels["dealer_call_wall"] = float(dealer_call_wall)
    if dealer_put_wall is not None:
        inherited_levels["dealer_put_wall"] = float(dealer_put_wall)
    result = {
        "available": True,
        "horizon": horizon,
        "horizon_label": spec.label,
        "base_candle": spec.base_candle,
        "projected_candle": "1h" if horizon == "4h" else "4h" if horizon == "1d" else "1d" if horizon == "1w" else "1w",
        "created_ms": int(now_ms),
        "initial_audit_baseline": {
            "origin": round(origin, 2),
            "window_open_ms": window_open_ms,
            "window_close_ms": window_close_ms,
            "projected_high": {"price": round(projected_high, 2), "t_ms": hi_t},
            "projected_low": {"price": round(projected_low, 2), "t_ms": lo_t},
        },
        "window_open_ms": window_open_ms,
        "window_close_ms": window_close_ms,
        "origin": round(origin, 2),
        "method": "3,000 deterministic Monte Carlo paths; GARCH/IV variance blend",
        "rv_ann": rv_ann,
        "iv_ann": iv_ann,
        "iv_atm": iv_atm,
        "iv_skew": iv_skew,
        "iv_rv_spread": iv_rv_spread,
        "volatility_regime": _regime(iv_ann, rv_ann, iv_skew),
        "volatility_tier": vol_tier,
        "plain_volatility": vol_tier,
        "squeeze_state": squeeze,
        "jump_diffusion_triggered": bool(jump_trigger),
        "volatility_schedule": schedule,
        "step_breakdown": _step_breakdown(horizon, projected_candles, schedule),
        "garch": garch_meta,
        "iv_weight": spec.iv_weight,
        "gamma_regime": gamma.get("regime"),
        "gamma_scale": gamma_scale,
        "sigma_calibration_multiplier": calibration_multiplier,
        "historical_sigma_multiplier": float(live_calibration["sigma_multiplier"]),
        "effective_sigma_mult": calibration_multiplier,
        "rho_live": round(float(live_calibration["rho_live"]), 6),
        "realized_range_so_far": round(
            float(live_calibration["realized_range_so_far"]), 6),
        "expected_range_elapsed": round(
            float(live_calibration["expected_range_elapsed"]), 6),
        "z_follow_through": float(live_calibration["z_follow_through"]),
        "follow_through_discount": float(
            live_calibration["follow_through_discount"]),
        "expected_step_sigma": float(velocity["expected_step_sigma"]),
        "momentum_persistence": math.tanh(
            abs(math.tanh(math.log(max(float(velocity["velocity_ratio"]), 1e-6))))
            * align_score),
        "baseline_sigma_per_bar": [round(s, 8) for s in baseline_sigmas],
        "projected_candle_ms": spec.projected_candle_ms,
        "velocity_elasticity": velocity_elasticity,
        "velocity_expansion_factor": velocity_expansion_factor,
        "top_down_velocity_context": top_down_velocity,
        "velocity_sigma_signal": velocity_sigma_signal,
        "velocity_sigma_log_ratio": sigma_log_ratio,
        "align_score": align_score,
        "drift_bias_adjustment": drift_bias_adjustment,
        "higher_timeframe_levels": inherited_levels,
        "monthly_structure_drift": float(monthly_context.get("net_drift") or 0.0),
        "gamma": gamma,
        **velocity,
        "primary_target_side": primary_side,
        "primary_target_price": round(primary_price, 2),
        "exact_target_price": round(projected_close_price, 2),
        "exact_target_time_ms": projected_close_time,
        "exact_target_time_pkt": _pkt_time(projected_close_time, horizon == "1w"),
        "expected_close": round(projected_close_price, 2),
        "projected_close": {
            "price": round(projected_close_price, 2), "t_ms": projected_close_time},
        "dealer_call_wall": dealer_call_wall,
        "dealer_put_wall": dealer_put_wall,
        "scenario_b": "Counter-trend pullback" if counter_trend_pullback else None,
        "sigma_per_bar": [round(s, 8) for s in sigmas],
        "trajectory": [round(float(v), 2) for v in trajectory],
        "timestamps": [int(v) for v in path_times],
        "band68_low": [round(float(v), 2) for v in band68_low],
        "band68_high": [round(float(v), 2) for v in band68_high],
        "band95_low": [round(float(v), 2) for v in band95_low],
        "band95_high": [round(float(v), 2) for v in band95_high],
        "band997_low": [round(float(v), 2) for v in band997_low],
        "band997_high": [round(float(v), 2) for v in band997_high],
        "range_68": [round(end_low68, 2), round(end_high68, 2)],
        "range_95": [round(end_low95, 2), round(end_high95, 2)],
        "range997": [round(end_low997, 2), round(end_high997, 2)],
        "sigma1_dn": round(end_low68, 2),
        "sigma1_up": round(end_high68, 2),
        "sigma2_dn": round(end_low95, 2),
        "sigma2_up": round(end_high95, 2),
        "sigma3_dn": round(end_low997, 2),
        "sigma3_up": round(end_high997, 2),
        "projected_candles": projected_candles,
        "projected_high": {"price": round(projected_high, 2), "t_ms": hi_t},
        "projected_low": {"price": round(projected_low, 2), "t_ms": lo_t},
        "invalidation": invalidation,
        "net_drift": round(net_score, 3),
        "directional_regime": regime,
        "higher_tf_alignment": alignment,
        "higher_timeframe_bias": higher_bias or "neutral",
        "higher_tf_drift_scale": drift_scale,
        "factor_attribution": {
            "net_score": round(net_score, 3),
            "regime": regime,
            "weights": {
                name: float(factor.get("weight", FACTOR_WEIGHTS.get(name, 0.0)))
                for name, factor in factors.items()
            },
            "weight_multipliers": {
                name: float(factor.get("weight_multiplier", 1.0))
                for name, factor in factors.items()
            },
            "factors": factors,
        },
        "level_odds": levels,
        "liquidation_zones": liquidation_zones,
        "touch_probabilities": {lv["label"]: lv["p_touch"] for lv in levels},
    }
    _sync_horizon_outputs(result)
    if horizon == "1w":
        _weekly_velocity_blocks(result, now_ms)
    elif horizon == "1d":
        weekly = (higher_tf_context or {}).get("1w") or {}
        blocks = weekly.get("daily_velocity_blocks") or []
        week_open, _ = window_bounds("1w", now_ms)
        day_open, _ = window_bounds("1d", now_ms)
        block_index = max(0, min(len(blocks) - 1, (day_open - week_open) // DAY_MS))
        if blocks:
            result["weekly_velocity_block"] = json_safe_copy(blocks[block_index])
            result["weekly_velocity_confluence"] = {
                "allocated_level": blocks[block_index].get("exact_level"),
                "daily_garch_sigma": float((result.get("garch") or {}).get("rv_ann") or 0.0),
                "daily_deribit_iv": result.get("iv_ann"),
                "daily_expected_step_sigma": result.get("expected_step_sigma"),
            }
        _sync_session_windows(result)
    elif horizon == "4h":
        daily = (higher_tf_context or {}).get("1d") or {}
        result["daily_velocity_block"] = json_safe_copy(
            daily.get("weekly_velocity_block") or {})
    result["initial_audit_baseline"]["projected_high"] = json_safe_copy(
        result.get("projected_high") or {})
    result["initial_audit_baseline"]["projected_low"] = json_safe_copy(
        result.get("projected_low") or {})
    result["initial_audit_baseline"]["projected_close"] = json_safe_copy(
        result.get("projected_close") or {})
    result["initial_audit_baseline"]["exact_target_price"] = result.get("exact_target_price")
    result["initial_audit_baseline"]["exact_target_time_ms"] = result.get("exact_target_time_ms")
    final_close = float(result["projected_close"]["price"])
    result["path_sequence"] = _path_sequence(
        result["projected_high"], result["projected_low"], final_close, horizon,
        result["primary_target_side"])
    result["primary_target"] = dict(result["path_sequence"]["first_target"])
    result["secondary_target"] = dict(result["path_sequence"]["second_target"])
    result["trade_zones"] = _trade_zones(
        result["projected_high"], result["projected_low"], invalidation,
        float(end_high68 - end_low68))
    if horizon == "1w":
        result["weekly_invalidation"] = json_safe_copy(invalidation)
    result["market_structure"] = _market_structure(
        origin, final_close, [end_low68, end_high68])
    result["structural_zones"] = _structural_zones(
        m, horizon, spot, float(end_high68 - end_low68))
    _sync_reversal_zones(result)
    _precommit_scenarios(result)
    result["three_line_directive"] = _three_line_directive(result)
    return json_safe_copy(result)


def _level_odds(label: str, price: float, spot: float,
                running_high: np.ndarray, running_low: np.ndarray) -> dict:
    hit = running_high >= price if price > spot else running_low <= price
    side = "above" if price > spot else "below"
    return {
        "label": label,
        "price": round(price, 2),
        "side": side,
        "distance_pct": round((price / spot - 1.0) * 100.0, 3) if spot else 0.0,
        "p_touch": float(np.mean(hit)),
    }


def projected_candles(sim: dict) -> list[dict]:
    """JSON-safe projected OHLC candles, already computed from all Monte Carlo paths."""
    return [dict(c) for c in (sim or {}).get("projected_candles") or []]
