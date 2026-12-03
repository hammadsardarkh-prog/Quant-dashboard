"""Unified multi-horizon Monte Carlo forecasts for the Quant Forecast sub-pages."""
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


def _finalize_projected_close(sim: dict, mean_revert_range: bool = True) -> dict | None:
    candles = sim.get("projected_candles") or []
    if not candles:
        return None
    last = candles[-1]
    close = float(last.get("close") or sim.get("origin") or 0.0)
    high = (sim.get("projected_high") or {}).get("price")
    low = (sim.get("projected_low") or {}).get("price")
    regime = str(sim.get("directional_regime") or sim.get("regime") or "neutral").lower()
    range_mode = regime in ("neutral", "range", "range-bound")
    elasticity = max(float(sim.get("velocity_elasticity") or 0.65), 1e-6)
    tail_weight = max(0.0, min(
        1.0, (float(sim.get("velocity_expansion_factor") or 1.0) - 1.0) / elasticity))
    if high is not None and low is not None and float(high) > float(low):
        high, low = float(high), float(low)
        width = high - low
        primary_target = sim.get("primary_target_price")
        primary_side = str(sim.get("primary_target_side") or sim.get("velocity_side") or "").upper()
        if primary_side == "UP":
            close = high - width * 0.22
        elif primary_side == "DOWN":
            close = low + width * 0.22
        elif range_mode and mean_revert_range:
            midpoint = (high + low) / 2.0
            close += 0.25 * (midpoint - close)
        if primary_target is not None:
            close = (1.0 - tail_weight) * close + tail_weight * float(primary_target)
        margin = (1.0 - tail_weight) * min(0.01, width * 0.25)
        close = min(max(close, low + margin), high - margin)
        rounded = round(close, 2)
        close = (rounded if low < rounded < high else (low + high) / 2.0)

    candle_open = float(last.get("open") or close)
    candle_high = max(float(last.get("high") or close), candle_open, close)
    candle_low = min(float(last.get("low") or close), candle_open, close)
    candle_open, candle_high, candle_low, close, formation = _realistic_ohlc(
        candle_open, close, candle_high, candle_low)
    last.update({
        "close": close,
        "high": candle_high,
        "low": candle_low,
        "bullish": close >= candle_open,
        "formation": formation,
        "projected_close_label": f"Close ~${close:,.0f}",
    })
    close_ms = int(last.get("timestamp_ms") or 0)
    if sim.get("horizon") == "1d":
        close_ms += HORIZONS["1d"].projected_candle_ms
    projected_close = {"price": close, "t_ms": close_ms}
    sim["projected_close"] = projected_close
    return projected_close


def _apply_htf_clamp_release(sim: dict, parent: dict | None, spot: float) -> None:
    if not parent or not parent.get("available"):
        sim["htf_clamp_weight"] = 0.0
        return
    parent_high = float((parent.get("projected_high") or {}).get("price") or spot)
    parent_low = float((parent.get("projected_low") or {}).get("price") or spot)
    parent_range = parent.get("range_68") or ()
    parent_sigma = (
        (float(parent_range[1]) - float(parent_range[0])) / 2.0
        if len(parent_range) >= 2 else (parent_high - parent_low) / 4.0
    )
    breach = max(0.0, parent_low - spot, spot - parent_high)
    z_breach = max(0.0, breach / max(parent_sigma, 1e-6))
    clamp_weight = math.exp(-1.5 * z_breach * z_breach)
    sim["htf_clamp_weight"] = clamp_weight

    def harmonize(value: float, lower_bound: float, upper_bound: float) -> float:
        return min(max(value, lower_bound), upper_bound)

    old_high = float((sim.get("projected_high") or {}).get("price") or spot)
    old_low = float((sim.get("projected_low") or {}).get("price") or spot)
    old_close = float((sim.get("projected_close") or {}).get("price") or spot)
    harmonized_high = max(spot, harmonize(old_high, parent_low, parent_high))
    harmonized_low = min(spot, harmonize(old_low, parent_low, parent_high))
    harmonized_close = harmonize(old_close, parent_low, parent_high)
    final_high = clamp_weight * harmonized_high + (1.0 - clamp_weight) * old_high
    final_low = clamp_weight * harmonized_low + (1.0 - clamp_weight) * old_low
    final_close = clamp_weight * harmonized_close + (1.0 - clamp_weight) * old_close
    high_shift, low_shift, close_shift = (
        final_high - old_high, final_low - old_low, final_close - old_close)

    candles = sim.get("projected_candles") or []
    for candle in candles:
        open_price = round(float(candle.get("open") or spot) + close_shift, 2)
        close_price = round(float(candle.get("close") or spot) + close_shift, 2)
        high_price = max(
            round(float(candle.get("high") or spot) + high_shift, 2),
            open_price, close_price)
        low_price = min(
            round(float(candle.get("low") or spot) + low_shift, 2),
            open_price, close_price)
        formation = _candle_formation(
            open_price, high_price, low_price, close_price)
        candle.update({
            "open": open_price, "high": high_price, "low": low_price,
            "close": close_price, "bullish": close_price >= open_price,
            "formation": formation,
            "projected_close_label": f"Close ~${close_price:,.0f}",
        })
    if candles:
        final_high = max(float(candle["high"]) for candle in candles)
        final_low = min(float(candle["low"]) for candle in candles)
        final_close = float(candles[-1]["close"])
        sim["step_breakdown"] = _step_breakdown(
            str(sim.get("horizon") or "4h"), candles,
            sim.get("volatility_schedule") or {})
        sim["trajectory"] = [
            round(float(value) + close_shift, 2)
            for value in (sim.get("trajectory") or [])
        ]
        for key in ("band68_low", "band68_high", "band95_low", "band95_high",
                    "band997_low", "band997_high"):
            if sim.get(key):
                sim[key] = [round(float(value) + close_shift, 2) for value in sim[key]]
        for key in ("range_68", "range_95", "range997"):
            if sim.get(key):
                sim[key] = [round(float(value) + close_shift, 2) for value in sim[key]]
        for key in ("sigma1_dn", "sigma1_up", "sigma2_dn", "sigma2_up",
                    "sigma3_dn", "sigma3_up"):
            if sim.get(key) is not None:
                sim[key] = round(float(sim[key]) + close_shift, 2)
    sim["projected_high"] = {
        **(sim.get("projected_high") or {}), "price": round(final_high, 2)}
    sim["projected_low"] = {
        **(sim.get("projected_low") or {}), "price": round(final_low, 2)}
    sim["projected_close"] = {
        **(sim.get("projected_close") or {}), "price": round(final_close, 2)}
    sim["primary_target_price"] = round(
        float(sim.get("primary_target_price") or spot) + close_shift, 2)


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
    sim["exact_target_price"] = round(exact_level, 2)
    sim["exact_target_time_ms"] = week_open + WEEK_MS
    pkt_close = datetime.fromtimestamp(
        (week_open + WEEK_MS) / 1000 + 5 * 60 * 60, timezone.utc)
    sim["exact_target_time_pkt"] = f"{pkt_close:%Y-%m-%d %H:%M} PKT"
    sim["expected_close"] = round(exact_level, 2)
    sim["weekly_invalidation"] = json_safe_copy(sim.get("invalidation") or {})
    sim["daily_velocity_blocks"] = blocks
    return blocks


def _apply_exact_target(sim: dict, now_ms: int,
                        higher_tf_context: dict[str, dict] | None = None) -> None:
    horizon = str(sim.get("horizon") or "")
    if horizon == "1w":
        if not sim.get("daily_velocity_blocks"):
            _weekly_velocity_blocks(sim, now_ms)
        return
    close = sim.get("projected_close") or {}
    target_time = int(close.get("t_ms") or sim.get("window_close_ms") or now_ms)
    exact_price = close.get("price")
    if horizon == "4h":
        daily = (higher_tf_context or {}).get("1d") or {}
        weekly = (higher_tf_context or {}).get("1w") or {}
        block = daily.get("weekly_velocity_block") or {}
        block_open, block_close = window_bounds("4h", now_ms)
        active_daily_step = next((
            candle for candle in daily.get("projected_candles") or []
            if int(candle.get("timestamp_ms") or -1) == block_open
            and int(candle.get("end_ms") or -1) == block_close
        ), {})
        allocated_level = active_daily_step.get("close")
        if (daily.get("available") and daily.get("projected_candles")
                and allocated_level is None):
            raise ValueError("1d forecast is missing its active 4h destination candle")
        if allocated_level is None:
            allocated_level = block.get("exact_level") or daily.get("exact_target_price")
        if allocated_level is not None:
            block_fraction = 1.0
            origin = float(sim.get("origin") or exact_price or allocated_level)
            allocated_step = float(allocated_level)
            exact_price = allocated_step
            sim["daily_velocity_block"] = json_safe_copy(block)
            sim["weekly_bias"] = str(weekly.get("directional_regime") or "neutral")
            sim["four_hour_velocity_confluence"] = {
                "allocated_daily_level": float(allocated_level),
                "projected_block_level": round(allocated_step, 2),
                "block_fraction": block_fraction,
                "parent_weight": 1.0,
                "velocity_weight": float(sim.get("velocity_ratio") or 1.0),
            }
            target_time = block_close
    if horizon == "1d":
        week = (higher_tf_context or {}).get("1w") or {}
        week_open, _ = window_bounds("1w", now_ms)
        day_open, _ = window_bounds("1d", now_ms)
        index = max(0, min(6, (day_open - week_open) // DAY_MS))
        blocks = week.get("daily_velocity_blocks") or []
        if index < len(blocks):
            block = blocks[index]
            sim["weekly_velocity_block"] = json_safe_copy(block)
            sim["weekly_velocity_confluence"] = {
                "allocated_level": block.get("exact_level"),
                "daily_garch_sigma": float((sim.get("garch") or {}).get("rv_ann") or 0.0),
                "daily_deribit_iv": sim.get("iv_ann"),
                "daily_expected_step_sigma": sim.get("expected_step_sigma"),
            }
            exact_price = block.get("exact_level", exact_price)
            target_time = int(block.get("window_close_ms") or target_time)
    if exact_price is not None:
        sim["exact_target_price"] = round(float(exact_price), 2)
        sim["exact_target_time_ms"] = target_time
        sim["exact_target_time_pkt"] = _pkt_time(
            target_time, horizon == "1w")
        sim["expected_close"] = round(float(
            exact_price if horizon == "4h" else close.get("price") or exact_price), 2)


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


def _projected_candle_close(
    index: int,
    trajectory: list[float],
    current: float,
    step_sigma: float,
    step_time: int,
    candle_duration_ms: int,
    projected_high: dict,
    projected_low: dict,
) -> float:
    previous_path = float(trajectory[index - 1]) if index else current
    sampled_return = math.log(max(float(trajectory[index]), 1e-9) /
                              max(previous_path, 1e-9))
    high_first = int(projected_high["t_ms"]) < int(projected_low["t_ms"])
    first = projected_high if high_first else projected_low
    second = projected_low if high_first else projected_high
    step_start = step_time - candle_duration_ms
    target = first if step_start <= int(first["t_ms"]) else second
    remaining = max(1, len(trajectory) - index)
    target_return = math.log(max(float(target["price"]), 1e-9) / max(current, 1e-9))
    sampled_magnitude = max(abs(sampled_return), max(float(step_sigma), 1e-6) * 0.15)
    target_magnitude = min(abs(target_return) / remaining, max(float(step_sigma), 1e-6) * 0.8)
    magnitude = max(sampled_magnitude, target_magnitude)
    if abs(target_return) > 1e-9:
        direction = 1.0 if target_return > 0 else -1.0
    else:
        direction = 1.0 if (high_first != (step_time > int(first["t_ms"]))) else -1.0
    return current * math.exp(direction * magnitude)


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


def _enforce_4h_path(sim: dict, daily: dict | None = None) -> None:
    """Keep hourly steps monotone toward the locked destination and inside their envelope."""
    candles = sim.get("projected_candles") or []
    exact_target = sim.get("exact_target_price")
    if str(sim.get("horizon") or "") != "4h" or not candles or exact_target is None:
        return
    origin = float(sim.get("origin") or candles[0].get("open") or exact_target)
    target = float(exact_target)
    daily_directional_bound = None
    regime_side = {"bullish": "UP", "bearish": "DOWN"}.get(
        str(sim.get("directional_regime") or "").lower())
    side = regime_side or str(sim.get("primary_target_side")
                              or sim.get("velocity_side") or "").upper()
    if regime_side is not None:
        sim["primary_target_side"] = regime_side
    expected_sigma_dollars = abs(origin) * float(sim.get("expected_step_sigma") or 0.0)
    destination_clearance = max(0.25 * expected_sigma_dollars, 25.0)
    daily_invalidation = {}
    if daily and daily.get("available"):
        daily_invalidation = daily.get("invalidation") or {}
        if side == "DOWN" and daily_invalidation.get("above") is not None:
            daily_directional_bound = max(
                float(daily_invalidation["above"]), origin + destination_clearance)
            daily_invalidation["above"] = round(daily_directional_bound, 2)
            target = min(target, daily_directional_bound - destination_clearance)
        elif side == "UP" and daily_invalidation.get("below") is not None:
            daily_directional_bound = min(
                float(daily_invalidation["below"]), origin - destination_clearance)
            daily_invalidation["below"] = round(daily_directional_bound, 2)
            target = max(target, daily_directional_bound + destination_clearance)
        if side == "DOWN" and daily_invalidation.get("below") is not None:
            target = max(target, float(daily_invalidation["below"]) + destination_clearance)
        elif side == "UP" and daily_invalidation.get("above") is not None:
            target = min(target, float(daily_invalidation["above"]) - destination_clearance)
    if side == "DOWN":
        target = min(target, origin - destination_clearance)
        lower_bound = daily_invalidation.get("below")
        if lower_bound is not None and target <= float(lower_bound):
            side = "UP"
            daily_invalidation["below"] = round(
                min(float(lower_bound), origin - destination_clearance), 2)
            target = max(origin + destination_clearance,
                         float(daily_invalidation["below"]) + destination_clearance)
    elif side == "UP":
        target = max(target, origin + destination_clearance)
        upper_bound = daily_invalidation.get("above")
        if upper_bound is not None and target >= float(upper_bound):
            side = "DOWN"
            daily_invalidation["above"] = round(
                max(float(upper_bound), origin + destination_clearance), 2)
            target = min(origin - destination_clearance,
                         float(daily_invalidation["above"]) - destination_clearance)
    if daily and daily.get("available"):
        daily["invalidation"] = daily_invalidation
    path_side = "DOWN" if target < origin else "UP" if target > origin else side
    sim["primary_target_side"] = side
    sim["exact_target_price"] = round(target, 2)
    if round(target, 2) != round(float(exact_target), 2):
        confluence = sim.get("four_hour_velocity_confluence")
        if confluence:
            confluence["projected_block_level"] = round(target, 2)
    previous_close = origin
    step_variances = [
        max(float(candle.get("step_sigma") or 0.0), 1e-9) ** 2
        for candle in candles
    ]
    total_variance = sum(step_variances)
    cumulative_variance = 0.0
    velocity_sign = 1.0 if path_side == "UP" else -1.0
    bridge_weights = []
    for candle, variance in zip(candles, step_variances):
        candle_open = float(candle.get("open") or origin)
        candle_close = float(candle.get("close") or candle_open)
        local_velocity = velocity_sign * (candle_close - candle_open) / max(
            origin * math.sqrt(variance), 1e-9)
        bridge_weights.append(variance * math.exp(math.tanh(local_velocity)))
    total_bridge_weight = sum(bridge_weights)
    for index, candle in enumerate(candles):
        cumulative_variance += step_variances[index]
        fraction = cumulative_variance / total_variance if total_variance else (
            (index + 1) / len(candles))
        weighted_fraction = sum(bridge_weights[:index + 1]) / total_bridge_weight \
            if total_bridge_weight else fraction
        fraction = 0.5 * (fraction + weighted_fraction)
        destination = origin + fraction * (target - origin)
        close = destination
        if path_side == "DOWN":
            minimum = target + (len(candles) - index - 1) * 0.01
            close = _clip(close, minimum, previous_close - 0.01)
        elif path_side == "UP":
            maximum = target - (len(candles) - index - 1) * 0.01
            close = _clip(close, previous_close + 0.01, maximum)
        if index == len(candles) - 1:
            close = target
        old_open = float(candle.get("open") or previous_close)
        open_price = previous_close
        shift = open_price - old_open
        high = max(
            float(candle.get("high") or open_price) + shift,
            open_price, close)
        low = min(
            float(candle.get("low") or open_price) + shift,
            open_price, close)
        open_price, high, low, close, formation = _realistic_ohlc(
            open_price, close, high, low)
        candle.update({
            "timestamp_ms": int(candle.get("end_ms") or 0),
            "open": round(open_price, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "close": round(close, 2),
            "bullish": close >= open_price,
            "formation": formation,
            "projected_close_label": f"Close ~${close:,.0f}",
            "time_pkt": _pkt_time(int(candle.get("end_ms") or 0)),
        })
        previous_close = close

    _sync_targets_from_candles(sim)
    close_ms = int(candles[-1].get("end_ms") or sim.get("window_close_ms") or 0)
    sim["projected_close"] = {"price": round(previous_close, 2), "t_ms": close_ms}
    sim["expected_close"] = round(target, 2)
    invalidation = dict(sim.get("invalidation") or {})
    if side == "DOWN":
        invalidation.pop("below", None)
        invalidation["above"] = round(max(
            float(invalidation.get("above") or -math.inf),
            origin, float(sim["projected_high"]["price"])) + 0.01, 2)
        if daily_invalidation.get("above") is not None:
            invalidation["above"] = min(
                invalidation["above"], float(daily_invalidation["above"]))
    elif side == "UP":
        invalidation.pop("above", None)
        invalidation["below"] = round(min(
            float(invalidation.get("below") or math.inf),
            origin, float(sim["projected_low"]["price"])) - 0.01, 2)
        if daily_invalidation.get("below") is not None:
            invalidation["below"] = max(
                invalidation["below"], float(daily_invalidation["below"]))
    sim["invalidation"] = invalidation
    directional_bounds = daily_invalidation or None
    _scale_directional_candles(sim, directional_bounds)
    if side in ("UP", "DOWN"):
        sim["directional_regime"] = "bullish" if side == "UP" else "bearish"
    sim["projected_close"] = {
        **(sim.get("projected_close") or {}),
        "price": round(float(candles[-1]["close"]), 2),
        "t_ms": close_ms,
    }


def _scale_directional_candles(sim: dict, directional_bounds: dict | None = None) -> None:
    """Fit candle ranges inside directional bounds with an origin-anchored affine map."""
    candles = sim.get("projected_candles") or []
    side = str(sim.get("primary_target_side") or sim.get("velocity_side") or "").upper()
    if not candles or side not in ("UP", "DOWN"):
        return

    origin = float(sim.get("origin") or candles[0].get("open") or 0.0)
    horizon = str(sim.get("horizon") or "")
    exact_target = sim.get("exact_target_price") if horizon == "4h" else None
    old_high = dict(sim.get("projected_high") or {})
    old_low = dict(sim.get("projected_low") or {})
    invalidation = dict(sim.get("invalidation") or {})
    source_low = min(float(candle["low"]) for candle in candles)
    source_high = max(float(candle["high"]) for candle in candles)
    tick = 0.01

    if side == "DOWN":
        lower = min(float(old_low.get("price", source_low)), origin - 3.0 * tick)
        upper = max(float(invalidation.get("above", source_high)), origin + 3.0 * tick)
        if exact_target is not None:
            lower = min(lower, float(exact_target) - 3.0 * tick)
            upper = max(upper, float(exact_target) + 3.0 * tick)
        if directional_bounds and directional_bounds.get("below") is not None:
            lower = max(lower, float(directional_bounds["below"]))
        if directional_bounds and directional_bounds.get("above") is not None:
            upper = min(upper, float(directional_bounds["above"]))
        invalidation["above"] = round(upper, 2)
    else:
        lower = min(
            float(invalidation.get("below", source_low)), source_low, origin - 3.0 * tick)
        upper = max(float(old_high.get("price", source_high)), origin + 3.0 * tick)
        if exact_target is not None:
            lower = min(lower, float(exact_target) - 3.0 * tick)
            upper = max(upper, float(exact_target) + 3.0 * tick)
        if directional_bounds and directional_bounds.get("below") is not None:
            lower = max(lower, float(directional_bounds["below"]))
        if directional_bounds and directional_bounds.get("above") is not None:
            upper = min(upper, float(directional_bounds["above"]))
        invalidation["below"] = round(lower, 2)

    lower, upper = round(lower, 2), round(upper, 2)
    if side == "DOWN":
        invalidation["above"] = upper
    else:
        invalidation["below"] = lower

    lower_room = origin - lower - tick
    upper_room = upper - origin - tick
    lower_distance = max(origin - source_low, 0.0)
    upper_distance = max(source_high - origin, 0.0)
    scale = min(
        1.0,
        lower_room / max(lower_distance, tick),
        upper_room / max(upper_distance, tick),
    )
    scale = max(scale, 0.0)

    def affine(value: float) -> float:
        return origin + scale * (float(value) - origin)

    for key in ("trajectory", "band68_low", "band68_high", "band95_low",
                "band95_high", "band997_low", "band997_high"):
        if sim.get(key):
            sim[key] = [round(affine(value), 2) for value in sim[key]]
    for key in ("range_68", "range_95", "range997"):
        if len(sim.get(key) or []) >= 2:
            sim[key] = sorted(round(affine(value), 2) for value in sim[key][:2])
    for key in ("sigma1_dn", "sigma1_up", "sigma2_dn", "sigma2_up",
                "sigma3_dn", "sigma3_up", "primary_target_price",
                "exact_target_price", "expected_close"):
        if sim.get(key) is not None:
            sim[key] = round(affine(sim[key]), 2)

    body_lower, body_upper = lower + 2.0 * tick, upper - 2.0 * tick
    previous_close = None
    for index, candle in enumerate(candles):
        mapped = {
            key: round(origin + scale * (float(candle[key]) - origin), 2)
            for key in ("open", "high", "low", "close")
        }
        mapped["open"] = round(max(body_lower, min(body_upper, mapped["open"])), 2)
        if previous_close is not None:
            mapped["open"] = previous_close
        mapped["close"] = round(max(body_lower, min(body_upper, mapped["close"])), 2)
        if exact_target is not None and index == len(candles) - 1:
            mapped["close"] = round(float(exact_target), 2)
        body_high = max(mapped["open"], mapped["close"])
        body_low = min(mapped["open"], mapped["close"])
        mapped["high"] = round(min(
            max(mapped["high"], body_high + tick), upper - tick), 2)
        mapped["low"] = round(max(
            min(mapped["low"], body_low - tick), lower + tick), 2)
        candle.update(mapped)
        candle["bullish"] = mapped["close"] >= mapped["open"]
        candle["formation"] = _candle_formation(
            mapped["open"], mapped["high"], mapped["low"], mapped["close"])
        candle["projected_close_label"] = f"Close ~${mapped['close']:,.0f}"
        previous_close = mapped["close"]

    _sync_targets_from_candles(sim)
    if side == "DOWN":
        sim["projected_low"] = {
            **old_low, "price": lower,
        }
    else:
        sim["projected_high"] = {
            **old_high, "price": upper,
        }
    sim["invalidation"] = invalidation
    sim["projected_close"] = {
        **(sim.get("projected_close") or {}),
        "price": round(float(candles[-1]["close"]), 2),
        "t_ms": int(candles[-1].get("end_ms") or 0),
    }
    if str(sim.get("horizon") or "") == "4h":
        sim["exact_target_price"] = round(float(candles[-1]["close"]), 2)
        sim["expected_close"] = round(float(candles[-1]["close"]), 2)


def _enforce_directional_close(sim: dict) -> None:
    regime_side = {"bullish": "UP", "bearish": "DOWN"}.get(
        str(sim.get("directional_regime") or "").lower())
    candles = sim.get("projected_candles") or []
    if regime_side is None or not candles:
        return
    origin = float(sim.get("origin") or candles[0].get("open") or 0.0)
    target = float(
        sim.get("exact_target_price")
        or (sim.get("projected_close") or {}).get("price")
        or candles[-1].get("close") or origin)
    target = (max(target, origin + 0.01) if regime_side == "UP"
              else min(target, origin - 0.01))
    sim["primary_target_side"] = regime_side
    sim["exact_target_price"] = round(target, 2)
    sim["expected_close"] = round(target, 2)
    last = candles[-1]
    open_price = float(last.get("open") or origin)
    last["close"] = round(target, 2)
    last["high"] = round(max(float(last.get("high") or target), open_price, target), 2)
    last["low"] = round(min(float(last.get("low") or target), open_price, target), 2)
    last["bullish"] = target >= open_price
    last["formation"] = _candle_formation(
        open_price, last["high"], last["low"], target)
    last["projected_close_label"] = f"Close ~${target:,.0f}"
    _sync_targets_from_candles(sim)
    close_ms = int(last.get("end_ms") or last.get("timestamp_ms") or 0)
    sim["projected_close"] = {"price": round(target, 2), "t_ms": close_ms}
    invalidation = dict(sim.get("invalidation") or {})
    if regime_side == "UP":
        invalidation.pop("above", None)
        invalidation["below"] = min(
            float(invalidation.get("below", origin - 0.01)), origin - 0.01)
    else:
        invalidation.pop("below", None)
        invalidation["above"] = max(
            float(invalidation.get("above", origin + 0.01)), origin + 0.01)
    sim["invalidation"] = invalidation


def _expand_horizon_envelope(parent: dict, child: dict) -> None:
    if not parent.get("available") or not child.get("available"):
        return
    parent_high = parent.get("projected_high") or {}
    parent_low = parent.get("projected_low") or {}
    child_high = child.get("projected_high") or {}
    child_low = child.get("projected_low") or {}
    if not all(level.get("price") is not None for level in
               (parent_high, parent_low, child_high, child_low)):
        return
    bounds = parent.get("range_95") or [parent_low["price"], parent_high["price"]]
    parent_invalidation = dict(parent.get("invalidation") or {})
    lower = min(float(bounds[0]), float(parent_low["price"]), float(child_low["price"]))
    upper = max(float(bounds[1]), float(parent_high["price"]), float(child_high["price"]))
    if parent_invalidation.get("below") is not None:
        lower = min(lower, float(parent_invalidation["below"]))
    if parent_invalidation.get("above") is not None:
        upper = max(upper, float(parent_invalidation["above"]))
    child_invalidation = child.get("invalidation") or {}
    if child_invalidation.get("below") is not None:
        lower = min(lower, float(child_invalidation["below"]))
        parent_invalidation["below"] = min(
            lower, float(parent_invalidation.get("below", lower)))
    if child_invalidation.get("above") is not None:
        upper = max(upper, float(child_invalidation["above"]))
        parent_invalidation["above"] = max(
            upper, float(parent_invalidation.get("above", upper)))
    parent["range_95"] = [round(lower, 2), round(upper, 2)]
    parent["sigma2_dn"], parent["sigma2_up"] = round(lower, 2), round(upper, 2)
    parent["invalidation"] = parent_invalidation

    candles = parent.get("projected_candles") or []
    for key, child_level, value_key, is_upper in (
        ("projected_high", child_high, "high", True),
        ("projected_low", child_low, "low", False),
    ):
        current = float(parent.get(key, {}).get("price", child_level["price"]))
        child_price = float(child_level["price"])
        expands = child_price > current if is_upper else child_price < current
        if expands and candles:
            candle = min(candles, key=lambda item: abs(
                int(item.get("end_ms") or item.get("timestamp_ms") or 0)
                - int(child_level.get("t_ms") or 0)))
            candle[value_key] = round(child_price, 2)
            _sync_targets_from_candles(parent)


def _sync_calendar_row(parent: dict, child: dict, row_index: int,
                       acceleration_strength: float = 0.0) -> None:
    candles = parent.get("projected_candles") or []
    child_high = child.get("projected_high") or {}
    child_low = child.get("projected_low") or {}
    child_close = (child.get("projected_close") or {}).get("price")
    if row_index < 0 or row_index >= len(candles) or child_close is None:
        return
    row = candles[row_index]
    row["open"] = round(float(child.get("origin") or row.get("open") or child_close), 2)
    child_candles = child.get("projected_candles") or []
    actual_high = max(
        (float(candle["high"]) for candle in child_candles),
        default=float(child_high.get("price") or child_close))
    actual_low = min(
        (float(candle["low"]) for candle in child_candles),
        default=float(child_low.get("price") or child_close))
    row["high"] = round(actual_high, 2)
    row["low"] = round(actual_low, 2)
    row["close"] = round(float(child_close), 2)
    row["bullish"] = row["close"] >= float(row.get("open") or row["close"])
    row["formation"] = _candle_formation(
        float(row.get("open") or row["close"]), row["high"], row["low"], row["close"])
    row["projected_close_label"] = f"Close ~${row['close']:,.0f}"
    parent["velocity_acceleration_strength"] = float(acceleration_strength)
    _sync_targets_from_candles(parent)
    if row_index == len(candles) - 1:
        parent["projected_close"] = {
            "price": round(float(child_close), 2),
            "t_ms": int(row.get("end_ms") or row.get("timestamp_ms") or 0),
        }


def _reconcile_horizon_bundle(bundle: dict[str, dict], now_ms: int,
                              newly_built: set[str] | None = None) -> None:
    daily = bundle.get("1d") or {}
    weekly = bundle.get("1w") or {}
    monthly = bundle.get("1M") or {}
    _enforce_4h_path(bundle.get("4h") or {}, daily)
    if daily.get("available"):
        day_open, _ = window_bounds("1d", now_ms)
        week_open, _ = window_bounds("1w", now_ms)
        month_open, _ = window_bounds("1M", now_ms)
        weekly_index = max(0, min(6, (day_open - week_open) // DAY_MS))
        monthly_count = len(monthly.get("projected_candles") or [])
        monthly_index = max(0, min(monthly_count - 1,
                                   (day_open - month_open) // WEEK_MS))
        velocity_shock = max(
            0.0, math.tanh(math.log(max(float(daily.get("velocity_ratio") or 0.0), 1e-6))))
        _sync_calendar_row(weekly, daily, int(weekly_index), velocity_shock)
        _sync_calendar_row(monthly, daily, int(monthly_index), velocity_shock)
    for child_name, parent_name in (("1d", "1w"), ("1w", "1M")):
        _expand_horizon_envelope(bundle.get(parent_name) or {}, bundle.get(child_name) or {})
    for horizon in ("4h", "1d"):
        sim = bundle.get(horizon) or {}
        candles = sim.get("projected_candles") or []
        side = str(sim.get("primary_target_side") or "").upper()
        if not candles or side not in ("UP", "DOWN"):
            continue
        high = max(float(candle["high"]) for candle in candles)
        low = min(float(candle["low"]) for candle in candles)
        invalidation = dict(sim.get("invalidation") or {})
        if side == "DOWN":
            projected_low = dict(sim.get("projected_low") or {})
            projected_low["price"] = round(
                min(float(projected_low.get("price", low)), low - 0.01), 2)
            sim["projected_low"] = projected_low
            invalidation["above"] = round(
                max(float(invalidation.get("above", high)), high + 0.01), 2)
        else:
            projected_high = dict(sim.get("projected_high") or {})
            projected_high["price"] = round(
                max(float(projected_high.get("price", high)), high + 0.01), 2)
            sim["projected_high"] = projected_high
            invalidation["below"] = round(
                min(float(invalidation.get("below", low)), low - 0.01), 2)
        sim["invalidation"] = invalidation
    for child_name, parent_name in (("4h", "1d"), ("1d", "1w"), ("1w", "1M")):
        child = bundle.get(child_name) or {}
        parent = bundle.get(parent_name) or {}
        levels = dict(child.get("higher_timeframe_levels") or {})
        for key in ("projected_high", "projected_low", "projected_close"):
            price = (parent.get(key) or {}).get("price")
            if price is not None:
                levels[key] = round(float(price), 2)
        child["higher_timeframe_levels"] = levels
    if "1w" in (newly_built or set()) and weekly.get("available"):
        weekly["weekly_invalidation"] = json_safe_copy(
            weekly.get("invalidation") or {})
    for sim in bundle.values():
        if sim.get("available"):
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
def _realistic_ohlc(open_price: float, close_price: float, high: float, low: float
                    ) -> tuple[float, float, float, float, str]:
    open_r, close_r = round(open_price, 2), round(close_price, 2)
    if open_r == close_r:
        close_r = round(open_r + (0.01 if close_price >= open_price else -0.01), 2)
    high_r = max(round(high, 2), open_r, close_r)
    low_r = min(round(low, 2), open_r, close_r)
    body = abs(close_r - open_r)
    upper_wick = max(0.01, high_r - max(open_r, close_r))
    lower_wick = max(0.01, min(open_r, close_r) - low_r)
    wick_total = upper_wick + lower_wick
    max_wicks = max(0.02, body * 3.0)
    if wick_total > max_wicks and wick_total:
        extra_total = max(0.0, upper_wick - 0.01) + max(0.0, lower_wick - 0.01)
        extra_budget = max(0.0, max_wicks - 0.02)
        scale = extra_budget / extra_total if extra_total else 0.0
        upper_wick = 0.01 + max(0.0, upper_wick - 0.01) * scale
        lower_wick = 0.01 + max(0.0, lower_wick - 0.01) * scale
    high_r = round(max(open_r, close_r) + upper_wick, 2)
    low_r = round(min(open_r, close_r) - lower_wick, 2)
    while high_r - low_r > body * 4.0 and (upper_wick > 0.01 or lower_wick > 0.01):
        if upper_wick >= lower_wick and upper_wick > 0.01:
            high_r = round(high_r - 0.01, 2)
            upper_wick = max(0.01, upper_wick - 0.01)
        else:
            low_r = round(low_r + 0.01, 2)
            lower_wick = max(0.01, lower_wick - 0.01)
    return open_r, high_r, low_r, close_r, _candle_formation(open_r, high_r, low_r, close_r)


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


def _apply_momentum_persistence(candles: list[dict], velocity_side: str,
                                velocity_score: float,
                                align_score: float) -> float:
    """Carry prior directional candle displacement smoothly into each following step."""
    phi = math.tanh(float(velocity_score) * float(align_score))
    direction = 1.0 if str(velocity_side).upper() == "UP" else -1.0
    for index in range(1, len(candles)):
        previous = candles[index - 1]
        current = candles[index]
        prior_displacement = float(previous.get("close") or 0.0) - float(
            previous.get("open") or 0.0)
        persistence_move = direction * phi * abs(prior_displacement)
        old_open = float(current.get("open") or 0.0)
        old_close = float(current.get("close") or 0.0)
        new_open = float(previous.get("close") or old_open)
        new_close = new_open + (old_close - old_open) + persistence_move
        open_shift = new_open - old_open
        new_high = max(
            float(current.get("high") or new_open) + open_shift + persistence_move,
            new_open, new_close)
        new_low = min(
            float(current.get("low") or new_open) + open_shift + persistence_move,
            new_open, new_close)
        open_r, high_r, low_r, close_r, formation = _realistic_ohlc(
            new_open, new_close, new_high, new_low)
        current.update({
            "open": open_r, "high": high_r, "low": low_r, "close": close_r,
            "bullish": close_r >= open_r,
            "formation": formation,
            "projected_close_label": f"Close ~${close_r:,.0f}",
        })
    return phi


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
    if horizon == "4h":
        _enforce_4h_path(original)
        projected_close = float(
            (original.get("projected_close") or {}).get("price") or spot)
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
    if horizon == "4h":
        _enforce_4h_path(original)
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
        prior_scale = float(sim.get("higher_tf_drift_scale") or 1.0)
        drift_scale_ratio = scale / prior_scale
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
            previous = float(sim.get("origin") or candles[0].get("open") or 0.0)
            for index, candle in enumerate(candles):
                candle["timestamp_ms"] = new_times[index]
                candle["end_ms"] = (new_times[index] + interval
                                    if horizon == "1d" else new_times[index])
                candle["open"] = round(previous, 2)
                _, high, low, close, formation = _realistic_ohlc(
                    previous, previous + (float(candle.get("close") or previous) - previous)
                    * drift_scale_ratio,
                    float(candle.get("high") or previous),
                    float(candle.get("low") or previous))
                candle.update({
                    "open": round(previous, 2), "high": high, "low": low, "close": close,
                    "bullish": close >= previous, "formation": formation,
                    "projected_close_label": f"Close ~${close:,.0f}",
                    "time_pkt": _pkt_time(int(candle.get("timestamp_ms") or 0),
                                          horizon in ("1w", "1M")),
                })
                candle.pop("time_utc_pkt", None)
                previous = close
            _sync_targets_from_candles(sim)
            _finalize_projected_close(sim)
            _sync_targets_from_candles(sim)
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
            if sim.get("horizon") == "4h":
                _enforce_4h_path(sim, bundle.get("1d"))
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
                _enforce_directional_close(sim)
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
    daily = bundle.get("1d") or {}
    weekly = bundle.get("1w") or {}
    monthly = bundle.get("1M") or {}
    daily_candles = daily.get("projected_candles") or []
    daily_side = str(daily.get("primary_target_side") or "").upper()
    if daily_candles and daily_side in ("UP", "DOWN"):
        daily_high = max(float(candle["high"]) for candle in daily_candles)
        daily_low = min(float(candle["low"]) for candle in daily_candles)
        invalidation = dict(daily.get("invalidation") or {})
        if daily_side == "DOWN":
            projected_low = dict(daily.get("projected_low") or {})
            projected_low["price"] = round(
                min(float(projected_low.get("price", daily_low)), daily_low - 0.01), 2)
            daily["projected_low"] = projected_low
            invalidation["above"] = round(
                max(float(invalidation.get("above", daily_high)), daily_high + 0.01), 2)
        else:
            projected_high = dict(daily.get("projected_high") or {})
            projected_high["price"] = round(
                max(float(projected_high.get("price", daily_high)), daily_high + 0.01), 2)
            daily["projected_high"] = projected_high
            invalidation["below"] = round(
                min(float(invalidation.get("below", daily_low)), daily_low - 0.01), 2)
        daily["invalidation"] = invalidation
        day_open, _ = window_bounds("1d", now_ms)
        week_open, _ = window_bounds("1w", now_ms)
        month_open, _ = window_bounds("1M", now_ms)
        day_index = max(0, min(6, (day_open - week_open) // DAY_MS))
        month_index = max(0, min(len(monthly.get("projected_candles") or []) - 1,
                                 (day_open - month_open) // WEEK_MS))
        velocity_shock = max(
            0.0, math.tanh(math.log(max(float(daily.get("velocity_ratio") or 0.0), 1e-6))))
        _sync_calendar_row(weekly, daily, int(day_index), velocity_shock)
        _sync_calendar_row(monthly, daily, int(month_index), velocity_shock)
    four_hour = bundle.get("4h") or {}
    levels = dict(four_hour.get("higher_timeframe_levels") or {})
    for key in ("projected_high", "projected_low", "projected_close"):
        price = (daily.get(key) or {}).get("price")
        if price is not None:
            levels[key] = round(float(price), 2)
    four_hour["higher_timeframe_levels"] = levels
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
    carry = np.array(sigmas) ** 2
    drift = np.zeros(len(sigmas))
    if carry.sum() > 0:
        drift = net_score * drift_scale * 0.5 * terminal_sigma * carry / carry.sum()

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
    trajectory_values = [float(value) for value in trajectory]
    high_target = {"price": round(projected_high, 2), "t_ms": hi_t}
    low_target = {"price": round(projected_low, 2), "t_ms": lo_t}
    for k in range(steps):
        seg = prices[:, k * substeps:(k + 1) * substeps + 1]
        t_ms = int(path_times[k])
        candle_time_ms = (t_ms - spec.projected_candle_ms
                          if horizon == "1d" else t_ms)
        candle_close = _projected_candle_close(
            k, trajectory_values, candle_open, float(sigmas[k]), t_ms,
            spec.projected_candle_ms,
            high_target, low_target)
        body_high = np.maximum(seg[:, 0], seg[:, -1])
        body_low = np.minimum(seg[:, 0], seg[:, -1])
        up_excursions = (seg.max(axis=1) - body_high)
        down_excursions = (body_low - seg.min(axis=1))
        up_excursions = up_excursions[up_excursions > 0]
        down_excursions = down_excursions[down_excursions > 0]
        upper_wick = float(np.percentile(up_excursions, 75)) if len(up_excursions) else spot * 0.0001
        lower_wick = float(np.percentile(down_excursions, 25)) if len(down_excursions) else spot * 0.0001
        candle_high = max(candle_open, candle_close) + max(upper_wick, origin * 0.00001)
        candle_low = min(candle_open, candle_close) - max(lower_wick, origin * 0.00001)
        open_r, high_r, low_r, close_r, candle_formation = _realistic_ohlc(
            candle_open, candle_close, candle_high, candle_low)
        prime_t = (schedule.get("prime_window") or {}).get("ms")
        pivot_t = (schedule.get("pivot_window") or {}).get("ms")
        is_prime = prime_t is not None and abs(t_ms - int(prime_t)) <= spec.projected_candle_ms
        is_pivot = abs(t_ms - hi_t) <= spec.projected_candle_ms or abs(t_ms - lo_t) <= spec.projected_candle_ms
        projected_candles.append({
            "timestamp_ms": candle_time_ms,
            "open": open_r,
            "end_ms": t_ms,
            "high": high_r,
            "low": low_r,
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

    velocity_score = abs(math.tanh(math.log(
        max(float(velocity["velocity_ratio"]), 1e-6))))
    momentum_persistence = _apply_momentum_persistence(
        projected_candles, velocity["velocity_side"], velocity_score, align_score)

    if regime == "bullish":
        invalidation = {"below": round(float(np.percentile(running_low, 10.0)), 2)}
    elif regime == "bearish":
        invalidation = {"above": round(float(np.percentile(running_high, 90.0)), 2)}
    else:
        invalidation = {
            "below": round(float(np.percentile(running_low, 10.0)), 2),
            "above": round(float(np.percentile(running_high, 90.0)), 2),
        }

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
    primary_side = velocity["velocity_side"]
    if higher_bias is not None and not counter_trend_pullback:
        primary_side = "UP" if higher_bias == "bullish" else "DOWN"
    if regime in ("bullish", "bearish"):
        regime = "bullish" if primary_side == "UP" else "bearish"
        invalidation = (
            {"below": round(float(np.percentile(running_low, 10.0)), 2)}
            if primary_side == "UP"
            else {"above": round(float(np.percentile(running_high, 90.0)), 2)}
        )
    one_low, one_high = sigma_prices["1σ"]
    three_low, three_high = sigma_prices["3σ"]
    one_sigma_tail = one_high if primary_side == "UP" else one_low
    three_sigma_tail = three_high if primary_side == "UP" else three_low
    legacy_primary = one_sigma_tail
    primary_price = one_sigma_tail + velocity_tail_weight * (
        three_sigma_tail - one_sigma_tail)
    primary_price = max(origin + 0.01, primary_price) if primary_side == "UP" else \
                    min(origin - 0.01, primary_price)
    trajectory_shift = primary_price - legacy_primary
    if projected_candles and trajectory_shift:
        candle_count = len(projected_candles)
        for index, candle in enumerate(projected_candles):
            step_shift = trajectory_shift * (index + 1) / candle_count
            open_shift = trajectory_shift * index / candle_count
            open_price = round(float(candle["open"]) + open_shift, 2)
            close_price = round(float(candle["close"]) + step_shift, 2)
            high_price = max(
                round(float(candle["high"]) + step_shift, 2), open_price, close_price)
            low_price = min(
                round(float(candle["low"]) + step_shift, 2), open_price, close_price)
            open_price, high_price, low_price, close_price, formation = _realistic_ohlc(
                open_price, close_price, high_price, low_price)
            candle.update({
                "open": open_price, "high": high_price, "low": low_price,
                "close": close_price, "bullish": close_price >= open_price,
                "formation": formation,
                "projected_close_label": f"Close ~${close_price:,.0f}",
            })
            trajectory_values[index] = float(trajectory_values[index]) + step_shift
            trajectory[index] = float(trajectory[index]) + step_shift
    opposite_price = min(origin - 0.01, end_low68) if primary_side == "UP" else max(origin + 0.01, end_high68)
    projected_high = primary_price if primary_side == "UP" else opposite_price
    projected_low = opposite_price if primary_side == "UP" else primary_price
    if projected_candles:
        final_candle = projected_candles[-1]
        _, final_high, final_low, final_close, final_formation = _realistic_ohlc(
            float(final_candle["open"]), primary_price,
            max(float(final_candle["high"]), primary_price),
            min(float(final_candle["low"]), primary_price))
        final_candle.update({
            "high": final_high, "low": final_low, "close": final_close,
            "bullish": final_close >= float(final_candle["open"]),
            "formation": final_formation,
            "projected_close_label": f"Close ~${final_close:,.0f}",
        })
        high_candle = max(projected_candles, key=lambda candle: float(candle["high"]))
        low_candle = min(projected_candles, key=lambda candle: float(candle["low"]))
        projected_high = float(high_candle["high"])
        projected_low = float(low_candle["low"])
        hi_t = int(high_candle["end_ms"])
        lo_t = int(low_candle["end_ms"])
    inherited_payload = None
    inherited_source = None
    for parent_name in {"4h": ("1d", "1w", "1M"), "1d": ("1w", "1M"),
                        "1w": ("1M",), "1M": ()}[horizon]:
        parent = (higher_tf_context or {}).get(parent_name) or {}
        if parent.get("available"):
            inherited_payload = parent
            inherited_source = parent_name
            break
    inherited_levels = {}
    monthly_context = (higher_tf_context or {}).get("1M") or {}
    if inherited_payload is not None:
        for key in ("projected_high", "projected_low", "projected_close"):
            level = inherited_payload.get(key) or {}
            if level.get("price") is not None:
                inherited_levels[key] = round(float(level["price"]), 2)
        for key, label in (("projected_high", "High"), ("projected_low", "Low")):
            level = inherited_levels.get(key)
            if level is not None and abs(level - spot) > 0.01:
                levels.append(_level_odds(
                    f"{inherited_source.upper()} Projected {label}", level, spot,
                    running_high, running_low))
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
        "momentum_persistence": momentum_persistence,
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
    _finalize_projected_close(result)
    result["initial_audit_baseline"]["projected_close"] = json_safe_copy(
        result.get("projected_close") or {})
    _apply_htf_clamp_release(result, inherited_payload, origin)
    _apply_exact_target(result, now_ms, higher_tf_context)
    _enforce_4h_path(result, (higher_tf_context or {}).get("1d") if horizon == "4h" else None)
    if horizon == "1d":
        _scale_directional_candles(result)
        _enforce_directional_close(result)
        _sync_session_windows(result)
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
