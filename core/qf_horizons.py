"""Separate multi-horizon quantitative forecasts for the Quant Forecast sub-pages.

The existing 00:00 UTC plan remains the source of truth for the 1-Day page.  This module
adds GARCH/IV Monte Carlo views for 4h, 1w and 1M, and an enriched quantitative card
view for the existing 1d plan.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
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
SUB_STEPS = 4
SEED = 42
BAND_LOW, BAND_HIGH = 16.0, 84.0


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


HORIZONS: dict[str, HorizonSpec] = {
    "4h": HorizonSpec("4-Hour", "15m", 15 * 60_000, 16, 0.35, "live", "15m", "4h", 100),
    "1d": HorizonSpec("1-Day (24h)", "1h", HOUR_MS, 24, 0.35, "intraday", "1h", "4h", 100),
    "1w": HorizonSpec("1-Week", "4h", 4 * HOUR_MS, 42, 0.50, "weekly", "4h", "1d", 100),
    "1M": HorizonSpec("1-Month", "1d", DAY_MS, 30, 0.60, "monthly", "1d", "1w", 100),
}

FACTOR_WEIGHTS = {
    "Momentum": 0.20,
    "Value Area": 0.20,
    "Taker Delta": 0.20,
    "Open Interest": 0.15,
    "Funding": 0.15,
    "IV Skew": 0.10,
}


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


def cache_key(horizon: str, candle_open_ms: int, spot: float | None) -> tuple[str, int, int]:
    rounded = int(round(float(spot or 0.0)))
    return (horizon, int(candle_open_ms), rounded)


def _frame(m, horizon: str) -> pd.DataFrame | None:
    spec = HORIZONS[horizon]
    df = (getattr(getattr(m, "spot", None), "frames", None) or {}).get(spec.base_candle)
    if df is None or df.empty:
        return None
    return df.copy()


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
    timestamps = df["timestamp"].astype("int64").to_numpy()
    returns = garch.log_returns(closes)
    if len(returns) < spec.minimum_history:
        sigma = float(np.std(returns, ddof=1)) if len(returns) > 1 else None
        if sigma is None or not math.isfinite(sigma) or sigma <= 0:
            return [], {"method": "rolling std fallback", "available": False, "reason": "insufficient history"}
        sigmas = [sigma] * spec.steps
        rv_ann = sigma * math.sqrt((365 * DAY_MS) / spec.bar_ms)
        return sigmas, {
            "method": "rolling std fallback",
            "available": True,
            "alpha": None,
            "beta": None,
            "rv_ann": rv_ann,
            "fit_bars": len(returns),
        }

    profile = garch.hourly_profile(timestamps, closes)
    fit = garch.fit(garch.deseasonalise(timestamps, closes, profile), hours=500)
    if fit is None:
        sigma = float(np.std(returns[-500:], ddof=1))
        sigmas = [sigma] * spec.steps
        rv_ann = sigma * math.sqrt((365 * DAY_MS) / spec.bar_ms)
        return sigmas, {"method": "rolling std fallback", "available": True, "rv_ann": rv_ann,
                        "alpha": None, "beta": None, "fit_bars": len(returns)}

    sigmas = []
    first = int(timestamps[-1]) + spec.bar_ms
    for k in range(spec.steps):
        ts = first + k * spec.bar_ms
        h = int(ts // HOUR_MS) % 24
        sigmas.append(math.sqrt(max(fit.var_ahead(k + 1), 0.0)) * profile[h])
    rv_ann = float(np.mean(sigmas)) * math.sqrt((365 * DAY_MS) / spec.bar_ms)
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


def _factor_scores(df: pd.DataFrame, m, spec: HorizonSpec, iv_skew: float | None,
                   volume: Any) -> dict[str, dict]:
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
    raw = {
        "Momentum": (momentum, "multi-bar log-return momentum"),
        "Value Area": (value_score, "position relative to POC and value area"),
        "Taker Delta": (flow_score, "24-bar taker buy/sell imbalance"),
        "Open Interest": (oi_score, "OI change aligned or opposed to price move"),
        "Funding": (funding_score, "funding stretched against the crowd"),
        "IV Skew": (skew_score, "positive put skew reads downside fear"),
    }
    return {name: {"score": round(score, 3), "weight": weight,
                   "contribution": round(score * weight, 3), "note": note}
            for name, (score, note) in raw.items()
            for weight in (FACTOR_WEIGHTS[name],)}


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


def _daily_simulation(plan: dict, daily_plan: dict | None) -> dict:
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
        "daily_plan": dict(daily_plan or {}),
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
        "factor_attribution": {
            "net_score": float((daily_plan or {}).get("score") or 0.0),
            "regime": str((daily_plan or {}).get("regime") or "neutral").upper(),
            "weights": FACTOR_WEIGHTS,
            "factors": {},
        },
    }


def enrich_daily_plan(daily_plan: dict | None, sim: dict | None = None) -> dict:
    plan = dict(daily_plan or {})
    if sim:
        plan["quantitative"] = sim
    return plan


def build_horizon(horizon: str, m, now_ms: int, daily_plan: dict | None = None) -> dict:
    """Build one independent horizon forecast.  1d delegates to the existing live plan."""
    if horizon not in HORIZONS:
        raise KeyError(f"unknown horizon {horizon}")
    if horizon == "1d":
        if daily_plan is None:
            return {"available": False, "horizon": "1d", "reason": "no active 00:00 UTC daily plan"}
        sim = _daily_simulation(daily_plan, daily_plan)
        iv_atm, iv_skew = _iv_from_m(m)
        iv_ann = iv_atm / 100.0 if iv_atm is not None else None
        garch_meta = (daily_plan or {}).get("garch") or {}
        rv_ann = None
        h1 = (getattr(getattr(m, "spot", None), "frames", None) or {}).get("1h")
        if h1 is not None and len(h1):
            closes = h1["close"].astype(float).to_numpy()
            rv_ann = _annualized_rv(closes, HOUR_MS)
        sim["iv_atm"] = iv_atm
        sim["iv_ann"] = iv_ann
        sim["iv_skew"] = iv_skew
        sim["rv_ann"] = rv_ann
        sim["iv_rv_spread"] = (iv_ann - rv_ann) if iv_ann is not None and rv_ann is not None else None
        sim["volatility_regime"] = _regime(iv_ann, rv_ann, iv_skew)
        sim["garch"] = garch_meta
        sim["method"] = "Existing 00:00 UTC GARCH daily plan, enriched with IV and touch odds"
        parts = (daily_plan or {}).get("parts") or {}
        factors = {}
        weight_map = {"momentum": "Momentum", "value": "Value Area", "flow": "Taker Delta",
                      "open_interest": "Open Interest", "funding": "Funding"}
        for key, label in weight_map.items():
            item = parts.get(key)
            if not item:
                continue
            score = float(item.get("value", 0.0))
            weight = FACTOR_WEIGHTS[label]
            factors[label] = {"score": round(score, 3), "weight": weight,
                              "contribution": round(score * weight, 3), "note": str(item.get("note") or "")}
        if iv_skew is not None:
            score = _clip(-float(iv_skew) / 10.0)
            factors["IV Skew"] = {"score": round(score, 3), "weight": FACTOR_WEIGHTS["IV Skew"],
                                   "contribution": round(score * FACTOR_WEIGHTS["IV Skew"], 3),
                                   "note": "positive put skew reads downside fear"}
        sim["factor_attribution"] = {
            "net_score": float((daily_plan or {}).get("score") or 0.0),
            "regime": str((daily_plan or {}).get("regime") or "neutral").upper(),
            "weights": dict(FACTOR_WEIGHTS),
            "factors": factors,
        }
        sim["net_drift"] = float((daily_plan or {}).get("score") or 0.0)
        sim["directional_regime"] = str((daily_plan or {}).get("regime") or "neutral")
        sim["range_95"] = sim["range_95"]
        sim["gamma"] = _gamma(m, "intraday")
        sim["daily_plan"] = enrich_daily_plan(daily_plan, sim)
        return sim

    spec = HORIZONS[horizon]
    df = _frame(m, horizon)
    if df is None or len(df) < spec.minimum_history:
        return {"available": False, "horizon": horizon, "reason":
                f"needs at least {spec.minimum_history} {spec.base_candle} candles"}
    spot = float(getattr(getattr(m, "spot", None), "last", None) or df["close"].iloc[-1])
    closes = df["close"].astype(float).to_numpy()
    sigmas, garch_meta = _garch_sigmas(df, spec)
    if not sigmas:
        return {"available": False, "horizon": horizon, "reason": garch_meta.get("reason", "volatility unavailable")}

    iv_atm, iv_skew = _iv_from_m(m)
    iv_ann = iv_atm / 100.0 if iv_atm is not None else None
    rv_ann = garch_meta.get("rv_ann")

    if iv_ann is not None:
        iv_bar_var = iv_ann ** 2 / ((365 * DAY_MS) / spec.bar_ms)
        sigmas = [
            math.sqrt((1.0 - spec.iv_weight) * s * s + spec.iv_weight * iv_bar_var)
            for s in sigmas
        ]

    gamma = _gamma(m, spec.gamma_desk)
    gamma_scale = 0.88 if gamma.get("available") and gamma.get("regime") == "positive" else \
                  1.12 if gamma.get("available") and gamma.get("regime") == "negative" else 1.0
    sigmas = [s * gamma_scale for s in sigmas]

    skew_tail = _clip((iv_skew or 0.0) / 40.0, -0.25, 0.25)
    terminal_sigma = math.sqrt(sum(s * s for s in sigmas))
    vp = volume_profile(df, lookback=min(200, len(df)))
    factors = _factor_scores(df, m, spec, iv_skew, vp)
    net_score = sum(f["contribution"] for f in factors.values())
    net_score = _clip(net_score)
    regime = "bullish" if net_score >= 0.20 else "bearish" if net_score <= -0.20 else "neutral"
    carry = np.array(sigmas) ** 2
    drift = np.zeros(spec.steps)
    if carry.sum() > 0:
        drift = net_score * 0.5 * terminal_sigma * carry / carry.sum()

    rng = np.random.default_rng(SEED)
    steps = spec.steps * SUB_STEPS
    repeated = np.repeat(np.asarray(sigmas) / math.sqrt(SUB_STEPS), SUB_STEPS)
    mu = np.repeat(drift / SUB_STEPS, SUB_STEPS)
    z = rng.standard_normal((PATHS, steps))
    if skew_tail:
        z = z - skew_tail * np.abs(z)
    log_moves = z * repeated[None, :] + mu[None, :]
    log_path = np.concatenate([np.zeros((PATHS, 1)), np.cumsum(log_moves, axis=1)], axis=1)
    prices = spot * np.exp(log_path)

    timestamps = np.array([
        int(df["timestamp"].iloc[-1]) + k * spec.bar_ms // SUB_STEPS
        for k in range(steps + 1)
    ], dtype=np.int64)
    timestamps = np.array([
        int(df["timestamp"].iloc[-1]) + k * (spec.bar_ms // SUB_STEPS)
        for k in range(steps + 1)
    ], dtype=np.int64)

    endpoints = prices[:, 1::SUB_STEPS]
    trajectory = np.median(endpoints, axis=0)
    band68_low = np.percentile(endpoints, BAND_LOW, axis=0)
    band68_high = np.percentile(endpoints, BAND_HIGH, axis=0)
    band95_low = np.percentile(endpoints, 2.5, axis=0)
    band95_high = np.percentile(endpoints, 97.5, axis=0)
    path_times = timestamps[1::SUB_STEPS]

    running_high = prices.max(axis=1)
    running_low = prices.min(axis=1)
    projected_high = float(np.median(running_high))
    projected_low = float(np.median(running_low))
    hi_idx = int(np.median(np.argmax(prices, axis=1)))
    lo_idx = int(np.median(np.argmin(prices, axis=1)))
    hi_t = int(timestamps[max(0, min(len(timestamps) - 1, hi_idx))])
    lo_t = int(timestamps[max(0, min(len(timestamps) - 1, lo_idx))])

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

    end = prices[:, -1]
    for label, band in (("±1σ", band68_high), ("±2σ", band95_high)):
        levels.append(_level_odds(f"{label} Upper", float(band[-1]), spot, running_high, running_low))
    for label, band in (("±1σ", band68_low), ("±2σ", band95_low)):
        levels.append(_level_odds(f"{label} Lower", float(band[-1]), spot, running_high, running_low))

    iv_rv_spread = iv_ann - rv_ann if iv_ann is not None and rv_ann is not None else None
    end_low68, end_high68 = float(np.percentile(end, BAND_LOW)), float(np.percentile(end, BAND_HIGH))
    end_low95, end_high95 = float(np.percentile(end, 2.5)), float(np.percentile(end, 97.5))
    return {
        "available": True,
        "horizon": horizon,
        "horizon_label": spec.label,
        "base_candle": spec.base_candle,
        "created_ms": int(df["timestamp"].iloc[-1]) + spec.bar_ms,
        "origin": round(spot, 2),
        "method": "3,000 deterministic Monte Carlo paths; GARCH/IV variance blend",
        "rv_ann": rv_ann,
        "iv_ann": iv_ann,
        "iv_atm": iv_atm,
        "iv_skew": iv_skew,
        "iv_rv_spread": iv_rv_spread,
        "volatility_regime": _regime(iv_ann, rv_ann, iv_skew),
        "garch": garch_meta,
        "iv_weight": spec.iv_weight,
        "gamma_regime": gamma.get("regime"),
        "gamma_scale": gamma_scale,
        "gamma": gamma,
        "sigma_per_bar": [round(s, 8) for s in sigmas],
        "trajectory": [round(float(v), 2) for v in trajectory],
        "timestamps": [int(v) for v in path_times],
        "band68_low": [round(float(v), 2) for v in band68_low],
        "band68_high": [round(float(v), 2) for v in band68_high],
        "band95_low": [round(float(v), 2) for v in band95_low],
        "band95_high": [round(float(v), 2) for v in band95_high],
        "range_68": [round(end_low68, 2), round(end_high68, 2)],
        "range_95": [round(end_low95, 2), round(end_high95, 2)],
        "projected_high": {"price": round(projected_high, 2), "t_ms": hi_t},
        "projected_low": {"price": round(projected_low, 2), "t_ms": lo_t},
        "invalidation": invalidation,
        "net_drift": round(net_score, 3),
        "directional_regime": regime,
        "factor_attribution": {
            "net_score": round(net_score, 3),
            "regime": regime,
            "weights": dict(FACTOR_WEIGHTS),
            "factors": factors,
        },
        "level_odds": levels,
        "touch_probabilities": {lv["label"]: lv["p_touch"] for lv in levels},
    }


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
