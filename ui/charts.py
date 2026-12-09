"""Serialise a CategoryAnalysis into a self-contained TradingView lightweight-charts document."""
from __future__ import annotations

import json
import math
import pathlib

import streamlit.components.v1 as components

from core.config import CATEGORIES, LIGHTWEIGHT_CHARTS_URL, TF_MINUTES
from core.indicators.category import CategoryAnalysis
from core.indicators.forecast import Forecast
from ui.theme import palette

# The design draws the fast EMA in deep steel and the slow one in pale steel; the long averages step
# down the neutral ramp so four lines stay tellable apart without adding a second hue.
EMA_COLORS = {21: "#416180", 50: "#94BCE3", 100: "#98989B", 200: "#5D5D60"}


def _f(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else v


def _chart_payload(a: CategoryAnalysis, dark: bool, signal: bool, forecast: Forecast | None,
                   gamma: dict | None, forecast_tf: str | None) -> dict:
    p = palette(dark, signal)
    df = a.chart_df
    n = len(df)
    t = (df["timestamp"] // 1000).astype("int64").tolist()
    last_t = t[-1]
    interval = TF_MINUTES[a.chart_tf] * 60
    cat = CATEGORIES[a.key]
    # the desk's horizon as a span of time, in this chart's bars: a coarser view keeps the same reach
    horizon = max(1, math.ceil(cat.horizon_bars * TF_MINUTES[cat.chart_tf] / TF_MINUTES[a.chart_tf]))

    candles = [{"time": t[i], "open": _f(df["open"].iloc[i]), "high": _f(df["high"].iloc[i]),
                "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])} for i in range(n)]

    # how far into the future the time axis must extend
    future_targets = [last_t + max(horizon, 12) * interval]
    forecast_steps = forecast.steps if forecast is not None and forecast.available else []
    if forecast_steps:
        future_targets.append(forecast_steps[-1].time_ms // 1000)
    future_n = min(90, max(12, math.ceil((max(future_targets) - last_t) / interval)))
    whitespace = [{"time": last_t + k * interval} for k in range(1, future_n + 1)]

    emas = []
    for period, series in a.ema.series.items():
        vals = series.tail(n).tolist()
        data = [{"time": t[i], "value": _f(vals[i])} for i in range(n) if _f(vals[i]) is not None]
        emas.append({"period": period, "color": EMA_COLORS.get(period, p["muted"]), "data": data})

    # Keep the chart to nearby structure and a few option levels; the snapshot below carries every value.
    levels = []
    for kind in ("resistance", "support"):
        matching = [lv for lv in a.levels if lv.kind == kind]
        matching.sort(key=lambda lv: abs(lv.price - a.price))
        for lv in matching[:2]:
            levels.append({"price": _f(lv.price), "title": f"{'R' if kind == 'resistance' else 'S'} {lv.touches}x",
                           "color": p["down"] if kind == "resistance" else p["up"]})
    if gamma and gamma.get("available"):
        for key, title, color in (("call_wall", "Ceiling wall", p["down"]),
                                  ("zero_gamma_level", "Gamma flip", p["accent"]),
                                  ("put_wall", "Floor wall", p["up"])):
            price = _f(gamma.get(key))
            if price is not None:
                existing = next((lv for lv in levels if round(lv["price"], 2) == round(price, 2)), None)
                if existing:
                    existing["title"] += f" · {title}"
                else:
                    levels.append({"price": price, "title": title, "color": color})
    levels.sort(key=lambda lv: abs(lv["price"] - a.price))
    levels = levels[:6]

    projection, band_high, band_low = [], [], []
    if forecast_steps:
        source_tf = forecast_tf or a.chart_tf
        source_interval = TF_MINUTES[source_tf] * 60
        group_size = max(1, math.ceil(interval / source_interval))
        band_high = [{"time": last_t, "value": _f(forecast.price)}]
        band_low = [{"time": last_t, "value": _f(forecast.price)}]
        for start in range(0, len(forecast_steps), group_size):
            group = forecast_steps[start:start + group_size]
            first, final = group[0], group[-1]
            projected_time = last_t + (len(projection) + 1) * interval
            projection.append({
                "time": projected_time, "open": _f(first.open),
                "high": _f(max(step.high for step in group)), "low": _f(min(step.low for step in group)),
                "close": _f(final.close),
            })
            band_high.append({"time": projected_time, "value": _f(final.band_high)})
            band_low.append({"time": projected_time, "value": _f(final.band_low)})

    rvals = a.rsi.tolist()
    rsi_data = [{"time": t[i], "value": _f(rvals[i])} for i in range(n) if _f(rvals[i]) is not None]
    markers = []
    for d in a.divergences:
        color = p["up"] if d.direction == "bullish" else p["down"]
        for (ts_ms, _v) in d.rsi_points:
            markers.append({"time": ts_ms // 1000, "position": "belowBar" if d.direction == "bullish" else "aboveBar",
                            "color": color, "shape": "circle", "text": ("~" if d.status == "forming" else "") + d.kind[0].upper() + "D"})
    markers.sort(key=lambda m: m["time"])

    return {
        "theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
        "title": f"{a.label} · {a.chart_tf}" + (f" view · call on {cat.chart_tf}" if a.chart_tf != cat.chart_tf else ""),
        "candles": candles, "whitespace": whitespace, "emas": emas, "levels": levels,
        "projection": projection, "bandHigh": band_high, "bandLow": band_low, "now": last_t,
        "rsi": {"data": rsi_data, "markers": markers},
        "visibleBars": 140,
    }


def chart_payload(a: CategoryAnalysis, dark: bool, signal: bool = False) -> dict:
    """The base chart payload without an optional forecast, for existing callers."""
    return _chart_payload(a, dark, signal, None, None, None)


def projected_chart_payload(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                            forecast_tf: str, signal: bool = False) -> dict:
    """The chart payload with the forecast projected onto the selected view's timeline."""
    return _chart_payload(a, dark, signal, forecast, gamma, forecast_tf)


_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap" rel="stylesheet">
<style>html,body{margin:0;padding:0;background:__PANEL__;font-family:Barlow,system-ui,sans-serif}#wrap{position:relative}#chart{width:100%;height:__HEIGHT__px}
#legend{position:absolute;left:10px;top:8px;z-index:5;font-size:11px;color:__TEXT__;display:flex;gap:10px;flex-wrap:wrap}
#legend span::before{content:"";display:inline-block;width:10px;height:2px;margin-right:4px;vertical-align:middle;background:var(--c)}</style>
<script src="__LIB__"></script></head><body><div id="wrap"><div id="legend"></div><div id="chart"></div></div>
<script>
const PAYLOAD = __PAYLOAD__;
(function(){
const P = PAYLOAD, T = P.theme, LW = LightweightCharts;
const el = document.getElementById('chart');
// On a phone the price-line titles make the right axis wider than the candles; keep just the price there.
const NARROW = el.clientWidth < 640;
const chart = LW.createChart(el, {
  width: el.clientWidth, height: __HEIGHT__,
  layout: { background: { type: 'solid', color: T.panel }, textColor: T.text, fontFamily: 'Barlow, system-ui, sans-serif',
            panes: { separatorColor: T.border, separatorHoverColor: T.border, enableResize: false } },
  grid: { vertLines: { color: T.grid }, horzLines: { color: T.grid } },
  rightPriceScale: { borderColor: T.border },
  timeScale: { borderColor: T.border, timeVisible: true, secondsVisible: false, rightOffset: 2 },
  crosshair: { mode: 0 },
  // a vertical swipe over the chart scrolls the page instead of panning the price axis
  handleScroll: { vertTouchDrag: false },
});
const rgba = (hex, a) => { const h = hex.replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
  return 'rgba(' + (n >> 16 & 255) + ',' + (n >> 8 & 255) + ',' + (n & 255) + ',' + a + ')'; };
const candles = chart.addSeries(LW.CandlestickSeries, { upColor: T.panel, downColor: T.down, borderVisible: true, borderUpColor: T.up, borderDownColor: T.down, wickUpColor: T.up, wickDownColor: T.down, lastValueVisible: false });
candles.setData(P.candles.concat(P.whitespace));
const legend = document.getElementById('legend');
P.emas.forEach(e => {
  const s = chart.addSeries(LW.LineSeries, { color: e.color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
  s.setData(e.data);
  const tag = document.createElement('span'); tag.style.setProperty('--c', e.color); tag.textContent = 'EMA' + e.period; legend.appendChild(tag);
});
P.levels.forEach(l => candles.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: LW.LineStyle.Dashed,
  axisLabelVisible: true, title: NARROW ? '' : l.title }));
if (P.projection && P.projection.length) {
  const projected = chart.addSeries(LW.CandlestickSeries, {
    upColor: 'rgba(0,0,0,0)', downColor: 'rgba(0,0,0,0)', borderVisible: true,
    borderUpColor: rgba(T.accent, 0.8), borderDownColor: rgba(T.accent, 0.8),
    wickUpColor: rgba(T.accent, 0.7), wickDownColor: rgba(T.accent, 0.7),
    priceLineVisible: false, lastValueVisible: false,
  });
  projected.setData(P.projection);
  [['bandHigh', '68% range'], ['bandLow', '68% range']].forEach(([key, title]) => {
    const series = chart.addSeries(LW.LineSeries, { color: rgba(T.accent, 0.3), lineWidth: 1,
      lineStyle: LW.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
    series.setData(P[key]);
  });
  const projectedTag = document.createElement('span');
  projectedTag.style.setProperty('--c', T.accent);
  projectedTag.textContent = 'Hollow: median path · dashed: 68% range';
  legend.appendChild(projectedTag);
}
const rsi = chart.addSeries(LW.LineSeries, { color: T.accent, lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: 'RSI 14' }, 1);
rsi.setData(P.rsi.data);
[70, 30].forEach(v => rsi.createPriceLine({ price: v, color: T.muted, lineWidth: 1, lineStyle: LW.LineStyle.Dotted, axisLabelVisible: false }));
if (P.rsi.markers.length) LW.createSeriesMarkers(rsi, P.rsi.markers);
const panes = chart.panes(); if (panes[1]) panes[1].setHeight(Math.round(__HEIGHT__ * 0.24));

class VLineRenderer {
  constructor(x, color, dash, label) { this._x = x; this._color = color; this._dash = dash; this._label = label; }
  draw(target) {
    target.useBitmapCoordinateSpace(s => {
      if (this._x === null || this._x === undefined) return;
      const ctx = s.context, hr = s.horizontalPixelRatio, vr = s.verticalPixelRatio;
      const x = Math.round(this._x * hr);
      ctx.save();
      ctx.strokeStyle = this._color; ctx.lineWidth = Math.max(1, Math.floor(hr));
      if (this._dash) ctx.setLineDash([4 * hr, 4 * hr]);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, s.bitmapSize.height); ctx.stroke();
      if (this._label) {
        ctx.setLineDash([]); ctx.fillStyle = this._color; ctx.font = `${11 * vr}px Barlow, sans-serif`;
        const y = this._dash ? s.bitmapSize.height - 6 * vr : 12 * vr;  // fib labels at the foot, now-label at the head
        ctx.fillText(this._label, x + 4 * hr, y);
      }
      ctx.restore();
    });
  }
}
class VLineView {
  constructor(src) { this._src = src; this._x = null; }
  update() { this._x = this._src._chart.timeScale().timeToCoordinate(this._src._time); }
  renderer() { return new VLineRenderer(this._x, this._src._color, this._src._dash, this._src._label); }
}
class VLine {
  constructor(chart, time, color, dash, label) { this._chart = chart; this._time = time; this._color = color; this._dash = dash; this._label = label; this._views = [new VLineView(this)]; }
  updateAllViews() { this._views.forEach(v => v.update()); }
  paneViews() { return this._views; }
}
candles.attachPrimitive(new VLine(chart, P.now, T.now, false, 'now'));

const total = P.candles.length + P.whitespace.length;
chart.timeScale().setVisibleLogicalRange({ from: Math.max(0, P.candles.length - P.visibleBars), to: total });
new ResizeObserver(() => chart.applyOptions({ width: el.clientWidth })).observe(el);
})();
</script></body></html>"""


def _build_chart_html(a: CategoryAnalysis, dark: bool, height: int, signal: bool, payload: dict) -> str:
    p = palette(dark, signal)
    payload_json = json.dumps(payload, separators=(",", ":"))
    return (_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__TEXT__", p["text"]).replace("__PAYLOAD__", payload_json))


def build_chart_html(a: CategoryAnalysis, dark: bool, height: int = 560, signal: bool = False) -> str:
    return _build_chart_html(a, dark, height, signal, chart_payload(a, dark, signal))


def build_projected_chart_html(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                               forecast_tf: str, height: int = 560, signal: bool = False) -> str:
    return _build_chart_html(a, dark, height, signal,
                             projected_chart_payload(a, dark, forecast, gamma, forecast_tf, signal))


def render_chart(a: CategoryAnalysis, dark: bool, height: int = 560, signal: bool = False) -> None:
    components.html(build_chart_html(a, dark, height, signal), height=height + 6, scrolling=False)


def render_projected_chart(a: CategoryAnalysis, dark: bool, forecast: Forecast, gamma: dict | None,
                           forecast_tf: str, height: int = 560, signal: bool = False) -> None:
    components.html(build_projected_chart_html(a, dark, forecast, gamma, forecast_tf, height, signal),
                    height=height + 6, scrolling=False)


# ---------- the forecast pane (his Section 8) ----------
FORECAST_CONTEXT_BARS = 40   # real candles shown before the path: enough to read it against, no more
CHART_MIN_TOUCH = 0.05       # a level price has under a 5% chance of reaching only squashes the price scale


def forecast_payload(a: CategoryAnalysis, f, dark: bool, signal: bool = False) -> dict:
    """The clean forecast chart: the last few real candles, the median path as hollow candles, the 68%
    range around it, and the levels with the odds of trading there. No indicators, by design."""
    p = palette(dark, signal)
    df = a.chart_df.tail(FORECAST_CONTEXT_BARS)
    candles = [{"time": int(df["timestamp"].iloc[i]) // 1000, "open": _f(df["open"].iloc[i]),
                "high": _f(df["high"].iloc[i]), "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])}
               for i in range(len(df))]
    now = candles[-1]["time"] if candles else 0
    path = [{"time": s.time_ms // 1000, "open": round(s.open, 2), "high": round(s.high, 2),
             "low": round(s.low, 2), "close": round(s.close, 2)} for s in f.steps]
    start = [{"time": now, "value": round(f.price, 2)}]
    band_hi = start + [{"time": s.time_ms // 1000, "value": round(s.band_high, 2)} for s in f.steps]
    band_lo = start + [{"time": s.time_ms // 1000, "value": round(s.band_low, 2)} for s in f.steps]
    levels = [{"price": round(lv.price, 2), "title": f"{lv.label} {lv.p_touch:.0%}",
               "color": p["down"] if lv.side == "above" else p["up"]} for lv in f.levels
              if lv.p_touch >= CHART_MIN_TOUCH]
    return {"theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "candles": candles, "path": path, "bandHigh": band_hi, "bandLow": band_lo, "levels": levels,
            "now": now, "intraday": TF_MINUTES[a.chart_tf] < 1440}


_FORECAST_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&display=swap" rel="stylesheet">
<style>html,body{margin:0;padding:0;background:__PANEL__;font-family:Barlow,system-ui,sans-serif}#wrap{position:relative}#chart{width:100%;height:__HEIGHT__px}
#axis{position:absolute;left:10px;top:8px;z-index:5;font-size:11px;color:__TEXT__}</style>
<script src="__LIB__"></script></head><body><div id="wrap"><div id="axis"></div><div id="chart"></div></div>
<script>
const P = __PAYLOAD__;
(function(){
const T = P.theme, LW = LightweightCharts, el = document.getElementById('chart');
// every time on this chart reads UTC first, PKT (UTC+5, no daylight saving) after it
const pad = n => String(n).padStart(2, '0');
const DAYS = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'], MONS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const hm = d => pad(d.getUTCHours()) + ':' + pad(d.getUTCMinutes());
const full = t => { const u = new Date(t * 1000), k = new Date(t * 1000 + 5 * 3600 * 1000);
  return hm(u) + ' UTC (' + hm(k) + ' PKT - ' + DAYS[k.getUTCDay()] + ' ' + pad(k.getUTCDate()) + ' ' + MONS[k.getUTCMonth()] + ')'; };
const tick = t => { const u = new Date(t * 1000), k = new Date(t * 1000 + 5 * 3600 * 1000);
  return P.intraday ? hm(u) + ' · ' + hm(k) : pad(u.getUTCDate()) + ' ' + MONS[u.getUTCMonth()]; };
// the axis ticks are short, so the legend names the two clocks; hover gives the full time and date
document.getElementById('axis').textContent = P.intraday ? 'Time axis: UTC · PKT · hollow candles = median path, dashed = 68% range'
                                                          : 'Dates in UTC (hover for PKT) · hollow candles = median path, dashed = 68% range';
const chart = LW.createChart(el, {
  width: el.clientWidth, height: __HEIGHT__,
  layout: { background: { type: 'solid', color: T.panel }, textColor: T.text, fontFamily: 'Barlow, system-ui, sans-serif' },
  grid: { vertLines: { visible: false }, horzLines: { color: T.grid } },
  rightPriceScale: { borderColor: T.border },
  timeScale: { borderColor: T.border, timeVisible: true, secondsVisible: false, rightOffset: 1, tickMarkFormatter: tick },
  localization: { timeFormatter: full },
  crosshair: { mode: 0 }, handleScroll: false, handleScale: false,
});
const real = chart.addSeries(LW.CandlestickSeries, { upColor: T.panel, downColor: T.down, borderVisible: true, borderUpColor: T.up, borderDownColor: T.down, wickUpColor: T.up, wickDownColor: T.down, priceLineVisible: false });
real.setData(P.candles);
// the path: hollow outlines in the accent, so it can never be mistaken for candles that printed
const path = chart.addSeries(LW.CandlestickSeries, { upColor: 'rgba(0,0,0,0)', downColor: 'rgba(0,0,0,0)', borderVisible: true,
  borderUpColor: T.accent, borderDownColor: T.accent, wickUpColor: T.accent, wickDownColor: T.accent,
  priceLineVisible: false, lastValueVisible: true, title: 'median path' });
path.setData(P.path);
[['bandHigh', '84%'], ['bandLow', '16%']].forEach(([k, label]) => {
  const s = chart.addSeries(LW.LineSeries, { color: T.muted, lineWidth: 1, lineStyle: LW.LineStyle.Dashed, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false, title: label });
  s.setData(P[k]);
});
P.levels.forEach(l => real.createPriceLine({ price: l.price, color: l.color, lineWidth: 1, lineStyle: LW.LineStyle.Dotted, axisLabelVisible: true, title: el.clientWidth < 640 ? '' : l.title }));
chart.timeScale().fitContent();
new ResizeObserver(() => { chart.applyOptions({ width: el.clientWidth }); chart.timeScale().fitContent(); }).observe(el);
})();
</script></body></html>"""


def build_forecast_html(a: CategoryAnalysis, f, dark: bool, height: int = 360, signal: bool = False) -> str:
    p = palette(dark, signal)
    payload = json.dumps(forecast_payload(a, f, dark, signal), separators=(",", ":"))
    return (_FORECAST_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__TEXT__", p["muted"]).replace("__PAYLOAD__", payload))


def render_forecast_chart(a: CategoryAnalysis, f, dark: bool, height: int = 360, signal: bool = False) -> None:
    components.html(build_forecast_html(a, f, dark, height, signal), height=height + 6, scrolling=False)


# ---------- the Quant Forecast chart (Hammad's Section C) ----------
QF_CONTEXT_HOURS = 36        # real hours shown before the plan was made


def _invalidation_prices(inv) -> list[float]:
    if inv is None:
        return []
    if isinstance(inv, dict):
        vals = inv.values()
    elif isinstance(inv, (list, tuple, set)):
        vals = inv
    else:
        vals = [inv]
    out: list[float] = []
    for v in vals:
        fv = _f(v)
        if fv is not None:
            out.append(fv)
    return out


def qf_chart_payload(plan: dict, h1, dark: bool = True, signal: bool = True, now_ms: int | None = None) -> dict:
    """The pure-forecasting chart (Hammad, 28 Oct, revised in message 8): dark, hourly candles up to a
    vertical "now" line, then the forecast as solid green and red 1-hour candles with a faint 68% envelope,
    chop windows as faint background bands, and the invalidation, predicted high, predicted low and air
    pockets as right-axis badges only - no text over the candles. A locked day draws its range so far as
    one grey band to the end of the day.

    Always drawn on the dark signal palette, whatever the page's mode: the chart is the terminal."""
    p = palette(True, True)
    t = h1["timestamp"].astype("int64")
    start = plan["created_ms"] - QF_CONTEXT_HOURS * 3_600_000
    df = h1[(t >= start) & (t <= (now_ms or plan["end_ms"]))]
    candles = [{"time": int(df["timestamp"].iloc[i]) // 1000, "open": _f(df["open"].iloc[i]),
                "high": _f(df["high"].iloc[i]), "low": _f(df["low"].iloc[i]), "close": _f(df["close"].iloc[i])}
               for i in range(len(df))]
    origin = {"time": plan["created_ms"] // 1000, "value": plan["origin"]}
    hours = plan.get("hours") or []
    path = [origin] + [{"time": h["t_ms"] // 1000, "value": h["median"]} for h in hours]
    band_hi = [origin] + [{"time": h["t_ms"] // 1000, "value": h["band_high"]} for h in hours]
    band_lo = [origin] + [{"time": h["t_ms"] // 1000, "value": h["band_low"]} for h in hours]
    # message 8: the path is drawn as solid 1-hour candles; chop windows are faint background bands, and
    # expansion windows carry no box of their own (the candles show the move)
    from core.quant_forecast import projected_candles
    proj = [{"time": c["t_ms"] // 1000, "open": c["open"], "high": c["high"], "low": c["low"], "close": c["close"]}
            for c in projected_candles(plan)]
    boxes = [{"t1": w["start_ms"] // 1000, "t2": w["end_ms"] // 1000, "p1": w["lower"], "p2": w["upper"],
              "kind": w["phase"]} for w in plan.get("windows") or [] if w["phase"] == "chop"]
    lines = []
    if hours:
        ph, pl = plan["projected_high"], plan["projected_low"]
        lines += [{"price": ph["price"], "kind": "high", "color": p["up"], "style": "dotted"},
                  {"price": pl["price"], "kind": "low", "color": p["up"], "style": "dotted"}]
        left = plan["created_ms"] // 1000
        for z in plan.get("liquidation_zones") or []:
            boxes.append({"t1": left, "t2": plan["end_ms"] // 1000, "p1": z["low"], "p2": z["high"],
                          "kind": "liq" if z["oi_surge"] else "lvn"})
            lines.append({"price": round((z["low"] + z["high"]) / 2, 2), "kind": "liq" if z["oi_surge"] else "lvn",
                          "color": p["down"] if z["oi_surge"] else p["muted"], "style": "dotted"})
    elif plan.get("day_range"):
        lo, hi = plan["day_range"]
        boxes.append({"t1": plan["created_ms"] // 1000, "t2": plan["end_ms"] // 1000, "p1": lo, "p2": hi, "kind": "chop"})
        lines += [{"price": hi, "kind": "range", "color": p["muted"], "style": "dotted"},
                  {"price": lo, "kind": "range", "color": p["muted"], "style": "dotted"}]
    lines += [{"price": v, "kind": "invalidation", "color": p["down"], "style": "solid"}
              for v in _invalidation_prices(plan.get("invalidation"))]
    last_real = candles[-1]["time"] if candles else 0
    future = [h["t_ms"] // 1000 for h in hours] or list(range(plan["created_ms"] // 1000 + 3600,
                                                              plan["end_ms"] // 1000 + 1, 3600))
    whitespace = [{"time": s} for s in future if s > last_real]
    now = (now_ms or plan["created_ms"]) // 1000
    return {"theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "candles": candles, "whitespace": whitespace, "path": path, "proj": proj, "bandHigh": band_hi,
            "bandLow": band_lo, "boxes": boxes, "lines": lines, "now": now, "origin": origin["time"]}


_QF_TEMPLATE = (pathlib.Path(__file__).with_name("qf_chart.html")).read_text(encoding="utf-8")


def build_qf_chart_html(plan: dict, h1, dark: bool = True, height: int = 520, signal: bool = True,
                        now_ms: int | None = None) -> str:
    """`dark` and `signal` are accepted for the call sites' sake; the chart is always the dark terminal."""
    if "horizon" in plan and "trajectory" in plan:
        return build_qf_horizon_chart_html(plan, h1, dark, height, signal, now_ms)
    p = palette(True, True)
    payload = json.dumps(qf_chart_payload(plan, h1, True, True, now_ms), separators=(",", ":"))
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", payload))


def render_qf_chart(plan: dict, h1, dark: bool = True, height: int = 520, signal: bool = True,
                    now_ms: int | None = None) -> None:
    if "horizon" in plan and "trajectory" in plan:
        render_qf_horizon_chart(plan, h1, dark, height, signal, now_ms)
        return
    components.html(build_qf_chart_html(plan, h1, dark, height, signal, now_ms), height=height + 6, scrolling=False)


def qf_horizon_chart_payload(sim: dict, frame, dark: bool = True, signal: bool = True,
                             now_ms: int | None = None) -> dict:
    """Serialise a multi-horizon simulation for the existing QF chart shell."""
    p = palette(dark, signal)
    horizon = str(sim.get("horizon") or "")
    active_view = sim.get("active_scenario_view") or {}
    projected_source = active_view or sim
    bar_ms = {
        "4h": 3_600_000,
        "1d": 4 * 3_600_000,
        "1w": 86_400_000,
        "1M": 7 * 86_400_000,
    }.get(horizon, 3_600_000)
    cutoff_ms = int(now_ms or sim.get("created_ms") or 0)
    if frame is None or getattr(frame, "empty", True):
        candles = []
    else:
        df = frame.copy()
        if cutoff_ms:
            df = df[df["timestamp"].astype("int64") + bar_ms <= cutoff_ms]
        df = df.tail(30)
        candles = [
            {"time": int(row["timestamp"]) // 1000,
             "open": _f(row["open"]), "high": _f(row["high"]),
             "low": _f(row["low"]), "close": _f(row["close"])}
            for _, row in df.iterrows()
        ]

    last_real_ms = int(candles[-1]["time"] * 1000) if candles else 0
    last_closed_ms = last_real_ms + bar_ms if last_real_ms else 0
    projection_start_ms = max(cutoff_ms, last_closed_ms)
    if not projection_start_ms:
        projection_start_ms = int(sim.get("created_ms") or 0)
    projection_start = projection_start_ms // 1000
    trajectory = active_view.get("trajectory") or sim.get("trajectory") or []
    timestamps = active_view.get("timestamps") or sim.get("timestamps") or []
    band68_lo = projected_source.get("band68_low") or sim.get("band68_low") or []
    band68_hi = projected_source.get("band68_high") or sim.get("band68_high") or []
    band95_lo = projected_source.get("band95_low") or sim.get("band95_low") or []
    band95_hi = projected_source.get("band95_high") or sim.get("band95_high") or []
    band997_lo = projected_source.get("band997_low") or sim.get("band997_low") or []
    band997_hi = projected_source.get("band997_high") or sim.get("band997_high") or []
    origin_price = float(active_view.get("projection_origin") or sim["origin"])
    path = [{"time": projection_start, "value": origin_price}]
    band68_h = [{"time": projection_start, "value": origin_price}]
    band68_l = [{"time": projection_start, "value": origin_price}]
    band95_h = [{"time": projection_start, "value": origin_price}]
    band95_l = [{"time": projection_start, "value": origin_price}]
    band997_h = [{"time": projection_start, "value": origin_price}]
    band997_l = [{"time": projection_start, "value": origin_price}]
    for i, value in enumerate(trajectory):
        t_ms = int(timestamps[i]) if i < len(timestamps) else projection_start_ms
        if t_ms <= projection_start_ms:
            continue
        t = t_ms // 1000
        path.append({"time": t, "value": float(value)})
        if i < len(band68_hi):
            band68_h.append({"time": t, "value": float(band68_hi[i])})
        if i < len(band68_lo):
            band68_l.append({"time": t, "value": float(band68_lo[i])})
        if i < len(band95_hi):
            band95_h.append({"time": t, "value": float(band95_hi[i])})
        if i < len(band95_lo):
            band95_l.append({"time": t, "value": float(band95_lo[i])})
        if i < len(band997_hi):
            band997_h.append({"time": t, "value": float(band997_hi[i])})
        if i < len(band997_lo):
            band997_l.append({"time": t, "value": float(band997_lo[i])})
    if active_view.get("status", "").upper().startswith("SCENARIO B"):
        active_candles = active_view.get("projected_candles") or []
        band68_h = [
            {"time": int(candle["timestamp_ms"]) // 1000, "value": float(candle["high"])}
            for candle in active_candles if candle.get("timestamp_ms") is not None
        ]
        band68_l = [
            {"time": int(candle["timestamp_ms"]) // 1000, "value": float(candle["low"])}
            for candle in active_candles if candle.get("timestamp_ms") is not None
        ]
        band95_h, band95_l, band997_h, band997_l = [], [], [], []

    lines = []
    high = projected_source.get("projected_high") or {}
    low = projected_source.get("projected_low") or {}
    if high.get("price"):
        lines.append({"price": float(high["price"]), "kind": "high", "color": p["up"],
                      "style": "dotted", "title": "Projected High"})
    if low.get("price"):
        lines.append({"price": float(low["price"]), "kind": "low", "color": p["up"],
                      "style": "dotted", "title": "Projected Low"})
    close = projected_source.get("projected_close") or {}
    if close.get("price") is not None:
        lines.append({"price": float(close["price"]), "kind": "projectedClose",
                      "color": p["accent"], "style": "solid", "title": "Projected Close"})
    inv = active_view.get("invalidation") or sim.get("invalidation") or {}
    if isinstance(inv, dict):
        inv_values = inv.values()
    else:
        inv_values = [inv]
    lines += [{"price": float(v), "kind": "invalidation", "color": p["down"],
               "style": "solid", "title": "Invalidation"}
              for v in inv_values if v is not None]
    target_overlay = active_view.get("chart_target_overlay") or {}
    if target_overlay.get("price") is not None:
        lines.append({
            "price": float(target_overlay["price"]),
            "kind": "exactTarget",
            "color": p["accent"],
            "style": "solid",
            "title": "Exact Target",
        })
    scenario_b_active = active_view.get("status", "").upper().startswith("SCENARIO B")
    if not scenario_b_active and sim.get("sigma3_up") is not None:
        lines.append({"price": float(sim["sigma3_up"]), "kind": "cascade", "color": p["down"], "style": "dotted"})
    if not scenario_b_active and sim.get("sigma3_dn") is not None:
        lines.append({"price": float(sim["sigma3_dn"]), "kind": "cascade", "color": p["down"], "style": "dotted"})

    last_real = candles[-1]["time"] if candles else projection_start
    future = [x["time"] for x in path if x["time"] > last_real]
    projected_candles = [
        {"time": int(c["timestamp_ms"]) // 1000,
         "open": float(c["open"]), "high": float(c["high"]),
         "low": float(c["low"]), "close": float(c["close"]),
         "bullish": bool(c["bullish"]),
         "volLabel": str(c.get("vol_label") or ""),
         "formation": str(c.get("formation") or ""),
         "projectedCloseLabel": str(c.get("projected_close_label") or ""),
         "timePkt": str(c.get("time_pkt") or ""),
         "prime": bool(c.get("is_prime_window")),
         "pivot": bool(c.get("is_pivot_window"))}
        for c in (projected_source.get("projected_candles") or [])
        if int(c.get("timestamp_ms") or 0) > projection_start_ms
    ]
    previous_verdict = sim.get("previous_window_verdict") or {}
    previous_candles = [
        {"time": int(candle["timestamp_ms"]) // 1000,
         "open": float(candle["open"]), "high": float(candle["high"]),
         "low": float(candle["low"]), "close": float(candle["close"])}
        for candle in (previous_verdict.get("projected_candles") or [])
        if candle.get("timestamp_ms") is not None
    ]
    boxes = []
    trade_zones = sim.get("trade_zones") or {}
    structure = str(sim.get("market_structure") or "")
    zone_key = "range" if structure.startswith("CHOPPY") else \
        "support" if structure.endswith("BULLISH)") else "resistance"
    structural_zones = sim.get("structural_zones") or {}
    zone = (active_view.get("trade_zone") if active_view.get("status", "").upper().startswith(
        "SCENARIO B") else None)
    zone = zone or ((sim.get("range_68") or []) if zone_key == "range" else
            structural_zones.get(zone_key) or
            trade_zones.get("long_zone" if zone_key == "support" else "short_zone") or {})
    if zone_key == "range" and len(zone) >= 2:
        zone_low, zone_high = float(zone[0]), float(zone[1])
    else:
        zone_low, zone_high = float(zone.get("low") or 0), float(zone.get("high") or 0)
    if zone_low > 0 and zone_high >= zone_low:
        end_time = (projected_candles[-1]["time"] if projected_candles else
                    (future[-1] if future else projection_start))
        boxes.append({"t1": projection_start, "t2": end_time,
                      "p1": zone_low, "p2": zone_high, "kind": zone_key})
    spot_price = float(sim.get("origin") or 0)
    liq_candidates = [
        z for z in (sim.get("liquidation_zones") or [])
        if z.get("oi_surge") and z.get("low") is not None and z.get("high") is not None
        and spot_price > 0
        and abs((float(z["low"]) + float(z["high"])) / 2 - spot_price) / spot_price <= 0.05
    ]
    if liq_candidates:
        magnet = min(liq_candidates,
                     key=lambda z: abs((float(z["low"]) + float(z["high"])) / 2 -
                                       float(sim.get("origin") or 0)))
        magnet_price = (float(magnet["low"]) + float(magnet["high"])) / 2
        lines.append({"price": magnet_price, "kind": "primaryLiqMagnet",
                      "color": p["down"], "style": "dotted",
                      "title": f"Primary Liq Magnet ${magnet_price:,.0f}"})
    dealer_levels = [
        {"price": float(level["price"]), "title": str(level.get("label") or "Dealer level"),
         "color": p["down"] if level.get("side") == "above" else p["up"]}
        for level in (sim.get("level_odds") or [])
        if level.get("label") in ("Call Wall", "Put Wall", "Zero Gamma Flip")
        and level.get("price") is not None
    ][:3]
    return {"theme": {k: p[k] for k in ("panel", "border", "grid", "text", "muted", "accent", "up", "down", "now")},
            "horizon": horizon,
            "candles": candles, "whitespace": [{"time": t} for t in future],
            "path": path,
            "bandHigh": band68_h, "bandLow": band68_l,
            "band95High": band95_h, "band95Low": band95_l,
            "band997High": band997_h, "band997Low": band997_l,
            "projectedCandles": projected_candles,
            "previousWindow": {
                "candles": previous_candles,
                "met": bool(previous_verdict.get("met")),
                "label": "✓ MET" if previous_verdict.get("met") else "✗ MISSED",
                "closeTime": int(previous_verdict.get("window_close_ms") or 0) // 1000,
                "closePrice": (previous_verdict.get("outcome") or {}).get("close"),
            } if previous_candles else None,
            "dealerLevels": dealer_levels,
            "boxes": boxes, "lines": lines,
            "projectedOnly": False,
            "now": cutoff_ms // 1000 if cutoff_ms else projection_start,
            "origin": projection_start}


def build_qf_horizon_chart_html(sim: dict, frame, dark: bool = True, height: int = 520,
                                signal: bool = True, now_ms: int | None = None) -> str:
    p = palette(dark, signal)
    payload = json.dumps(qf_horizon_chart_payload(sim, frame, dark, signal, now_ms), separators=(",", ":"))
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", payload))


def render_qf_horizon_chart(sim: dict, frame, dark: bool = True, height: int = 520,
                            signal: bool = True, now_ms: int | None = None) -> None:
    components.html(build_qf_horizon_chart_html(sim, frame, dark, height, signal, now_ms),
                    height=height + 24, scrolling=False)


def build_qf_projected_candles_chart_html(sim: dict, frame, dark: bool = True, height: int = 420,
                                          signal: bool = True, now_ms: int | None = None) -> str:
    payload = qf_horizon_chart_payload(sim, frame, dark, signal, now_ms)
    payload["projectedOnly"] = True
    p = palette(dark, signal)
    text = json.dumps(payload, separators=(",", ":"))
    return (_QF_TEMPLATE.replace("__LIB__", LIGHTWEIGHT_CHARTS_URL).replace("__HEIGHT__", str(height))
            .replace("__PANEL__", p["panel"]).replace("__PAYLOAD__", text))


def render_qf_projected_candles_chart(sim: dict, frame, dark: bool = True, height: int = 420,
                                      signal: bool = True, now_ms: int | None = None) -> None:
    components.html(build_qf_projected_candles_chart_html(sim, frame, dark, height, signal, now_ms),
                    height=height + 24, scrolling=False)
