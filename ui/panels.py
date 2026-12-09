"""Panel builders: pure HTML functions plus thin Streamlit renderers."""
from __future__ import annotations

import html
import json
import math
from datetime import datetime, timedelta, timezone

import streamlit as st

from core.data.types import MarketSnapshot
from core.indicators.category import CategoryAnalysis
from core.indicators.trade_map import TradeMap
from ui.theme import CORNERS, card_html, chip, fmt_num, fmt_pct, palette, tone_for_direction


def render(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _li(items: list[str]) -> str:
    """A list the way the design sets one: a dash per line, no bullets."""
    return "".join(f"<p class='ti-dash'>— {html.escape(str(i))}</p>" for i in items) if items else ""


def _kv(label: str, value: str, cls: str = "") -> str:
    """A labelled figure: small uppercase label over a condensed value. `value` is already escaped."""
    return (f"<div class='ti-kv'><span class='ti-label'>{html.escape(label)}</span>"
            f"<span class='ti-kv-v {cls}'>{value}</span></div>")


def _bar(pct, tone: str = "") -> str:
    p = 0 if pct is None else max(0, min(100, round(float(pct))))
    return f"<div class='ti-bar {tone}'><div style='width:{p}%'></div></div>"


def section_head_html(kicker: str, title: str | None = None) -> str:
    """A section opener: a steel kicker on a hairline rule, then the section's own heading."""
    out = f"<div class='ti-section'><span class='ti-kicker'>{html.escape(kicker)}</span><div class='ti-rule'></div></div>"
    return out + (f"<h2 class='ti-h2'>{html.escape(title)}</h2>" if title else "")


def _liq_kpi(l) -> dict:
    if not l.available or not l.total_usd:
        return {"label": "Liq 24h", "value": "—", "delta": None, "tone": None}
    share = (l.long_usd or 0.0) / l.total_usd * 100.0
    tone = "down" if share >= 60 else "up" if share <= 40 else None
    return {"label": "Liq 24h", "value": fmt_num(l.total_usd / 1e6, 0, "$", "M"), "delta": f"{share:.0f}% longs", "tone": tone}


def _taker_kpi(flow) -> dict:
    """Net taker delta over the last 24 completed hours: who has been paying the spread."""
    df = (flow.frames.get("1h") if getattr(flow, "available", False) else None)
    if df is None or len(df) < 25:
        return {"label": "Taker delta 24h", "value": "—", "delta": "no taker feed", "tone": None}
    net = float(df["delta"].iloc[-25:-1].sum())           # the newest hour is still forming
    side = "buyers paying" if net > 0 else "sellers paying" if net < 0 else "balanced"
    return {"label": "Taker delta 24h", "value": f"{net:+,.0f} BTC", "delta": side,
            "tone": "up" if net > 0 else "down" if net < 0 else None}


def _window_kpis(w: dict) -> list[dict]:
    """Open interest, liquidations, taker delta and max pain over the desk's own window
    (core.indicators.desk_derivs): the strip used to show the 24h snapshot and the biggest expiry on every desk."""
    ois = w.get("open_interest") or []
    o = ois[-1] if ois else {}
    oi = {"label": f"OI {o.get('over', '')}".strip(), "value": fmt_pct(o.get("change_pct"), 1),
          "delta": f"{fmt_num(o.get('now_btc'), 0)} BTC" if o.get("now_btc") else None,
          "tone": "up" if (o.get("change_pct") or 0) >= 0 else "down"}
    lq = w.get("liquidations") or {}
    total = (lq.get("longs_usd") or 0) + (lq.get("shorts_usd") or 0)
    share = (lq.get("longs_usd") or 0) / total * 100 if total else None
    liq = {"label": f"Liq {lq.get('over', '')}".strip(), "value": fmt_num(total / 1e6, 1, "$", "M") if total else "—",
           "delta": f"{share:.0f}% longs" if share is not None else None,
           "tone": ("down" if share >= 60 else "up" if share <= 40 else None) if share is not None else None}
    td = w.get("taker_delta") or {}
    net = td.get("delta_btc")
    taker = {"label": f"Taker delta {td.get('over', '')}".strip(),
             "value": f"{net:+,.0f} BTC" if net is not None else "—",
             "delta": ("buyers paying" if net > 0 else "sellers paying" if net < 0 else "balanced") if net is not None
             else "no taker feed", "tone": ("up" if net > 0 else "down" if net < 0 else None) if net is not None else None}
    mp = w.get("max_pain") or {}
    pain = {"label": "Max pain", "value": fmt_num(mp.get("price"), 0, "$"), "delta": mp.get("expiry"), "tone": None}
    return [oi, liq, taker, pain]


def kpis_for(a: CategoryAnalysis, m: MarketSnapshot, window: dict | None = None) -> list[dict]:
    """The desk's number strip. With `window` (the desk's own-window derivatives) the open interest,
    liquidations, taker delta and max pain are read over that window, labelled with it."""
    f, s, o = m.futures, m.sentiment, m.options
    rsi_last = float(a.rsi.dropna().iloc[-1]) if a.rsi.notna().any() else None
    pc = a.price_change_24h_pct
    strip = _kpis_24h(a, m, f, s, o, rsi_last, pc)
    if window:
        oi, liq, taker, pain = _window_kpis(window)
        swap = {"OI 24h": oi, "Liq 24h": liq, "Taker delta 24h": taker, "Max pain": pain}
        strip = [swap.get(k["label"], k) for k in strip]
    return strip


def _kpis_24h(a, m, f, s, o, rsi_last, pc) -> list[dict]:
    return [
        {"label": "Price", "value": fmt_num(a.price, 0, "$"), "delta": (fmt_pct(pc) + " 24h") if pc is not None else None,
         "tone": "up" if (pc or 0) >= 0 else "down"},
        {"label": "Direction now", "value": a.direction.direction, "delta": f"confidence {a.direction.confidence:.0%}", "tone": tone_for_direction(a.direction.direction)},
        {"label": "RSI 14", "value": fmt_num(rsi_last, 0), "delta": a.ema.state + " EMA stack", "tone": {"BULL": "up", "BEAR": "down"}.get(a.ema.state)},
        {"label": "ATR %", "value": fmt_num(a.vol.atr_pct, 2, suffix="%"), "delta": a.vol.regime + " regime", "tone": "warn" if a.vol.regime == "HIGH" else None},
        {"label": "Funding", "value": fmt_pct(f.funding_rate * 100, 4) if f.funding_rate is not None else "—",
         "delta": (f"7d {fmt_pct(f.funding_7d_mean * 100, 4)}" if f.funding_7d_mean is not None else None), "tone": None},
        {"label": "OI 24h", "value": fmt_pct(f.oi_change_24h_pct, 1), "delta": (fmt_num(f.open_interest_usd / 1e9, 2, "$", "B") if f.open_interest_usd else None),
         "tone": "up" if (f.oi_change_24h_pct or 0) >= 0 else "down"},
        {"label": "Long/Short", "value": fmt_num(f.long_short_ratio, 2), "delta": (f"taker {fmt_num(f.taker_buy_sell_ratio, 2)}" if f.taker_buy_sell_ratio else None), "tone": None},
        _liq_kpi(m.liquidations),
        _taker_kpi(getattr(m, "taker_flow", None)),
        {"label": "Max pain", "value": fmt_num(o.max_pain, 0, "$"), "delta": o.max_pain_expiry, "tone": None},
        {"label": "Fear & Greed", "value": fmt_num(s.fear_greed, 0), "delta": s.classification, "tone": None},
    ]


def direction_html(a: CategoryAnalysis) -> str:
    d = a.direction
    body = f"<p><strong>{d.direction}</strong> · confidence {d.confidence:.0%} · {a.chart_tf} chart, {a.context_tf} context"
    if a.ctx_ema:
        body += f" ({a.ctx_ema.state} on {a.context_tf})"
    body += "</p>"
    body += f"<p>Anchor {fmt_num(d.anchor, 0, '$')} · Invalidation {fmt_num(d.invalidation, 0, '$')}</p>"
    body += f"<p class='muted'>Flips if: {html.escape(d.flips_if)}</p>"
    body += _li(d.drivers)
    return card_html("Market direction", body, tone_for_direction(d.direction))


CANDLE_WORD = {"1h": "1h", "4h": "4h", "1d": "daily", "1w": "weekly"}
HORIZON_WORD = {"next 4h": "next 4 hours", "next 24h": "next 24 hours"}


def _times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def _conf_word(c: float) -> str:
    # a directional call needs |score| > 0.15, so the bands start there
    return "Very strong" if c >= 0.85 else "Strong" if c >= 0.60 else "Moderate" if c >= 0.35 else "Slight"


def layman_lines(a: CategoryAnalysis) -> list[tuple[str, str]]:
    """The read in everyday words: what is happening, the levels that matter, what changes the view, and
- only when one applies - what else is worth noting. Built only from the deterministic analysis; the
    jargon and the exact numbers (EMA stack, confidence %, 2-sigma band, upcoming Fibonacci zones) stay in
    the detail cards below."""
    d, v, s = a.direction, a.vol, a.squeeze
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    sups = sorted((l for l in a.levels if l.kind == "support"), key=lambda l: -l.price)
    res = sorted((l for l in a.levels if l.kind == "resistance"), key=lambda l: l.price)
    sup, nxt, ceil = (sups[0] if sups else None), (sups[1] if len(sups) > 1 else None), (res[0] if res else None)
    chart = {"1d": "daily chart", "1w": "weekly chart"}.get(a.chart_tf, f"{a.chart_tf} chart")
    candle = CANDLE_WORD.get(a.chart_tf, a.chart_tf)
    price = money(a.price)

    if d.direction in ("BULLISH", "BEARISH"):
        now = (f"{_conf_word(d.confidence)} lean {'higher' if d.direction == 'BULLISH' else 'lower'}. "
               f"BTC is {price} on the {chart}.")
    elif sup and ceil:
        now = f"No clear side. BTC is {price} on the {chart}, stuck between its floor and ceiling."
    else:
        now = f"No clear side. BTC is {price} on the {chart}, with mixed signals."

    if sup and ceil:
        levels = (f"Floor {money(sup.price)} (held {_times(sup.touches)}), "
                  f"ceiling {money(ceil.price)} (rejected {_times(ceil.touches)}).")
    elif sup:
        levels = f"Floor {money(sup.price)} (held {_times(sup.touches)}); no clear ceiling above."
    elif ceil:
        levels = f"No clear floor below; ceiling {money(ceil.price)} (rejected {_times(ceil.touches)})."
    else:
        levels = ""
    if v.exp_low and v.exp_high:
        horizon = HORIZON_WORD.get(v.horizon_label, v.horizon_label)
        span = f"{money(v.exp_low)} to {money(v.exp_high)}"
        levels += " " + {"HIGH": f"Range for the {horizon}, wider than usual: {span}.",
                         "LOW": f"Range for the {horizon}, tighter than usual: {span}."}.get(
            v.regime, f"Normal range for the {horizon} (where it ends two times in three): {span}.")
    elif not levels:
        levels = "Not enough history yet for levels or a range."
    if not (sup or ceil) and v.exp_low and v.exp_high:
        levels = "No clear floor or ceiling nearby. " + levels.strip()
    levels = levels.strip()

    if d.direction == "BEARISH" and d.invalidation is not None:
        change = f"A {candle} close above {money(d.invalidation)}, or the moving averages turning up, flips this higher."
        if sup and nxt:
            change += f" Losing {money(sup.price)} opens the way toward {money(nxt.price)}."
        elif sup and v.exp_low:
            change += f" Losing {money(sup.price)} opens the way toward the range low, {money(v.exp_low)}."
        elif sup:
            change += f" Losing {money(sup.price)} leaves no clear floor beneath."
        else:
            change += " There is no clear floor beneath to lean on."
    elif d.direction == "BULLISH" and d.invalidation is not None:
        # the bullish invalidation sits half an ATR under the floor - a few hundred dollars on the 1h chart,
        # thousands on the weekly - so the floor is named rather than called "just under"
        under = f" (under the {money(sup.price)} floor)" if sup and sup.price > d.invalidation else ""
        change = (f"A {candle} close below {money(d.invalidation)}{under}, or the moving averages "
                  "turning down, flips this lower.")
    elif d.direction in ("BULLISH", "BEARISH"):
        change = (f"The moving averages turning the other way flips this. No clear "
                  f"{'floor' if d.direction == 'BULLISH' else 'ceiling'} nearby to anchor it.")
    elif sup and ceil:
        change = (f"A {candle} close below {money(sup.price)} tilts it lower, above {money(ceil.price)} higher, "
                  "if the moving averages agree.")
    elif sup:
        change = f"A {candle} close below {money(sup.price)} tilts it lower, if the moving averages agree."
    elif ceil:
        change = f"A {candle} close above {money(ceil.price)} tilts it higher, if the moving averages agree."
    else:
        change = "A clean break either way, backed by the moving averages, picks a side."

    notes: list[str] = []
    rsi_last = float(a.rsi.dropna().iloc[-1]) if a.rsi.notna().any() else None
    if rsi_last is not None and rsi_last >= 70:
        notes.append(f"RSI {rsi_last:.0f}, overbought, the move is stretched")
    elif rsi_last is not None and rsi_last <= 30:
        notes.append(f"RSI {rsi_last:.0f}, oversold, the drop is stretched")
    # The Fibonacci "reversal window" used to be told here. Tested on a year of hourly candles it timed turns
    # no better than a random hour (core.indicators.turn_window), so it stays on its card as a drawing and
    # the timing a reader is told comes from the measured turning window in the summary box instead.
    if a.patterns:
        p0 = a.patterns[0]
        name = p0.name.lower()
        art = "an" if name[:1] in "aeiou" else "a"          # "an inverse head and shoulders"
        if p0.status == "confirmed":
            notes.append(f"{art} {name} just confirmed, {p0.bias}" + (f", pointing to {money(p0.target)}" if p0.target else ""))
        elif p0.bias == "neutral":
            notes.append(f"{art} {name} is forming, neutral until it breaks")
        else:
            notes.append(f"{art} {name} is forming, {p0.bias}"
                         + (f", a break of {money(p0.breakout)} points to {money(p0.target)}"
                            if p0.breakout and p0.target else ""))
    if a.divergences:
        dv = next((x for x in a.divergences if x.status == "confirmed"), a.divergences[0])
        if dv.kind == "hidden":
            notes.append(f"a hidden {dv.direction} divergence favours the current trend continuing ({dv.status})")
        else:
            swing = "higher high" if dv.direction == "bearish" else "lower low"
            notes.append(f"price made a {swing} without momentum behind it ({dv.status} {dv.direction} divergence)")
    if s.score is not None and s.score >= 40 and s.direction in ("LONG_SQUEEZE", "SHORT_SQUEEZE"):
        crowd = "heavily crowded" if s.score >= 70 else "crowded"
        notes.append(f"{crowd} longs ({s.score}/100) raise the odds of a sharp shakeout lower"
                     if s.direction == "LONG_SQUEEZE" else
                     f"{crowd} shorts ({s.score}/100) raise the odds of a sharp pop higher")

    lines = [("What's happening", now), ("Levels that matter", levels), ("What changes the view", change)]
    if notes:
        text = "; ".join(notes)
        lines.append(("Also worth noting", text[0].upper() + text[1:] + "."))
    return lines


def layman_html(a: CategoryAnalysis) -> str:
    """Plain-English summary built only from the deterministic analysis."""
    # text nodes only, so quotes need no escaping ("What's happening" stays readable in the source)
    rows = "".join(f"<p><strong>{html.escape(k, quote=False)}:</strong> {html.escape(t, quote=False)}</p>"
                   for k, t in layman_lines(a))
    return f"<div class='ti-read'><span class='ti-kicker'>Plain-English read</span>{rows}</div>"


def _ago(delta_ms: int) -> str:
    mins = max(0, int(delta_ms // 60_000))
    if mins < 60:
        return f"{mins}m"
    hours, mins = divmod(mins, 60)
    if hours < 48:
        return f"{hours}h {mins:02d}m"
    return f"{hours // 24}d {hours % 24}h"


TRIGGERS_WATCHED = ("funding flip · OI ±5% · long/short crosses 1.0 · squeeze ≥ 60 · close past invalidation · "
                    "Director trap change · macro event within 24h · stale anchor")


def anchored_direction_html(a: CategoryAnalysis, v, now_ms: int) -> str:
    """Anchored verdict card: the displayed direction holds until a trigger fires."""
    an = v.anchored
    tone = tone_for_direction(an.direction)
    body = (f"<div class='ti-dir {tone}'>{DIR_GLYPH.get(an.direction, '◆')} {an.direction}</div>"
            f"<p>Confidence {an.confidence:.0%} · anchored {_ago(now_ms - v.since_ms)} ago "
            f"at {fmt_num(an.price, 0, '$')} · {a.chart_tf} chart</p>"
            f"<div class='ti-bar {tone}'><div style='width:{round(an.confidence * 100)}%'></div></div>")
    if v.unconfirmed:
        body += (f"<p><span class='ti-chip warn'>live read {html.escape(v.live.direction)} ({v.live.confidence:.0%})</span> "
                 f"unconfirmed until a trigger fires</p>")
    else:
        # same side, different strength: without this the strip's "confidence 12%" and this card's 3% read
        # as two answers to one question
        body += (f"<p class='muted'>Live read now: {html.escape(v.live.direction)} {v.live.confidence:.0%}. "
                 "The anchored call holds until a re-anchor trigger fires.</p>")
    if v.changed and v.triggers_fired and v.triggers_fired != ["initial"]:
        body += f"<p class='muted'>Re-anchored now on: {html.escape(', '.join(v.triggers_fired))}</p>"
    body += (f"<div class='ti-pair'><div><span class='ti-label'>Anchor</span><span class='ti-pair-v'>"
             f"{fmt_num(an.anchor, 0, '$')}</span></div><div><span class='ti-label'>Invalidation</span>"
             f"<span class='ti-pair-v down'>{fmt_num(an.invalidation, 0, '$')}</span></div></div>")
    body += f"<span class='ti-label'>Flips if</span><p>{html.escape(an.flips_if)}</p>"
    body += f"<span class='ti-label'>Drivers, as read when anchored</span>" + _li(an.drivers)
    body += ("<details class='ti-triggers'><summary>Show the eight re-anchor triggers</summary><div class='ti-tags'>"
             + "".join(chip(t.strip(), "neutral-fill") for t in TRIGGERS_WATCHED.split("·"))
             + f"</div><p class='muted'>Triggers watched: {TRIGGERS_WATCHED}</p></details>")
    return card_html("Market direction · anchored", body, tone)


def weekend_html(w) -> str | None:
    """His weekend microstructure modifier, flagged at the top of every desk while it applies."""
    if w.phase == "weekday":
        return None
    title = "Weekend tape" if w.active else "Weekend tape ahead"
    return card_html(title, f"<p>{html.escape(w.note)}</p>", "warn")


def anomaly_trap_html(t) -> str:
    """His Section 5.3 on the desk: the named trap, its ingredients, and what price and the flow are doing."""
    ing = " + ".join((t.mood,) + tuple(t.crowd))
    body = (f"<p><strong>{html.escape(ing)}</strong></p>"
            f"<p>{html.escape(t.candle)}; {html.escape(t.flow)}.</p>"
            f"<p class='muted ti-note'>Positioning read against the candle. SET means the order flow already disagrees "
            f"with the crowd; FORMING means the crowd is there but the flow has not turned. Contrarian by design: "
            f"the {html.escape(t.trapped)} are the crowd that gets forced out, so this leans "
            f"{'higher' if t.side == 'LONG' else 'lower'}. Not trading advice.</p>")
    return card_html(f"Anomaly trap · {t.name} · {t.status.upper()}", body, "up" if t.side == "LONG" else "down")


def early_warning_html(ws) -> str | None:
    if not ws:
        return None
    body = ""
    for w in ws:
        body += (f"<div class='ti-early-row'><span class='ti-early-title'>Early warning · "
                 f"{html.escape(w.kind.replace('_', ' '))}</span><strong>{html.escape(w.level)}</strong></div>"
                 + "<div class='ti-early-drivers'>" + "".join(f"<span>— {html.escape(d)}</span>" for d in w.drivers) + "</div>")
    return f"<div class='ti-early blueprint ti-card warn'>{CORNERS}{body}</div>"


def _rate_rows(d: dict, chance: bool = False) -> str:
    rows = ""
    for k, h in sorted(d.items()):
        rate = f"{h.rate:.0%}" if h.rate is not None else "—"
        flag = " (small sample)" if h.small else ""
        ch = getattr(h, "chance", None)
        extra = (f"<td>{ch:.0%}</td>" if ch is not None else "<td>—</td>") if chance else ""
        rows += f"<tr><td>{html.escape(str(k))}</td><td>{rate}</td>{extra}<td>{h.hits}/{h.n}{html.escape(flag)}</td></tr>"
    return rows


def accuracy_html(s: dict) -> str:
    if not s.get("total_scored"):
        body = ("<p class='muted'>No scored calls yet. Direction calls score once their horizon elapses "
                "(Live 1h, Intraday 24h, Weekly 7d, Monthly 30d); Director reports score at 24h and 7d. "
                f"Open calls waiting: {s.get('open_calls', 0)}.</p>")
        return card_html("Accuracy ledger", body)
    body = ("<p>Direction calls by category</p><table><tr><th>Category</th><th>Hit rate</th><th>Chance</th><th>Hits / n</th></tr>"
            + _rate_rows(s["by_category"], chance=True) + "</table>"
            "<p class='muted'>Chance is what a coin flip would score under the same rule: a directional call counts "
            "only when price moves more than a quarter of the desk's sigma its way, a neutral one only when it stays "
            "within half a sigma. Read the hit rate against it, not against 50%.</p>")
    if s["by_classification_24h"]:
        body += "<p>Director classification, 24h</p><table><tr><th>Class</th><th>Hit rate</th><th>Hits / n</th></tr>" + _rate_rows(s["by_classification_24h"]) + "</table>"
    if s["by_classification_7d"]:
        body += "<p>Director classification, 7d</p><table><tr><th>Class</th><th>Hit rate</th><th>Hits / n</th></tr>" + _rate_rows(s["by_classification_7d"]) + "</table>"
    recent = [f"{c['category']} {c['direction']} @ {c['price']:,.0f} → {c['realised_pct']:+.2f}% ({'hit' if c['hit'] else 'miss'})" for c in s["recent_calls"][:10]]
    if recent:
        body += "<p>Recent scored calls</p>" + _li(recent)
    body += f"<p class='muted'>Open calls waiting: {s.get('open_calls', 0)}. Samples under 10 are indicative only.</p>"
    return card_html("Accuracy ledger", body)


def _utc(ms: int | None) -> str:
    from core.trades import fmt_when
    return fmt_when(int(ms)) if ms else "—"


def _bars(n: int | None) -> str:
    if n is None:
        return ""
    if n == 0:
        return "this bar"
    return f"in {n} bar{'s' if n != 1 else ''}" if n > 0 else f"{-n} bar{'s' if n != -1 else ''} ago"


def fib_html(a: CategoryAnalysis) -> str:
    """Fibonacci time zones and retracement levels, shown as a drawing only.

    The time zones were tested and did not time turns, so nothing here is worded as a call: no "next
    reversal window", no "confluence building", no open-window banner. The zones are listed as dates and
    the two swings the card uses are named apart - the time zones count from the last short swing, the
    retracement is drawn on the larger leg - because side by side they read as one contradictory swing."""
    f, fr = a.fib, a.fib_retr
    title = "Fibonacci time · drawing only, no timing edge"
    if f is None:
        return card_html(title, "<p class='muted'>Not enough history for Fibonacci time zones.</p>")
    body = ("<p class='muted ti-note'>Tested on a year of hourly BTC candles, these time zones did not time "
            "turns (a turn within two hours 17.3% of the time, against 18.7% for any hour). Shown as a drawing "
            "only; for timing, see the turning window in the summary at the foot of this desk.</p>")
    if f.upcoming:
        body += ("<span class='ti-label'>Time zones ahead (drawing)</span><div class='ti-rows muted'>" + "".join(
            f"<div class='ti-row3'><span>F{z.k}</span><span>{_utc(z.timestamp_ms)}</span>"
            f"<span>{_bars(z.bars_from_now)}</span></div>" for z in f.upcoming) + "</div>")
    body += (f"<p class='muted ti-note'>Time zones count from the last short swing: {f.anchor_kind} "
             f"{fmt_num(f.anchor_price, 0, '$')} ({_utc(f.anchor_ms)}) to {f.anchor2_kind} "
             f"{fmt_num(f.anchor2_price, 0, '$')} ({_utc(f.anchor2_ms)}), one unit = {f.unit_bars} bars.</p>")
    if fr is not None:
        body += (f"<span class='ti-label'>Price retracement of the larger {fr.leg} leg, {fmt_num(fr.low, 0, '$')} – "
                 f"{fmt_num(fr.high, 0, '$')}</span><div class='ti-grid3'>"
                 + "".join(_kv(str(r), fmt_num(fr.levels[r], 0, '$')) for r in (0.382, 0.5, 0.618)) + "</div>")
    return card_html(title, body, "neutral")


def patterns_html(a: CategoryAnalysis) -> str:
    if not a.patterns:
        return card_html("Chart patterns", "<p class='muted'>No clean pattern in the last 120 bars.</p>")
    body, tone = "", "neutral"
    for p in a.patterns:
        bias_tone = {"bullish": "up", "bearish": "down"}.get(p.bias, "")
        body += (f"<div class='ti-h3'>{html.escape(p.name)}</div>"
                 f"<div class='ti-tags'>{chip(p.status, 'outline')}{chip(p.bias, bias_tone)}</div>"
                 f"<p class='muted'>Confidence {p.confidence:.0%}"
                 + (f" · apex {_bars(p.apex_bars)}" if p.apex_bars else "") + "</p>")
        body += "<div class='ti-grid3'>" + "".join(
            _kv(label, fmt_num(v, 0, "$") if v is not None else "—")
            for label, v in (("Breakout", p.breakout), ("Target", p.target), ("Invalidation", p.invalidation))) + "</div>"
        if p.note:
            body += f"<p class='muted'>{html.escape(p.note)}</p>"
        if tone == "neutral":
            tone = tone_for_direction({"bullish": "BULLISH", "bearish": "BEARISH"}.get(p.bias, ""))
    return card_html("Chart patterns", body, tone)


def divergence_html(a: CategoryAnalysis) -> str:
    rsi_last = float(a.rsi.dropna().iloc[-1]) if a.rsi.notna().any() else None
    foot = (f"<div class='ti-foot'>{_kv('RSI 14', fmt_num(rsi_last, 0), 'big')}</div>")
    if not a.divergences:
        return card_html("RSI divergence", "<p class='muted'>No RSI divergence in the last 60 bars.</p>" + foot)
    body, tone = "", "neutral"
    for d in a.divergences:
        p1, p2 = d.price_points
        cls = "up" if d.direction == "bullish" else "down"
        body += (f"<div class='ti-h3 {cls}'>{html.escape(d.label)}</div>"
                 f"<div class='ti-tags'>{chip(d.status, 'outline')}</div>"
                 f"<p>Price {p1[1]:,.0f} → {p2[1]:,.0f} · RSI {d.rsi_points[0][1]:.0f} → {d.rsi_points[1][1]:.0f}</p>")
        if d.status == "forming":
            tone = "warn"
        elif tone == "neutral":
            tone = cls
    return card_html("RSI divergence", body + foot, tone)


def volatility_html(a: CategoryAnalysis) -> str:
    v, s = a.vol, a.squeeze
    body = (f"<div class='ti-split'><span class='ti-h3'>{html.escape(v.regime)} regime</span>"
            f"<span>ATR {fmt_num(v.atr, 0, '$')} · {fmt_num(v.atr_pct, 2, suffix='%')}</span></div>")
    body += "<div class='ti-rows'>"
    body += (f"<div class='ti-split'><span class='ti-label'>68% range, {html.escape(v.horizon_label)}</span>"
             f"<span><strong>{fmt_num(v.exp_low, 0, '$')} – {fmt_num(v.exp_high, 0, '$')}</strong> "
             f"<span class='muted'>±{fmt_num(v.sigma_pct, 2, suffix='%')}</span></span></div>")
    body += (f"<div class='ti-split'><span class='ti-label'>2σ band, 20-bar</span>"
             f"<span><strong>{fmt_num(v.sigma2_dn, 0, '$')} – {fmt_num(v.sigma2_up, 0, '$')}</strong> "
             f"<span class='muted'>mean {fmt_num(v.mean20, 0, '$')}</span></span></div></div>")
    if s.score is None:
        body += "<p class='muted'>Squeeze risk: futures data unavailable.</p>"
    else:
        hot = s.score >= 60
        body += (f"<div class='ti-split'><span class='ti-label'>Squeeze risk · {html.escape(s.direction.replace('_', ' ').lower())}</span>"
                 f"<strong>{s.score}/100</strong></div>" + _bar(s.score, "warn" if hot else "") + _li(s.drivers))
    tone = "warn" if (s.score or 0) >= 60 or v.regime == "HIGH" else "neutral"
    return card_html("Volatility · positioning", body, tone)


def squeeze_banner_html(a: CategoryAnalysis) -> str | None:
    s = a.squeeze
    if s.score is None or s.score < 60:
        return None
    return card_html(f"Early warning: {s.direction.replace('_', ' ')} risk {s.score}/100", _li(s.drivers), "warn")


def agent_summary_html(a: CategoryAnalysis, report) -> str:
    """Director's per-category paragraph when a report exists; otherwise the Phase-1 placeholder."""
    if report is not None and report.director is not None:
        text = report.director.category_summaries.get(a.key)
        if text:
            return (f"<div class='ti-head-summary'><span class='ti-kicker'>Head-agent summary</span>"
                    f"<p>{html.escape(text)}</p><span class='muted'>Director verdict: "
                    f"{report.director.trap_classification.replace('_', ' ').lower()} · report "
                    f"{html.escape(report.report_id)} · {_utc(int(report.generated_at.timestamp() * 1000))}</span></div>")
    return agent_placeholder_html(a)


def report_stats_html(report) -> str:
    ok = sum(1 for r in report.runs if r.ok)
    models = sorted({r.model for r in report.runs})
    cost = f"${report.total_cost_usd:.4f}" if report.total_cost_usd is not None else "not reported (free tier)"
    bits = [f"provider {report.provider}", f"models {', '.join(models)}", f"agents {ok}/{len(report.runs)} ok",
            f"tokens {report.total_tokens:,}", f"cost {cost}", f"wall {report.wall_time_s:.0f}s",
            f"generated {_utc(int(report.generated_at.timestamp() * 1000))}"]
    if report.failed_agents:
        bits.append("failed: " + ", ".join(report.failed_agents))
    return "<div class='ti-tags'>" + "".join(chip(b, "down" if b.startswith("failed") else "neutral-fill")
                                             for b in bits) + "</div>"


CLASS_WORDS = {"BULL_TRAP": "Bull trap", "BEAR_TRAP": "Bear trap", "NO_TRAP": "No trap", "RANGE_TRAP": "Range trap"}


def director_html(report) -> str:
    """The Director's call: the classification and why, the weighted scenarios, and the trade plan."""
    d = report.director
    if d is None:
        return card_html("Director report", "<p class='muted'>The Director did not answer in this run; the "
                                             "specialist briefs below are all there is.</p>", "warn")
    scen = "".join(
        f"<div class='ti-scen'><div class='ti-split'><span>{html.escape(x.name)}</span><strong>{x.probability:.0f}%</strong></div>"
        f"{_bar(x.probability)}<p class='muted'>{html.escape(x.path)} · invalidated if {html.escape(x.invalidation)}</p></div>"
        for x in sorted(d.scenarios, key=lambda x: -x.probability))
    tp = d.trade_plan
    plan = (f"<p>{html.escape(tp.new_entry_conditions)}</p>"
            "<div class='ti-grid4'>" + _kv("Stop loss", html.escape(tp.stop_loss)) + _kv("Sizing", html.escape(tp.position_sizing))
            + _kv("Max leverage", html.escape(tp.max_leverage))
            + _kv("Existing positions", html.escape(tp.existing_position_management)) + "</div>")
    if tp.take_profit_ladder:
        plan += "<span class='ti-label'>Take-profit ladder</span>" + _li(tp.take_profit_ladder)
    if tp.time_rules:
        plan += "<span class='ti-label'>Time rules</span>" + _li(tp.time_rules)
    plan += horizon_block_html(d)
    tone = {"BULL_TRAP": "down", "BEAR_TRAP": "up", "RANGE_TRAP": "warn"}.get(d.trap_classification, "neutral")
    body = (f"<div class='ti-two'><div><span class='ti-label'>Trap classification</span>"
            f"<div class='ti-verdict xl'>{CLASS_WORDS.get(d.trap_classification, d.trap_classification)}</div>"
            f"<p class='ti-sum-p'>{html.escape(d.executive_summary)}</p><p class='muted'>{html.escape(d.classification_rationale)}</p></div>"
            f"<div><span class='ti-label'>Probability-weighted scenarios</span>{scen}</div></div>"
            f"<div class='ti-foot'><span class='ti-label'>Trade plan</span>{plan}</div>")
    return card_html(f"Report {report.report_id}", body, tone)


HORIZON_WORDS = {"tactical": ("tactical, inside the day", "up"), "reaches_beyond": ("needs the day's edge taken", "warn"),
                 "outside": ("a trade at the day's edge", "warn"), "no_trade": ("no plan", "neutral"),
                 "unknown": ("not framed", "neutral")}


def horizon_block_html(d) -> str:
    """The 4-hour execution zone against the 24-hour horizon (roadmap item 12): the computed framing, the
    Director's sentences and the plan's verdict. Empty for a report made before the framing existed."""
    check = getattr(d, "horizon_check", None) or {}
    words = getattr(d, "horizon_framing", "") or ""
    notes = getattr(d, "plan_notes", None) or []
    if not check and not words and not notes:
        return ""
    body = "<span class='ti-label'>4-hour zone vs 24-hour horizon</span>"
    if check.get("framing_note"):
        body += f"<p class='muted'>{html.escape(str(check['framing_note']))}.</p>"
    if words:
        body += f"<p>{html.escape(words)}</p>"
    verdict = check.get("verdict")
    if verdict and verdict != "no_trade":
        label, tone = HORIZON_WORDS.get(verdict, (verdict, "neutral"))
        body += f"<p>{chip(label, tone)} {html.escape(str(check.get('note') or ''))}.</p>"
    for note in getattr(d, "plan_notes", None) or []:
        body += f"<p>{chip('plan check', 'warn')} {html.escape(str(note))}.</p>"
    return body


def director_lists_html(report) -> str:
    """Where the two desks disagree, where they agree, and what nobody could see."""
    d = report.director
    if d is None:
        return ""
    contra = [f"{c.metric}: the bulls read {c.bull_read}; the bears read {c.bear_read}. Stronger: {c.stronger_evidence}"
              for c in d.contradictions]
    cols = (("Contradictions", contra), ("Convergence", d.convergence), ("Blind spots", d.blind_spots))
    return "<div class='ti-three'>" + "".join(
        f"<div><span class='ti-h4'>{t}</span>" + (_li(items) or "<p class='muted'>None reported.</p>") + "</div>"
        for t, items in cols) + "</div>"


def director_desks_html(report, labels: dict, timeframes: dict) -> str:
    """The Director's paragraph for each desk."""
    d = report.director
    if d is None or not d.category_summaries:
        return "<p class='muted'>No per-desk paragraphs in this report.</p>"
    return "<div class='ti-two'>" + "".join(
        f"<div class='ti-desk-sum'><span class='ti-h3'>{html.escape(labels.get(k, k))} "
        f"<span class='muted'>{html.escape(timeframes.get(k, ''))}</span></span><p>{html.escape(v)}</p></div>"
        for k, v in d.category_summaries.items()) + "</div>"


def briefs_html(report) -> str:
    """Every specialist brief, with its conviction drawn to scale."""
    out = ""
    for b in report.briefs:
        out += (f"<div class='ti-brief'><div class='ti-split'><span class='ti-kicker'>{html.escape(b.agent_id)} · "
                f"{html.escape(b.desk)} · {html.escape(b.domain)}</span><span class='muted'>conviction {b.conviction:.0f}/10"
                f"</span></div>{_bar(b.conviction * 10, 'up' if b.desk.lower().startswith('bull') else 'down')}"
                f"<p>{html.escape(b.interpretation)}</p>"
                + (f"<p class='muted'>Traps: {html.escape('; '.join(b.traps_detected))}</p>" if b.traps_detected else "")
                + f"<p class='muted'>Key risk to thesis: {html.escape(b.key_risk_to_thesis)}</p>"
                + (f"<p class='muted'>Data gaps: {html.escape(', '.join(b.data_gaps))}</p>" if b.data_gaps else "")
                + "</div>")
    return out or "<p class='muted'>No specialist briefs in this report.</p>"


def raw_metrics_html(rows: list[tuple[str, str, str]]) -> str:
    """Section 1 of the report, live: every raw metric with the venue it came from."""
    body = "".join(f"<tr><td>{html.escape(a)}</td><td><strong>{html.escape(b)}</strong></td>"
                   f"<td class='muted'>{html.escape(c)}</td></tr>" for a, b, c in rows)
    return card_html("Section 1 · raw metric snapshot · live",
                     f"<table><thead><tr><th>Metric</th><th>Value</th><th>Source</th></tr></thead><tbody>{body}</tbody></table>")


def anchor_audit_html(rows: list[dict]) -> str:
    """Every anchor change, newest first, with what triggered it."""
    if not rows:
        return "<p class='muted'>No anchor changes recorded yet.</p>"
    body = "".join(
        f"<tr><td>{_utc(r.get('ts_ms'))}</td><td>{html.escape(str(r.get('category')))}</td>"
        f"<td>{html.escape(str(r.get('from_dir') or '—'))} → <strong>{html.escape(str(r.get('to_dir')))}</strong></td>"
        f"<td>{fmt_num(r.get('price'), 0)}</td><td class='muted'>{html.escape(', '.join(r.get('triggers') or []))}</td></tr>"
        for r in rows)
    return (f"<table><thead><tr><th>Time</th><th>Desk</th><th>Change</th><th>Price</th><th>Triggers</th></tr></thead>"
            f"<tbody>{body}</tbody></table>")


def agent_placeholder_html(a: CategoryAnalysis) -> str:
    return ("<div class='ti-head-summary'><span class='ti-kicker'>Head-agent summary</span>"
            "<p class='muted'>Run Analysis to add the Director's paragraph for this desk.</p></div>")


def trade_result_html(tm: TradeMap) -> str:
    tone = {"OPTIMAL": "up", "ELEVATED": "warn", "EXTREME": "down"}[tm.risk_label]
    body = (f"<div class='ti-h3'>{tm.classification} · {tm.direction} {tm.leverage:.0f}x from {fmt_num(tm.entry, 0, '$')}</div>"
            "<div class='ti-grid4 stress'>" + _kv("Liquidation", fmt_num(tm.liquidation_price, 0, "$"), "down")
            + _kv("Distance", f"{tm.dist_to_liq_pct:.1f}% away") + _kv("Reward : risk", fmt_num(tm.rr, 2))
            + _kv("Risk", tm.risk_label) + "</div>")
    body += (f"<p class='muted'>Stop {fmt_num(tm.stop, 0, '$')} · target {fmt_num(tm.target, 0, '$')} · "
             + ("stop protected by structure" if tm.stop_structural else "stop not protected by structure") + "</p>")
    body += ("<div class='ti-two'><div><span class='ti-label'>Structure above</span>"
             + (_li(tm.structures_above) or "<p class='muted'>none found</p>")
             + "</div><div><span class='ti-label'>Structure below</span>"
             + (_li(tm.structures_below) or "<p class='muted'>none found</p>") + "</div></div>")
    if tm.warnings:
        body += "<span class='ti-label'>Warnings</span>" + _li(tm.warnings)
    body += "<span class='ti-label'>Verdict stays anchored until</span>" + _li(tm.anchor_triggers)
    return card_html("Active trade stress-test", body, tone)


def macro_html(events: list[dict]) -> str:
    rows = [f"{e['date_utc']} · {e['title']} · {e['impact']} impact. {e['note']}" for e in events]
    return card_html("Macro calendar (curated)", _li(rows) + "<p class='muted'>Fallback list; the live calendar feed was unavailable.</p>")


def calendar_html(m: MarketSnapshot, now_ms: int, limit: int = 8) -> str:
    """High-impact USD prints this week from the live calendar; falls back to the curated list."""
    from core.config import MACRO_EVENTS
    from core.trades import fmt_when
    c = m.calendar
    if not (c.available and c.events):
        return macro_html(MACRO_EVENTS)
    hi = [e for e in c.events if e.get("impact") == "High" and e.get("country") == "USD" and e.get("time_ms")]
    upcoming = [e for e in hi if e["time_ms"] >= now_ms - 3_600_000][:limit]
    soon = c.upcoming(now_ms, 86_400_000)
    soon_titles = {e.get("title") for e in soon}
    body = ""
    if soon:
        body += (f"<p><strong>Inside 24h:</strong> {html.escape(', '.join(e['title'] for e in soon))}. "
                 "No new leveraged entries into the print.</p>")
    if upcoming:
        body += "<div class='ti-rows'>"
        for e in upcoming:
            state = ("released" if e["time_ms"] <= now_ms else
                     "inside 24h" if e.get("title") in soon_titles else "this week")
            extra = " · ".join(x for x in (f"forecast {e['forecast']}" if e.get("forecast") else "",
                                           f"previous {e['previous']}" if e.get("previous") else "") if x)
            body += (f"<div class='ti-cal'><div class='ti-split'><strong>{html.escape(str(e['title']))}</strong>"
                     f"{chip(state, 'warn' if state == 'inside 24h' else 'outline')}</div>"
                     f"<span>{html.escape(fmt_when(e['time_ms']))}</span>"
                     + (f"<span class='muted'>{html.escape(extra)}</span>" if extra else "") + "</div>")
        body += "</div>"
    else:
        body += "<p class='muted'>No further USD high-impact releases this week.</p>"
    body += (f"<p class='muted ti-note'>Source: Forex Factory weekly calendar via {html.escape(c.source)}. A release "
             "inside 24 hours fires the macro trigger.</p>")
    return card_html("Macro calendar · high-impact USD", body, "warn" if soon else "neutral")


FEED_NAMES = {"spot": "price"}   # the snapshot keeps its old name in code; it is the perp first now


def data_status_html(m: MarketSnapshot) -> str:
    """One row per feed: a square status mark, the feed, and where it came from - filled when the feed
    answered, hollow when it did not, so a dead feed is visible without relying on colour."""
    rows = []
    for name in MarketSnapshot.SOURCES:
        s = getattr(m, name)
        detail = str(s.error).strip() if getattr(s, "error", None) else ""
        src_text = str(s.source) + (f" · unavailable · {detail}" if not s.available else (f" · {detail}" if detail else ""))
        src = html.escape(src_text)
        rows.append(f"<div class='ti-feed{'' if s.available else ' off'}'><span class='dot'></span>"
                    f"<span>{html.escape(FEED_NAMES.get(name, name))}</span><span class='src' title='{src}'>{src}</span></div>")
    return "<span class='ti-label'>Feeds</span><div class='ti-feeds'>" + "".join(rows) + "</div>"


def raw_metrics_rows(m: MarketSnapshot) -> list[tuple[str, str, str]]:
    f, o, s = m.futures, m.options, m.sentiment
    h, l, w, sc = m.hyperliquid, m.liquidations, m.whales, m.stablecoins
    return [
        ("Price", fmt_num(m.spot.last, 0, "$"), m.spot.source),
        ("Funding (8h)", fmt_pct(f.funding_rate * 100, 4) if f.funding_rate is not None else "—", f.source),
        ("Funding 7d mean", fmt_pct(f.funding_7d_mean * 100, 4) if f.funding_7d_mean is not None else "—", f.source),
        ("Open interest", fmt_num(f.open_interest, 0, suffix=" BTC"), f.source),
        ("OI 24h change", fmt_pct(f.oi_change_24h_pct, 1), f.source),
        ("Long/short ratio", fmt_num(f.long_short_ratio, 2), f.source),
        ("Taker buy/sell", fmt_num(f.taker_buy_sell_ratio, 2), f.source),
        ("Max pain", fmt_num(o.max_pain, 0, "$") + (f" ({o.max_pain_expiry})" if o.max_pain_expiry else ""), o.source),
        ("Put/call OI", fmt_num(o.put_call_oi_ratio, 2), o.source),
        ("ATM IV", fmt_num(o.iv_atm, 1, suffix="%"), o.source),
        ("IV skew (put − call)", fmt_num(o.iv_skew, 1, suffix=" pts"), o.source),
        ("Fear & Greed", (fmt_num(s.fear_greed, 0) + (f" {s.classification}" if s.classification else "")), s.source),
        ("Hyperliquid funding (1h)", fmt_pct(h.funding_rate_1h * 100, 4) if h.funding_rate_1h is not None else "—", h.source),
        ("Hyperliquid OI", fmt_num(h.open_interest, 0, suffix=" BTC"), h.source),
        ("Liquidations 24h (all coins)", (f"{fmt_num(l.total_usd / 1e6, 1, '$', 'M')} (long {fmt_num(l.long_usd / 1e6, 1, '$', 'M')} / short {fmt_num(l.short_usd / 1e6, 1, '$', 'M')})" if l.total_usd else "—"), l.source),
        ("BTC liquidations 24h", (f"{fmt_num(l.btc_usd / 1e6, 1, '$', 'M')} (long {fmt_num(l.btc_long_usd / 1e6, 1, '$', 'M')})" if l.btc_usd else "—"), l.source),
        ("Whale BTC buy / sell", (f"{fmt_num(w.btc_buy_usd / 1e6, 1, '$', 'M')} / {fmt_num(w.btc_sell_usd / 1e6, 1, '$', 'M')} over {fmt_num(w.window_minutes, 0)} min" if w.available and w.btc_trades else "—"), w.source),
        ("Stablecoin supply", (f"{fmt_num(sc.total_usd / 1e9, 1, '$', 'B')} ({fmt_pct(sc.change_24h_pct, 2)} 24h)" if sc.total_usd else "—"), sc.source),
    ]


# ---------- Live Recon war room ----------
TRAP_LABELS = {"BULL_TRAP": "bull trap", "BEAR_TRAP": "bear trap",
               "GENUINE_MOVE": "genuine move", "NO_TRAP": "no trap"}


def _team_card(side: str, points, verdict: str, domains: list[tuple[int, str, float, float]], meta: str = "") -> str:
    """One team as the design draws it: the total, the verdict, and a bar per domain agent."""
    tone = "up" if side == "bullish" else "down"
    rows = "".join(
        f"<div class='ti-dom'><div class='ti-split'><span>{no}. {html.escape(title)}</span>"
        f"<span>{pts:.1f} / {mx:g}</span></div>{_bar(100 * pts / mx if mx else 0, tone)}</div>"
        for no, title, pts, mx in domains)
    head = f"<span class='ti-card-meta'>{html.escape(meta)}</span>" if meta else ""
    return (f"{head}<div class='ti-team-pts {tone}'>{float(points or 0):.0f}<span> / 100</span></div>"
            f"<p>{html.escape(verdict or '')}</p>{rows}")


def team_html(team) -> str:
    """One team's scorecard from a run: five domain agents, twenty points each."""
    if not team.ok:
        body = f"<p class='muted'>Did not score: {html.escape(team.error or 'unknown error')}. "
        body += "This is a failure, not a reading of zero.</p>"
        return card_html(f"{team.side.title()} team", body, "warn")
    meta = (team.provider or "n/a") + (f" · {team.latency_s:.1f}s" if team.latency_s else "")
    body = _team_card(team.side, team.points, team.verdict,
                      [(d.agent_no, d.title, d.points, d.max_points) for d in team.domains], meta)
    if team.missing:
        body += f"<p class='muted'>{len(team.missing)} checklist items unanswered and scored 0.</p>"
    return card_html(f"{team.side.title()} team", body, "up" if team.side == "bullish" else "down").replace("<h4>", "<h4 class='big'>", 1)


def payload_team_html(side: str, anchor: dict) -> str:
    """A team rebuilt from the pinned summary, so the scorecards stay on screen for the whole candle."""
    from core.agents.rubric import DOMAINS
    pts = (anchor.get("domains") or {}).get(side)
    if not pts:
        return card_html(f"{side.title()} team", "<p class='muted'>This team did not score in the pinned run.</p>", "warn")
    domains = [(d.agent_no, d.title, float(pts.get(d.key) or 0), d.max_points) for d in DOMAINS]
    body = _team_card(side, anchor.get(f"{'bull' if side == 'bullish' else 'bear'}_points"),
                      str(anchor.get(f"{'bull' if side == 'bullish' else 'bear'}_verdict") or ""), domains, "pinned run")
    return card_html(f"{side.title()} team", body, "up" if side == "bullish" else "down").replace("<h4>", "<h4 class='big'>", 1)


def trap_audit_html(choice, probabilities: dict, consulted: bool, override=None, error=None) -> str:
    """The trap agent's distribution, most likely first, and whether the Head had to consult it."""
    if error:
        return card_html("Trap audit", f"<p class='muted'>No answer: {html.escape(error)}. "
                                       "No trap override was applied.</p>", "warn")
    label = TRAP_LABELS.get(choice or "", choice or "—")
    rows = ""
    for i, (k, v) in enumerate(sorted((probabilities or {}).items(), key=lambda kv: -kv[1])):
        rows += (f"<div class='ti-prob'><span class='l'>{html.escape(TRAP_LABELS.get(k, k))}</span>"
                 f"{_bar(v * 100, '' if i == 0 else 'faint')}<span class='v'>{v:.0%}</span></div>")
    body = f"<div class='ti-h3 lg'>{html.escape(label)}</div>{rows}"
    body += ("<p class='muted'>Consulted: neither team cleared the bar on its own.</p>" if consulted else
             "<p class='muted'>Not required: consulted only when both teams clear 60 or neither leads by ten.</p>")
    if override:
        body += f"<p><span class='ti-chip warn'>override</span> {html.escape(override)}</p>"
    return card_html("Trap audit", body, "warn" if choice in ("BULL_TRAP", "BEAR_TRAP") else "neutral")


def war_room_html(res) -> str:
    """The trap audit from a run held in this session."""
    t = res.trap
    return trap_audit_html(t.choice, t.probabilities, res.consulted, res.override,
                           None if t.ok else (t.error or "unknown error"))


def head_partner_panel_html(brief_or_res, standalone: bool = True) -> str:
    """4-Hour Predictive Head-Agent Partner panel: renders stance, confluence thesis, buy/sell zones,
    invalidation level, top/bottom inflection window, 1h shifts, and self-audit hit rate."""
    if brief_or_res is None:
        return ""
    brief = getattr(brief_or_res, "head_brief", None) or brief_or_res
    if hasattr(brief, "to_dict"):
        data = brief.to_dict()
    elif isinstance(brief, dict):
        data = brief
    else:
        return ""
    if not data:
        return ""

    stance = str(data.get("stance") or "WAIT / STAND ASIDE")
    stance_up = stance.upper()
    if "LONG" in stance_up or "BEAR TRAP" in stance_up:
        tone = "up"
    elif "SHORT" in stance_up or "BULL TRAP" in stance_up:
        tone = "down"
    elif "DEFENSIVE" in stance_up or "FADE" in stance_up:
        tone = "warn"
    else:
        tone = "neutral"

    bz = data.get("buy_zone")
    sz = data.get("sell_zone")
    buy_txt = (f"{fmt_num(bz[0], 0, '$')} – {fmt_num(bz[1], 0, '$')}"
               if isinstance(bz, (list, tuple)) and len(bz) >= 2 and bz[0] is not None and bz[1] is not None else "—")
    sell_txt = (f"{fmt_num(sz[0], 0, '$')} – {fmt_num(sz[1], 0, '$')}"
                if isinstance(sz, (list, tuple)) and len(sz) >= 2 and sz[0] is not None and sz[1] is not None else "—")
    tgt_txt = fmt_num(data.get("target_price"), 0, "$") if data.get("target_price") is not None else "—"
    inv_txt = fmt_num(data.get("invalidation_level"), 0, "$") if data.get("invalidation_level") is not None else "—"

    cal = data.get("memory_calibration") or {}
    hit_pct = cal.get("hit_rate_pct")
    audit_chip = (
        chip(f"Self-audit {hit_pct:.1f}% ({cal.get('wins', 0)}/{cal.get('resolved_directional', 0)})",
             "up" if hit_pct >= 55 else "warn")
        if hit_pct is not None and cal.get("resolved_directional")
        else chip("Self-audit calibrating", "outline")
    )

    body = (
        f"<div class='ti-split'><span class='ti-h3 {tone}'>{html.escape(stance)}</span>{audit_chip}</div>"
        f"<p>{html.escape(str(data.get('confluence_thesis') or ''))}</p>"
        "<div class='ti-grid4'>"
        + _kv("Buy zone", buy_txt, "up")
        + _kv("Sell zone", sell_txt, "down")
        + _kv("Target", tgt_txt, tone if tone in ("up", "down") else "")
        + _kv("Hard invalidation", inv_txt, "down")
        + "</div>"
    )
    if data.get("inflection_window"):
        body += f"<p><strong>Top/Bottom inflection window:</strong> {html.escape(str(data['inflection_window']))}</p>"
    if data.get("invalidation_reason"):
        body += f"<p class='muted'>Invalidation trigger: {html.escape(str(data['invalidation_reason']))}</p>"

    shifts = list(data.get("one_hour_shifts") or [])
    drivers = list(data.get("key_drivers") or [])
    if shifts or drivers:
        body += (
            "<div class='ti-two'><div><span class='ti-label'>1-Hour structural shifts</span>"
            + (_li(shifts) or "<p class='muted'>No 1h shift active.</p>")
            + "</div><div><span class='ti-label'>Memory-weighted drivers</span>"
            + (_li(drivers) or "<p class='muted'>No dominant driver.</p>")
            + "</div></div>"
        )

    warnings = list(data.get("risk_warnings") or [])
    if warnings:
        body += "<span class='ti-label'>Active hazards</span>" + _li(warnings)

    lessons = list(cal.get("recent_lessons") or [])
    if lessons:
        body += (f"<p class='muted ti-note'>Self-audit memory ({cal.get('total_logged', 0)} windows logged): "
                 f"{html.escape('; '.join(str(x) for x in lessons[-2:]))}</p>")

    if not standalone:
        return f"<div class='ti-foot'><span class='ti-label'>Head-agent 4-hour partner brief</span>{body}</div>"
    window_span = ""
    if data.get("window_open_utc") and data.get("window_close_utc"):
        window_span = f" · {data['window_open_utc']} → {data['window_close_utc']}"
    return card_html(f"Head-agent partner · 4-hour outlook{window_span}", body, tone)


def _remaining(mins: int) -> str:
    if mins >= 24 * 60:
        return f"{mins // 1440}d {(mins % 1440) // 60:02d}h"
    return f"{mins // 60}h {mins % 60:02d}m"


def anchored_summary_html(anchor: dict, window_close_ms: int, now_ms: int, anchored_now: bool,
                          profile=None) -> str:
    """The pinned summary. It does not change until the category's candle closes."""
    from core.agents.recon_profiles import LIVE
    p = profile or LIVE
    mins = max(0, (window_close_ms - now_ms) // 60000)
    from core.agents.handshake import lean
    bias = str(anchor.get("bias", "—"))
    # war-room biases are BULL / BEAR / BULL TRAP RISK, not BULLISH / BEARISH: looked up directly they all
    # came out neutral. A trap-risk call points against its own word, as everywhere else it is read.
    word = {"up": "BULLISH", "down": "BEARISH"}.get(lean(bias) or "", "")
    tone = tone_for_direction(word)
    glyph = DIR_GLYPH.get(word, "◆")
    bull, bear = float(anchor.get("bull_points") or 0), float(anchor.get("bear_points") or 0)
    trap = TRAP_LABELS.get(anchor.get("trap") or "", anchor.get("trap") or "—")
    published = (html.escape(str(anchor.get("published_at_utc", ""))) +
                 (f" · {fmt_num(anchor.get('price'), 0, '$')}" if anchor.get("price") else ""))
    body = (f"<div class='ti-split ti-sum-head'><span class='ti-tag-solid'>Pinned · {_remaining(mins)} left</span>"
            f"<span class='muted'>{published}</span></div>")
    body += (f"<div class='ti-sum'><div><div class='ti-dir xl {tone}'>{glyph} {html.escape(bias)}</div>"
             f"<p>Confidence {float(anchor.get('confidence') or 0):.0%} · margin "
             f"{float(anchor.get('margin') or 0):+.0f} points · trap read: {html.escape(trap)}</p></div>"
             f"<div class='ti-teams'>"
             f"<div class='ti-team-row'><span>Bullish</span>{_bar(bull, 'up tick60')}<span class='n'>{bull:.0f}</span></div>"
             f"<div class='ti-team-row'><span>Bearish</span>{_bar(bear, 'down tick60')}<span class='n'>{bear:.0f}</span></div>"
             f"<span class='muted'>Out of 100 per team. The tick marks 60, where the trap agent is consulted "
             f"if both teams clear it.</span></div></div>")
    body += (f"<p class='muted ti-note'>Anchored {html.escape(str(anchor.get('published_at_utc', '')))} "
             + (f"at {fmt_num(anchor.get('price'), 0, '$')} " if anchor.get("price") else "")
             + f"· pinned for {_remaining(mins)} more, until the {p.window_label} candle closes. "
             + ("Published by this run." if anchored_now else
                "Pinned to the candle and immutable for that window. Re-runs during this candle append "
                "side notes; they never rewrite this summary.") + "</p>")
    if anchor.get("degraded"):
        body += "<p><span class='ti-chip warn'>degraded</span> part of the checklist did not score.</p>"
    if anchor.get("head_brief"):
        body += head_partner_panel_html(anchor["head_brief"], standalone=False)
    body += handshake_html(anchor)
    return card_html(f"{p.window_title} anchored summary", body, tone)


HANDSHAKE_TONE = {"agrees": "accent", "opposes": "warn", "neutral": "outline", "silent": "outline"}


def handshake_html(anchor: dict) -> str:
    """What the other three desks said when this one asked, and what it did to the conviction."""
    hs = anchor.get("handshake")
    if not hs:
        return ""
    rows = ""
    for a in hs.get("answers") or []:
        conf = a.get("confidence")
        rows += (f"<tr><td><strong>{html.escape(str(a.get('label', '')))}</strong></td>"
                 f"<td class='muted'>{html.escape(str(a.get('relation', '')))} desk</td>"
                 f"<td>{chip(str(a.get('answer', '')), HANDSHAKE_TONE.get(a.get('answer'), 'outline'))}</td>"
                 f"<td class='muted'>{html.escape(str(a.get('bias') or '—'))}"
                 + (f" · {float(conf):.0%}" if conf is not None else "")
                 + (f" · {html.escape(str(a['note']))}" if a.get("note") else "") + "</td></tr>")
    before, after = anchor.get("confidence_before_handshake"), anchor.get("confidence")
    line = ""
    if before is not None and after is not None:
        line = (f"<p>Conviction {float(before):.0%} from the war room, {float(after):.0%} after the handshake "
                f"(x{float(hs.get('factor', 1.0)):.2f}).</p>")
    return ("<span class='ti-label'>Cross-desk handshake</span>" + line
            + f"<table class='ti-cascade'><tbody>{rows}</tbody></table>"
            "<p class='muted ti-note'>Each desk answers with the verdict it has anchored for its current candle. "
            "A higher desk agreeing adds 10% to conviction and opposing takes 20% off; a lower desk opposing "
            "takes 5%. The direction itself is the war room's.</p>")


def side_notes_html(rows: list[dict]) -> str:
    """Interim invalidations, appended alongside the anchor and never replacing it."""
    if not rows:
        return card_html("Interim side notes · 0", "<p class='muted'>Nothing substantial has changed since the "
                                                   "summary was anchored.</p>", "neutral")
    body = ""
    for r in rows:
        when = _utc(r.get("ts_ms")) if r.get("ts_ms") else ""
        body += (f"<div class='ti-note-item'><div class='ti-split'>{chip(str(r['kind']).replace('_', ' ').lower(), 'accent')}"
                 f"<span class='muted'>{html.escape(when)}</span></div>"
                 f"<p><strong>{html.escape(str(r['headline']))}</strong>"
                 + (f" <span class='muted'>at {fmt_num(r['price'], 0, '$')}</span>" if r.get("price") else "")
                 + "</p>" + (f"<p class='muted'>{html.escape(str(r['detail']))}</p>" if r.get("detail") else "")
                 + "</div>")
    return card_html(f"Interim side notes · {len(rows)}", body, "warn")


# ---------- SMC and liquidity protocols ----------
def _dash(v, digits=0, prefix="") -> str:
    return "—" if v is None else fmt_num(v, digits, prefix)


def _pct_or_dash(v, digits=1) -> str:
    """A dash carrying a percent sign reads as a measured zero, so the unit goes only with a number."""
    return "—" if v is None else f"{fmt_num(v, digits)}%"


def smc_html(by_tf: dict) -> str:
    """Structure, order blocks, gaps and premium/discount per timeframe."""
    rows = ""
    for tf, d in by_tf.items():
        st = (d or {}).get("structure", {})
        if not st.get("available"):
            rows += f"<tr><td>{html.escape(tf)}</td><td colspan='4' class='muted'>— not enough candles</td></tr>"
            continue
        ev = st.get("last_event") or {}
        event = ("—" if not ev else
                 f"{html.escape(str(ev['type']))} {html.escape(str(ev['direction']))[:4]} @ {_dash(ev.get('level'), 0, '$')}"
                 f" <span class='muted'>({ev.get('bars_ago')} bars)</span>")
        ob = (d.get("order_blocks") or {}).get("nearest_demand") or (d.get("order_blocks") or {}).get("nearest_supply")
        gap = (d.get("fair_value_gaps") or {}).get("unfilled_below") or (d.get("fair_value_gaps") or {}).get("unfilled_above")
        pdz = (d.get("premium_discount") or {}).get("zone", "—")
        rows += (f"<tr><td>{html.escape(tf)}</td><td>{html.escape(str(st.get('bias', '—')))}</td>"
                 f"<td>{event}</td>"
                 f"<td>{'—' if not ob else _dash(ob['low'], 0, '$') + '–' + _dash(ob['high'], 0, '$')}</td>"
                 f"<td>{'—' if not gap else _dash(gap['low'], 0, '$') + '–' + _dash(gap['high'], 0, '$')}</td>"
                 f"<td>{html.escape(str(pdz))}</td></tr>")
    body = ("<table><thead><tr><th>TF</th><th>Bias</th><th>Last break</th><th>Nearest block</th>"
            f"<th>Unfilled gap</th><th>Range</th></tr></thead><tbody>{rows}</tbody></table>")
    body += ("<p class='muted'>Break of structure and change of character are taken from confirmed swings; "
             "blocks and gaps are dropped once price mitigates or fills them.</p>")
    return card_html("Market structure (SMC)", body)


def liquidity_html(by_tf: dict) -> str:
    """Pools, delta, volume profile and open interest per timeframe."""
    rows = ""
    oi_windows = list(by_tf)
    for tf, d in by_tf.items():
        pools = (d or {}).get("pools") or {}
        cvd = (d or {}).get("cumulative_delta") or {}
        tv = (d or {}).get("taker_variance") or {}
        vp = (d or {}).get("volume_profile") or {}
        if not cvd.get("available"):
            rows += f"<tr><td>{html.escape(tf)}</td><td colspan='4' class='muted'>— not enough candles</td></tr>"
            continue

        def pool_cell(side: str) -> str:
            p = pools.get(side)
            if not p:
                return "—"
            state = "swept" if p.get("swept") else "broken" if p.get("broken") else "intact"
            return (f"{_dash(p.get('price'), 0, '$')} <span class='muted'>{p.get('touches')} touches · "
                    f"{state}</span>")

        oi = (d or {}).get("open_interest") or {}
        # each desk measures open interest over its own timeframes, so the column follows them
        oi_windows = list(oi) or oi_windows
        oi_cell = " / ".join("—" if oi.get(k) is None else f"{oi[k]:+.1f}%" for k in oi_windows)
        rows += (f"<tr><td>{html.escape(tf)}</td><td>{pool_cell('buyside')}</td><td>{pool_cell('sellside')}</td>"
                 f"<td>{html.escape(str(cvd.get('state', '—')))}"
                 + (f"<br><span class='muted'>{cvd['velocity_per_bar']:+,.1f} BTC/bar"
                    + (f", {'accelerating' if (cvd.get('acceleration') or 0) * cvd['velocity_per_bar'] > 0 else 'slowing'}"
                       if cvd.get("acceleration") is not None and cvd['velocity_per_bar'] else "")
                    + "</span>" if cvd.get("velocity_per_bar") is not None else "")
                 + (f"<br><span class='muted'>quiet tape: taker swings {float(tv.get('ratio') or 0) * 100:.0f}% of the "
                    f"{tv.get('long_bars', 100)}-bar norm</span>"
                    if tv.get("available") and tv.get("state") == "compressed" else "")
                 + ("" if cvd.get("units") == "BTC" else " <span class='muted'>(proxy)</span>") + "</td>"
                 f"<td>{'—' if not vp.get('available') else _dash(vp.get('point_of_control'), 0, '$')}</td>"
                 f"<td>{oi_cell}</td></tr>")
    body = ("<table><thead><tr><th>TF</th><th>Buyside pool</th><th>Sellside pool</th><th>Delta</th>"
            f"<th>POC</th><th>OI {'/'.join(oi_windows)}</th></tr></thead><tbody>{rows}</tbody></table>")
    methods = {str(((d or {}).get("cumulative_delta") or {}).get("units", "")) for d in by_tf.values()}
    real = "BTC" in methods
    body += ("<p class='muted'>"
             + ("Delta is real taker volume - market buys minus market sells - on the Gate.io BTC_USDT perpetual, "
                "with its velocity: the average per bar over the last five, and whether that is speeding up. "
                "A quiet tape is taker swings at half their 100-bar norm or less, the backdrop the recorded "
                "liquidation cascades shared: a condition, not a signal. "
                if real else "")
             + ("Rows marked proxy have no taker data for that timeframe and use the candle close-position "
                "proxy, a lean rather than a measurement. " if methods - {"BTC"} else "")
             + "A pool is swept when price wicks through and closes back inside, and broken when it closes "
               "beyond.</p>")
    return card_html("Liquidity & order flow", body)


# ---------- war-room accuracy report ----------
def accuracy_report_html(rep) -> str:
    """The head agent's grade of both teams, and the protocols to correct when it is not optimal."""
    def pct(v):
        return "—" if v is None else f"{v:.0%}"

    def brier(v):
        return "—" if v is None else f"{v:.2f}"

    if rep.status == "collecting":
        body = (f"<div class='ti-tags'>{chip('Collecting', 'outline')}</div><p>{html.escape(rep.headline)}</p>"
                + _bar(min(100, rep.n * 10)) +
                "<p class='muted'>Each pinned summary is scored once its candle closes, against the price at "
                "that close. The report grades once ten candles have closed.</p>")
        return card_html("Accuracy report", body)

    label = "Healthy" if rep.status == "healthy" else "Calibration needed"
    body = (f"<div class='ti-tags'>{chip(label, 'outline' if rep.status == 'healthy' else 'warn')}</div>"
            f"<p>{html.escape(rep.headline)}</p><div class='ti-grid2 acc'>"
            + _kv("Direction right", pct(rep.hit_rate)) + _kv("Trap call right", pct(rep.trap_hit_rate))
            + _kv("Bullish Brier", brier(rep.bull_brier)) + _kv("Bearish Brier", brier(rep.bear_brier)) + "</div>")
    body += ("<p class='muted'>Team scores are Brier scores: 0 is perfect, 0.25 is a coin flip, higher is "
             f"worse. Over the last {rep.n} scored windows.</p>")
    if rep.status == "healthy":
        return card_html("Accuracy report", body, "up")
    for i in rep.issues:
        body += (f"<p><span class='ti-chip warn'>{html.escape(i.kind)}</span> "
                 f"{html.escape(i.finding)} <span class='muted'>({i.windows} windows)</span></p>"
                 f"<p class='muted'>Suggested change: {html.escape(i.suggestion)}</p>")
    if not rep.issues:
        body += "<p class='muted'>Accuracy is below the floor but no single protocol stands out yet.</p>"
    body += "<p class='muted'>These are suggestions for a person to review; nothing is changed automatically.</p>"
    return card_html("Accuracy report · calibration needed", body, "warn")


# ---------- volatility matrix (spec section 2) ----------
def vol_matrix_html(by_tf: dict) -> str:
    """Realized and implied volatility, ATR, the sigma channels and market memory, per timeframe."""
    rows = ""
    bands_line = ""
    for tf, m in by_tf.items():
        if not (m or {}).get("available"):
            rows += (f"<tr><td>{html.escape(tf)}</td><td colspan='6' class='muted'>"
                     f"— {html.escape(str((m or {}).get('note') or 'not enough candles'))}</td></tr>")
            continue
        prem = m.get("implied_minus_realized_pct")
        rows += (f"<tr><td>{html.escape(tf)}</td>"
                 f"<td>{_pct_or_dash(m.get('realized_vol_pct'), 1)}</td>"
                 f"<td>{_pct_or_dash(m.get('implied_vol_pct'), 1)}</td>"
                 f"<td>{'—' if prem is None else f'{prem:+.1f} pts'}</td>"
                 f"<td>{_pct_or_dash(m.get('atr_pct'), 2)}</td>"
                 f"<td>{_dash(m.get('hurst'), 3)} <span class='muted'>{html.escape(str(m.get('memory', '')))}</span></td>"
                 f"<td>{html.escape(str(m.get('regime', '—')))}</td></tr>")
        b = m.get("bands") or {}
        if not bands_line and b:
            bands_line = (f"<p>{html.escape(tf)} channel · 1&sigma; {_dash(b.get('sigma1_dn'), 0, '$')}–"
                          f"{_dash(b.get('sigma1_up'), 0, '$')} · 2&sigma; {_dash(b.get('sigma2_dn'), 0, '$')}–"
                          f"{_dash(b.get('sigma2_up'), 0, '$')} · 3&sigma; {_dash(b.get('sigma3_dn'), 0, '$')}–"
                          f"{_dash(b.get('sigma3_up'), 0, '$')}</p>")
    body = ("<table><thead><tr><th>TF</th><th>Realized</th><th>Implied</th><th>IV − RV</th><th>ATR</th>"
            f"<th>Hurst</th><th>Regime</th></tr></thead><tbody>{rows}</tbody></table>" + bands_line)
    body += ("<p class='muted'>Realized volatility is annualised from that timeframe's returns; implied "
             "comes from Deribit options or shows as — , never from realized. Hurst measures memory: 0.5 "
             "is a coin-flip walk, above 0.56 trends persist, below 0.44 moves mean-revert; readings "
             "inside that band are noise.</p>")
    return card_html("Volatility matrix", body)


# ---------- institutional quantitative matrix (spec section 5) ----------
def _deck_value(value, kind: str) -> str:
    if value is None or value == "":
        return "—"
    if kind == "usd":
        return fmt_num(value, 0, "$")
    if kind == "pct":
        return f"{float(value):+.2f}%"
    if kind == "rate":
        return f"{float(value) * 100:+.3f}%"
    if kind == "num":
        return fmt_num(value, 3) if abs(float(value)) < 100 else fmt_num(value, 0)
    return html.escape(str(value))


def agent_matrix_html(deck, title: str = "Institutional quantitative matrix") -> str:
    """What each of the five sub-agents read, straight from the state the judges were given - one framed
    card per agent, as the design lays the matrix out."""
    cards = ""
    for a in deck:
        rows = "".join(f"<div class='ti-split ti-mx-row'><span class='muted'>{html.escape(label)}</span>"
                       f"<span>{_deck_value(value, kind)}</span></div>" for label, value, kind in a.rows)
        cards += (f"<div class='ti-mx blueprint'>{CORNERS}<div class='ti-split'><span class='ti-kicker'>"
                  f"{a.agent_no}. {html.escape(a.title)}</span><span class='muted'>{html.escape(a.timeframe)}</span></div>"
                  f"{rows}" + (f"<p class='muted'>{html.escape(a.note)}</p>" if a.note else "") + "</div>")
    return (f"<div class='ti-mx-grid'>{cards}</div>"
            f"<p class='muted ti-note'>{html.escape(title)}: the exact readings handed to the ten domain agents, "
            "so the scorecard cannot disagree with what is shown here. A dash means no feed, not zero.</p>")


# ---------- TRAP intelligence console (spec section 1) ----------
TRAP_LABEL = {"bull_trap": "bull trap", "bear_trap": "bear trap"}
TRAP_SIDES = ("bull_trap", "bear_trap")


def _trap_tf(row) -> str:
    """The trap's timeframe as written: a 15m or 1h trap carries the short-horizon label."""
    from core.traps import tf_label
    raw = row.get("timeframe") if isinstance(row, dict) else getattr(row, "timeframe", None)
    return tf_label(raw)


def _trap_side(row) -> tuple[str, str]:
    """The side as stored and as written. An unrecognised side is named as unknown rather than described
    as a bear trap by falling through a `== "bull_trap"` branch, and never printed as the word None."""
    raw = row.get("side") if isinstance(row, dict) else getattr(row, "side", None)
    if raw in TRAP_SIDES:
        return raw, TRAP_LABEL[raw]
    return "", (str(raw) if raw else "trap of unknown side")


def _trap_age(ms, now_ms: int) -> str:
    """How long ago, or a dash. `.get(key, default)` returns the default only when the key is absent, so
    a stored NULL arrived here as None and raised - which the caller then reported as a missing trap."""
    if ms is None or now_ms is None:
        return "—"
    try:
        mins = max(0, (int(now_ms) - int(ms)) // 60000)
    except (TypeError, ValueError):
        return "—"
    return f"{mins // 1440}d {(mins % 1440) // 60}h" if mins >= 1440 else f"{mins // 60}h {mins % 60:02d}m"


def _evidence_list(raw) -> list[str]:
    """Evidence as stored (a JSON string) or already decoded. A trap card without its evidence would
    assert a trap with nothing behind it, so a blob that will not parse says so instead of going quiet."""
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(e) for e in raw]
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return ["(the stored evidence for this trap could not be read)"]
    if isinstance(parsed, (list, tuple)):
        return [str(e) for e in parsed]
    return [str(parsed)]


HEAD_WORDS = {"ENGINEERED_TRAP": "engineered", "GENUINE_MOVE": "genuine move", "UNCLEAR": "unclear"}


def _detail(row) -> dict:
    """The judgement stored with a trap (domain points, Head confidence, the desk's read). Older rows have
    none, and a blob that will not parse is treated the same way - the card simply omits that part."""
    raw = row.get("detail") if isinstance(row, dict) else None
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def trap_card_html(row: dict, now_ms: int, category_label: str = "", price_now: float | None = None) -> str:
    """One anchored trap: what it is, the level it is built on, what settles it, and the judgement behind it."""
    side_key, side = _trap_side(row)
    active = row.get("status") == "active"
    tone = "warn" if active else "neutral"
    detail = _detail(row)
    score = row.get("score")
    head = HEAD_WORDS.get(str(row.get("head_call") or ""), str(row.get("head_call") or "").replace("_", " ").lower())
    if detail.get("head_confidence") is not None and head:
        head += f", {float(detail['head_confidence']):.0%}"
    # a dash means the score was never recorded, not that the sub-agents scored it zero
    meta = ((f"{html.escape(category_label)} desk · " if category_label else "")
            + f"declared {_trap_age(row.get('declared_ms'), now_ms)} ago"
            + f" · sub-agents {fmt_num(score, 0) if score is not None else '—'}/100"
            + (f" · Head: {html.escape(head)}" if head else ""))
    body = (f"<span class='ti-card-meta'>#{html.escape(str(row.get('id') or '?'))}</span>"
            f"<div class='ti-h3'>{html.escape(_trap_tf(row))} at {fmt_num(row.get('level'), 0, '$')}</div>"
            f"<p class='muted'>{meta}</p>")
    inval, plays = row.get("invalidation"), row.get("plays_out")
    if side_key == "bull_trap":
        lo = ("Pays off back at", plays)
        hi = ("Invalidated above", inval)
    elif side_key == "bear_trap":
        lo = ("Invalidated below", inval)
        hi = ("Pays off back at", plays)
    else:
        lo, hi = ("Invalidated at", inval), ("Pays off back at", plays)
    body += (f"<div class='ti-range'><div class='ti-split'>{_kv(lo[0], fmt_num(lo[1], 0, '$'))}"
             f"<div class='ti-kv right'><span class='ti-label'>{hi[0]}</span>"
             f"<span class='ti-kv-v'>{fmt_num(hi[1], 0, '$')}</span></div></div>")
    if side_key and price_now is not None and lo[1] is not None and hi[1] is not None and hi[1] != lo[1]:
        pct = max(0, min(100, round(100 * (price_now - lo[1]) / (hi[1] - lo[1]))))
        body += (f"<div class='ti-track'><div class='ti-track-now' style='left:{pct}%'></div></div>"
                 f"<span class='muted'>Now {fmt_num(price_now, 0, '$')}</span>")
    body += "</div>"
    evidence = _evidence_list(row.get("evidence"))
    if evidence:
        body += "<span class='ti-label'>Evidence</span>" + _li(evidence)
    domains = detail.get("domains") or []
    if domains:
        body += "<div class='ti-mini-doms'>" + "".join(
            f"<div title='{html.escape(str(d.get('title', '')))}'>{_bar(5 * float(d.get('points') or 0))}"
            f"<span class='muted'>{html.escape(str(d.get('title', '')))}</span>"
            f"<span>{float(d.get('points') or 0):.0f}/20</span></div>" for d in domains) + "</div>"
    if detail.get("desk_reads"):
        reasons = "; ".join(str(r) for r in detail.get("desk_reasons") or [])
        body += (f"<p><strong>Desk says:</strong> {html.escape(str(detail['desk_reads']))}"
                 + (f" - {html.escape(reasons)}" if reasons else "") + "</p>")
    if not active:
        body += (f"<p class='muted'>{html.escape(str(row.get('status') or 'unknown').replace('_', ' '))} at "
                 f"{fmt_num(row.get('resolved_price'), 0, '$')}</p>")
    return card_html(f"Anchored {side}", body, tone)


def sweep_plan_html(plan: list[tuple[str, str]], labels: dict) -> str:
    """Which desk scans which timeframes, so each raid is judged once."""
    by_desk: dict[str, list[str]] = {}
    for cat, tf in plan:
        by_desk.setdefault(cat, []).append(tf)
    lines = [f"<strong>{html.escape(' · '.join(tfs))}</strong> → {html.escape(labels.get(cat, cat))}"
             for cat, tfs in by_desk.items()]
    for cat, label in labels.items():
        if cat not in by_desk:
            lines.append(f"<strong>none</strong> → {html.escape(label)} reads the same candles as a desk above")
    return "<span class='ti-label'>Sweep plan</span>" + "".join(f"<p class='ti-dash'>{x}</p>" for x in lines)


def trap_console_html(rows: list[dict], candidates: list, now_ms: int, labels: dict | None = None,
                      settled: list[dict] | None = None, swept_ms: int | None = None,
                      plan: list[tuple[str, str]] | None = None) -> str:
    """The watchdog console: how many traps are anchored, watched and settled, and the sweep plan.

    `rows` are the anchored traps and `settled` the recently closed ones, queried separately so newer
    settled traps cannot push the live ones out of sight."""
    labels = labels or {}
    settled = settled or []
    active = [r for r in rows if r.get("status") == "active"]
    counts = "".join(f"<div class='ti-count'><span class='n'>{n}</span><span class='ti-label'>{label}</span></div>"
                     for n, label in ((len(active), "Anchored"), (len(candidates), "On watch"),
                                      (len(settled), "Recently settled")))
    body = (f"<div class='ti-split'><span class='muted'>{len(active)} anchored · {len(candidates)} candidate(s) on "
            f"watch · {len(settled)} recently settled</span><span class='muted'>Nothing expires on a clock</span></div>"
            f"<div class='ti-counts'>{counts}</div>")
    if not active:
        body += ("<p class='muted'>No trap is anchored. A trap is declared only when its five sub-agents "
                 "score 60 or more, the TRAP Head calls it engineered, and the category desk does not read "
                 "the move as an authentic break.</p>")
    if plan:
        body += sweep_plan_html(plan, labels)
    return card_html("TRAP intelligence · watchdog", body, "warn" if active else "neutral")


def trap_watch_html(candidates: list, now_ms: int, swept_ms: int | None = None, judged: list | None = None) -> str:
    """What the deterministic scan is watching but has not declared, dated so an old scan reads as old.

    Candidates live in session state and survive every auto-refresh, so an undated one read as current
    long after the scan that found it."""
    age = _trap_age(swept_ms, now_ms) if swept_ms else None
    title = f"On watch · deterministic scan {age} ago" if age else "On watch"
    if not candidates:
        body = "<p class='muted'>Nothing on watch. Sweep to scan every timeframe.</p>"
    else:
        body = "<div class='ti-rows'>"
        for c in candidates[:8]:
            _key, label = _trap_side(c)
            factors = f"{c.strength} factor{'s' if c.strength != 1 else ''}"
            body += (f"<div class='ti-watch'><span>{html.escape(label)}</span><strong>{html.escape(_trap_tf(c))}</strong>"
                     f"<span>{fmt_num(c.level, 0, '$')}</span><span class='muted'>{factors}: "
                     f"{html.escape('; '.join(c.evidence[:2]))}</span></div>")
        body += "</div>"
        if swept_ms and (now_ms - swept_ms) > 30 * 60_000:
            body += ("<p class='muted'>That scan is over half an hour old. Sweep again before trading "
                     "from it - these levels were measured against a price that has since moved.</p>")
    for v in judged or []:
        body += (f"<p class='muted'>Judged this sweep: {html.escape(v['label'])} · {v['score']:.0f}/100 · "
                 f"{html.escape(v['status'])}" + (f" - {html.escape(v['why'])}" if v.get("why") else "") + "</p>")
    return card_html(title, body)


def trap_settled_html(settled: list[dict], now_ms: int, labels: dict | None = None) -> str:
    """Recently settled traps: how each ended, at what price, and on whose desk."""
    labels = labels or {}
    if not settled:
        return card_html("Recently settled", "<p class='muted'>Nothing settled yet.</p>")
    body = "<div class='ti-rows'>"
    for r in settled:
        _key, label = _trap_side(r)
        desk = labels.get(r.get("category"), r.get("category") or "")
        status = str(r.get("status") or "").replace("_", " ")
        body += (f"<div class='ti-watch'><span>{html.escape(label)}</span><strong>{html.escape(_trap_tf(r))}</strong>"
                 f"<span><strong>{html.escape(status)}</strong> at {fmt_num(r.get('resolved_price'), 0, '$')}"
                 + (f" <span class='muted'>· {html.escape(desk)}</span>" if desk else "")
                 + f"</span><span class='muted'>{_trap_age(r.get('resolved_ms') or r.get('declared_ms'), now_ms)} ago</span></div>")
    return card_html("Recently settled", body + "</div>")


def trap_warning_html(rows: list[dict], now_ms: int) -> str | None:
    """The outbound half of the handshake, on every desk that reads the trap's timeframe: a dark band."""
    active = [r for r in rows if r.get("status") == "active"]
    if not active:
        return None
    lines = ""
    for r in active[:3]:
        side_key, side = _trap_side(r)
        word = {"bull_trap": "above", "bear_trap": "below"}.get(side_key, "at")
        lines += (f"<p><strong>{html.escape(side)}</strong> · {html.escape(_trap_tf(r))} at "
                  f"{fmt_num(r.get('level'), 0, '$')} · invalidated {word} {fmt_num(r.get('invalidation'), 0, '$')} · "
                  f"declared {_trap_age(r.get('declared_ms'), now_ms)} ago</p>")
    if len(active) > 3:
        lines += f"<p>and {len(active) - 3} more on this desk's timeframes.</p>"
    return (f"<div class='ti-band'><span class='ti-band-title'>TRAP warning</span><div class='ti-band-lines'>{lines}"
            "<p class='ti-band-note'>From the TRAP desk. It stays here until price settles it.</p></div></div>")


# ---------- the pinned Active Trade card (spec sections 3 and 4) ----------
STOP_TONE = {"sound": "up", "supplied": "neutral", "would be hunted": "down",
             "inside the noise": "down", "on the wrong side": "down"}
ALIGN_WORD = {"supports": "supports this trade", "opposes": "against this trade",
              "neutral": "no directional call", "silent": "no live verdict"}


def _when(ms, now_ms: int, future: bool = True) -> str:
    """A date a trader can set an alarm by.

    `future=True` is for dates that are meant to be ahead of us - a target's due time, a monitoring
    checkpoint - where having gone past is news. It was applied to `opened_ms` and `refreshed_ms` too,
    which are past by definition, so every card permanently read "opened 19:37 UTC (passed)"."""
    if not ms:
        return "no date"
    from core.trades import fmt_when
    try:
        stamp = int(ms)
    except (TypeError, ValueError):
        return "no date"
    return fmt_when(stamp) + (" (passed)" if future and stamp <= now_ms else "")


def _ladder_html(points: list[tuple[str, float, str]], risk: tuple[float, float] | None,
                 reward: tuple[float, float] | None) -> str:
    """The position on one line: stop, entry, now and the targets placed to scale, with the risk and the
    reward spans shaded - so a stop that is wider than the first target is visible at a glance."""
    vals = [p for _l, p, _c in points if p is not None]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0

    def pos(p):
        return round((p - lo) / span * 1000) / 10

    out = "<div class='ti-ladder'><div class='ti-ladder-track'></div>"
    for cls, seg in (("risk", risk), ("reward", reward)):
        if seg and None not in seg:
            a, b = sorted((pos(seg[0]), pos(seg[1])))
            out += f"<div class='ti-ladder-seg {cls}' style='left:{a}%;width:{b - a}%'></div>"
    for i, (label, p, cls) in enumerate(sorted((x for x in points if x[1] is not None), key=lambda x: x[1])):
        where = "top" if i % 2 == 0 else "bottom"
        out += (f"<div class='ti-ladder-mark {cls} {where}' style='left:{pos(p)}%'><div class='tick'></div>"
                f"<div class='lab'><span>{html.escape(label)}</span><span>{fmt_num(p, 0)}</span></div></div>")
    return out + "</div>"


def trade_card_html(trade: dict, prog=None, now_ms: int = 0, price_now: float | None = None,
                    warnings: list[str] | tuple[str, ...] = ()) -> str:
    """One pinned position: the plan as it was written, and where it stands now. `warnings` are the
    pre-invalidation events logged for it (newest first), shown as chips above the targets.

    `price_now` lets the card tell "no price this refresh" apart from "there is a price but this
    position's arithmetic failed" - it used to blame the feed for both."""
    plan = trade.get("plan") or {}
    side = str(trade.get("side") or "")
    asset = str(trade.get("asset") or "")
    closed = trade.get("status") != "open"
    entry = trade.get("entry")
    stop = trade.get("stop")
    targets = plan.get("targets") or []

    head = (f"<div class='ti-trade-head'><span class='ti-chip {'up' if side == 'LONG' else 'down'}'>{html.escape(side)}</span>"
            f"<span class='ti-h3'>{html.escape(asset)} from {fmt_num(entry, 0, '$')}</span>"
            + (f"<span class='ti-chip warn'>Master swing · {html.escape(str(plan.get('desk') or '').capitalize())} desk</span>"
               if plan.get("master") else "")
            + f"<span class='muted'>opened {_when(trade.get('opened_ms'), now_ms, future=False)}</span></div>")
    body = head
    if plan.get("master"):
        g = plan.get("gate") or {}
        body += (f"<p class='muted'>Opened by the {html.escape(str(plan.get('desk') or '').capitalize())} desk's "
                 f"confluence gate, no one typed it in: {html.escape(str(g.get('reason') or ''))} It closes on its "
                 "last target, its hard invalidation, or that desk trading the other way. KILL still works.</p>")

    # --- live block: the only part a Refresh changes ---
    if closed:
        body += (f"<p class='muted'>Closed {_when(trade.get('closed_ms'), now_ms, future=False)} at "
                 f"{fmt_num(trade.get('closed_price'), 0, '$')} - "
                 f"{html.escape(str(trade.get('closed_reason') or 'no reason recorded'))}.</p>")
    elif prog is not None:
        reached = f"{len(prog.hit)} / {len(targets)} · " + (", ".join(prog.hit) if prog.hit else "none yet")
        pnl_tone = "up" if prog.pnl_pct >= 0 else "down"
        body += ("<div class='ti-grid4 live'>" + _kv("Now", fmt_num(prog.price, 0, "$"))
                 + _kv("PnL", f"{prog.pnl_pct:+.2f}%", pnl_tone) + _kv("In R", f"{prog.pnl_r:+.2f}R", pnl_tone)
                 + _kv("Targets reached", html.escape(reached)) + "</div>")
        # the price is recomputed on every rerun, so it is stamped with now; `refreshed_ms` is reported
        # separately, and only when a manual refresh really happened
        body += ("<p class='muted'>" + ("<strong>the stop has been reached</strong> · " if prog.stopped else "")
                 + f"as of {_when(now_ms, now_ms, future=False)}"
                 + (f", last manual refresh {_when(trade.get('refreshed_ms'), now_ms, future=False)}"
                    if trade.get("refreshed_ms") else "") + "</p>")
    elif price_now:
        body += (f"<p class='muted'>Price is {fmt_num(price_now, 0, '$')}, but this position's live "
                 "numbers could not be calculated - see the warning above. The plan below is unaffected."
                 "</p>")
    else:
        body += "<p class='muted'>No live price this refresh, so the numbers below are the plan only.</p>"

    # --- the ladder ---
    given = trade.get("given_stop")
    now_px = prog.price if prog is not None else (trade.get("closed_price") if closed else None)
    pts = [("Stop", stop, "down")]
    if given is not None and given != stop:
        pts.append(("Given stop", given, "muted"))
    pts += [("Entry", entry, "ink"), ("Now", now_px, "now")]
    pts += [(str(t.get("name")), t.get("price"), "up") for t in targets]
    far = targets[-1].get("price") if targets else None
    body += _ladder_html(pts, (stop, entry) if stop is not None and entry is not None else None,
                         (entry, far) if far is not None and entry is not None else None)

    # --- verdict beside the stop ---
    verdict = str(plan.get("stop_verdict") or trade.get("stop_verdict") or "")
    left = "<span class='ti-label'>Desk verdict</span>"
    if plan.get("ok"):
        conf = plan.get("head_confidence")
        call = str(plan.get("head_call") or "—").replace("_", " ").title()
        left += (f"<div class='ti-verdict'>{html.escape(call)}</div>"
                 f"<p class='muted'>Head of the Active Trade desk: {html.escape(call)}"
                 + (f" ({float(conf):.0%} confidence)" if conf else "")
                 + f" · score {fmt_num(plan.get('score'), 0)}/100 · "
                 f"{fmt_num(plan.get('probability'), 0, suffix='%')} confluence estimate</p>")
        fors = {str(d.get("title")): d.get("points") for d in plan.get("for_domains") or []}
        againsts = {str(d.get("title")): d.get("points") for d in plan.get("against_domains") or []}
        left += (f"<div class='ti-split ti-fa'><span class='up'>For · {fmt_num(plan.get('for_points'), 0)}</span>"
                 f"<span class='down'>Against · {fmt_num(plan.get('against_points'), 0)}</span></div>")
        for title in list(dict.fromkeys(list(fors) + list(againsts))):
            f_, a_ = fors.get(title), againsts.get(title)
            left += (f"<div class='ti-twin'><span>{html.escape(title)}</span>"
                     f"<div class='ti-twin-bars'><div class='f'><div style='width:{5 * float(f_ or 0):.0f}%'></div></div>"
                     f"<div class='a'><div style='width:{5 * float(a_ or 0):.0f}%'></div></div></div>"
                     f"<span class='muted'>{fmt_num(f_, 0)}/20 · {fmt_num(a_, 0)}/20</span></div>")
    else:
        left += "<p class='muted'>unscored: the sub-agents did not answer</p>"
    left += ("<p class='muted ti-note'>The score and the estimate come from the agents' own probabilities and the "
             "desks' alignment. They are a measure of confluence, not a backtested win rate - nothing "
             "here counts how often a setup like this has worked.</p>")
    right = (f"<span class='ti-label'>Stop verification</span>"
             f"<div class='ti-stopv {STOP_TONE.get(verdict, 'neutral')}'>{html.escape(verdict)}</div>"
             f"<div class='ti-grid2'>{_kv('Given', fmt_num(given, 0, '$') if given is not None else 'none given')}"
             f"{_kv('Desk stop', fmt_num(stop, 0, '$'))}</div>"
             + _li([str(r) for r in (plan.get("stop_reasons") or [])]))
    if given is not None and verdict not in ("sound", "supplied"):
        right += "<p class='muted'>The stop you gave is corrected here; the desk trades the one above.</p>"
    body += f"<div class='ti-two'><div>{left}</div><div>{right}</div></div>"

    # --- his Section 6: what has shifted under the entry before the stop ---
    for w in warnings:
        text = str(w).split("pre-invalidation:", 1)[-1].strip() or str(w)
        body += f"<p><span class='ti-chip warn'>pre-invalidation</span> {html.escape(text)}</p>"

    # --- the timed targets ---
    if str(plan.get("layout") or "") == "mean-reversion":
        body += ("<p><span class='ti-chip neutral'>Mean-reversion plan</span> "
                 f"{html.escape(str(plan.get('layout_note') or 'Counter-trend: targets at value, no TP3.'))}</p>")
    if targets:
        rows = "".join(
            f"<tr><td><strong>{html.escape(str(t.get('name')))}</strong></td>"
            f"<td>{fmt_num(t.get('price'), 0, '$')}</td>"
            f"<td class='muted'>{html.escape(str(t.get('basis') or ''))}</td>"
            f"<td>{html.escape(_when(t.get('due_ms'), now_ms))}<br><span class='muted'>"
            f"{html.escape(str(t.get('due_from') or ''))}</span></td>"
            f"<td>{fmt_num(t.get('reward_r'), 2, suffix='R')}</td></tr>" for t in targets)
        body += ("<table class='ti-targets'><thead><tr><th>Target</th><th>Price</th><th>Basis</th><th>Due</th>"
                 f"<th>Reward</th></tr></thead><tbody>{rows}</tbody></table>")
        try:
            if float(targets[0].get("reward_r") or 0) < 1.0:
                body += ("<p><span class='ti-chip down'>reward below risk</span> The first target is nearer "
                         "than the stop, so this position risks more than it makes at TP1.</p>")
        except (TypeError, ValueError):
            pass

    # --- the TRAP handshake ---
    traps = plan.get("traps") or []
    if traps:
        body += "<div class='ti-handshake'><span class='ti-label'>TRAP handshake</span>" + "".join(
            f"<p>An anchored {html.escape(str(t.get('side', '')).replace('_', ' '))} on the "
            f"{html.escape(str(t.get('timeframe')))} sits {fmt_num(t.get('distance'), 0, '$')} from this "
            f"trade's {html.escape(str(t.get('near')))} at {fmt_num(t.get('level'), 0, '$')}. Expect the level "
            "to be defended.</p>" for t in traps) + "</div>"
    elif plan.get("ok"):
        body += "<p class='muted'>TRAP handshake: no anchored trap sits on this trade's levels.</p>"

    # --- guardrail, alignment, schedule ---
    pb = plan.get("pullback") or {}
    col1 = "<span class='ti-label'>Pullback guardrail</span>"
    if pb.get("available"):
        levels = pb.get("levels") or {}
        col1 += ("<div class='ti-grid3'>" + _kv("Ordinary", fmt_num(levels.get("ordinary"), 0, "$"))
                 + _kv("Edge", fmt_num(levels.get("edge"), 0, "$"))
                 + _kv("Breaking", fmt_num(levels.get("breaking"), 0, "$"), "down") + "</div>"
                 f"<p class='muted'>Over the last {pb.get('horizon_bars')} {html.escape(str(pb.get('timeframe')))} "
                 f"candles this market has normally gone {fmt_num(pb.get('ordinary'), 0, '$')} against a position "
                 f"like this before continuing, and {fmt_num(pb.get('edge'), 0, '$')} in four cases out of five. "
                 f"So a move to {fmt_num(levels.get('ordinary'), 0, '$')} is ordinary and "
                 f"{fmt_num(levels.get('edge'), 0, '$')} is still normal - do not close there. "
                 f"Past {fmt_num(levels.get('breaking'), 0, '$')} this is no longer a pullback: that is the 95th "
                 "percentile, and the move you were expecting is not happening.</p>")
    elif pb:
        col1 += f"<p class='muted'>No pullback guardrail: {html.escape(str(pb.get('note') or 'not measurable'))}.</p>"
    else:
        col1 += "<p class='muted'>Not measured for this position.</p>"
    alignment = plan.get("alignment") or []
    col2 = ("<span class='ti-label'>Desk alignment</span>"
            + (f"<p class='muted'>{html.escape(str(plan.get('aligned') or ''))}</p>" if plan.get("aligned") else ""))
    for a in alignment:
        v = str(a.get("verdict"))
        word = ALIGN_WORD.get(v, v)
        cls = {"supports": "up", "opposes": "down"}.get(v, "muted")
        col2 += (f"<div class='ti-split ti-row-rule'><span><strong>{html.escape(str(a.get('label')))}</strong> "
                 f"{html.escape(str(a.get('bias') or 'no verdict'))}</span><span class='{cls}'>{html.escape(word)}</span></div>"
                 + (f"<p class='muted'>{html.escape(str(a.get('note')))}</p>" if a.get("note") else ""))
    schedule = plan.get("schedule") or []
    col3 = "<span class='ti-label'>Monitoring schedule</span>" + "".join(
        f"<div class='ti-row-rule'><strong>{html.escape(str(c.get('timeframe') or ''))}</strong> "
        f"{html.escape(_when(c.get('at_ms'), now_ms))}<br><span class='muted'>{html.escape(str(c.get('reason') or ''))}"
        "</span></div>" for c in schedule)
    body += f"<div class='ti-three'><div>{col1}</div><div>{col2}</div><div>{col3}</div></div>"

    body += _li([str(n) for n in (plan.get("notes") or [])])
    tone = "neutral" if closed else ("down" if (prog is not None and prog.stopped) or traps else "warn")
    title = f"Position #{trade.get('id') or '?'}" + ("" if not closed else " (closed)")
    return card_html(title, body, tone)


def closed_trade_html(trade: dict, now_ms: int) -> str:
    """A closed position as one line: what it was, how it ended, and what it made."""
    side = str(trade.get("side") or "")
    entry, px = trade.get("entry"), trade.get("closed_price")
    result = ""
    try:
        sign = 1 if side == "LONG" else -1
        risk = abs(float(entry) - float(trade.get("stop"))) or 1.0
        pnl = (float(px) - float(entry)) / float(entry) * 100 * sign
        result = f"{pnl:+.2f}% · {(float(px) - float(entry)) * sign / risk:+.2f}R"
    except (TypeError, ValueError, ZeroDivisionError):
        result = "no closing price recorded"
    return (f"<div class='ti-split ti-row-rule'><strong>#{html.escape(str(trade.get('id') or '?'))} {html.escape(side)} "
            f"{html.escape(str(trade.get('asset') or ''))} from {fmt_num(entry, 0, '$')}</strong>"
            f"<span class='muted'>Closed {_when(trade.get('closed_ms'), now_ms, future=False)} at {fmt_num(px, 0, '$')} · "
            f"{html.escape(str(trade.get('closed_reason') or 'no reason recorded'))}</span><span>{result}</span></div>")


def channels_html(channels) -> str:
    """Every alert channel, configured or not - an unconfigured one is named, never hidden."""
    rows = "".join(
        f"<div class='ti-feed{'' if c.configured else ' off'} ti-chan'><span class='dot'></span><span>{html.escape(c.name)}</span>"
        f"<span class='src'>{'configured' if c.configured else html.escape(c.reason or 'not configured')}</span></div>"
        for c in channels)
    return f"<div class='ti-feeds'>{rows}</div>"


# ---------- macro and news engines (spec section 2) ----------
IMPACT_TONE = {"high": "down", "medium": "warn", "low": "neutral"}
BAND_TONE = {"clean": "up", "watch": "warn", "fragile": "down", "unknown": "neutral"}


def _age(ms, now_ms: int) -> str:
    if not ms:
        return "undated"
    mins = max(0, (int(now_ms) - int(ms)) // 60_000)
    if mins < 60:
        return f"{mins}m ago"
    return f"{mins // 60}h ago" if mins < 1440 else f"{mins // 1440}d ago"


def news_topics(news) -> list[str]:
    """The keyword topics present in the feed, most common first, for the filter above the list."""
    counts: dict[str, int] = {}
    for h in getattr(news, "headlines", []) or []:
        t = str(h.get("topic") or "")
        if t:
            counts[t] = counts.get(t, 0) + 1
    return sorted(counts, key=lambda t: -counts[t])


def news_html(news, now_ms: int, limit: int = 12, topic: str | None = None) -> str:
    """Headlines, newest first, with the keyword tags shown as tags.

    The topic and impact labels are keyword matches, not judgments - a headline can be mislabelled by a
    word used in passing - so the card says so rather than letting "high impact" read as a verdict."""
    if not getattr(news, "available", False):
        return card_html("News", f"<p class='muted'>No headline feed: "
                                 f"{html.escape(str(getattr(news, 'error', '') or 'unavailable'))}.</p>",
                         "neutral")
    headlines = list(getattr(news, "headlines", []) or [])
    high = [h for h in headlines if h.get("impact") == "high"]
    shown = [h for h in headlines if not topic or h.get("topic") == topic]
    body = (f"<p><strong>{len(headlines)} headlines</strong> from "
            f"{html.escape(str(getattr(news, 'source', '')))}"
            + (f" · <span class='ti-chip down'>{len(high)} high-impact</span>" if high else "")
            + (f" · showing {html.escape(topic)}" if topic else "") + "</p>")
    if getattr(news, "error", None):
        body += (f"<p class='muted'>Partial feed: {html.escape(str(news.error))[:160]} - the count above "
                 "is what did arrive, not everything published.</p>")
    # the high-impact headlines are pinned above the latest ones: counted over the whole feed but listed
    # newest first, they fell below the cut whenever the last hour was quiet, and the count named stories
    # the card did not show
    pinned = [h for h in shown if h.get("impact") == "high"][:limit]
    rest = [h for h in shown if h.get("impact") != "high"][:max(0, limit - len(pinned))]
    body += ((f"<span class='ti-label'>High impact</span><div class='ti-rows'>{_news_rows(pinned, now_ms)}</div>"
              "<span class='ti-label'>Latest</span>") if pinned else "")
    body += f"<div class='ti-rows'>{_news_rows(rest, now_ms)}</div>"
    body += ("<p class='muted ti-note'>Topic and impact are keyword tags over the headline text, not a judgment "
             "of the story. Treat them as a way to sort the list, not as a read on the market.</p>")
    return card_html("News", body, "down" if high else "neutral")


def _news_rows(rows: list[dict], now_ms: int) -> str:
    body = ""
    for h in rows:
        assets = " ".join(str(a) for a in (h.get("assets") or [])[:3])
        impact = str(h.get("impact") or "")
        title = html.escape(str(h.get("title") or ""))[:150]
        url = str(h.get("url") or "")
        # only an http(s) link is rendered as one: a feed controls this string
        linked = (f"<a href='{html.escape(url)}' target='_blank' rel='noopener noreferrer'>{title}</a>"
                  if url.startswith(("https://", "http://")) else title)
        body += (f"<div class='ti-news'><span class='muted'>{html.escape(_age(h.get('published_ms'), now_ms))}</span>"
                 f"<div><span class='ti-news-title'>{linked}</span><div class='ti-tags'>"
                 f"<span class='muted'>{html.escape(str(h.get('source') or ''))}</span>"
                 + (f"<span class='muted'>{html.escape(assets)}</span>" if assets else "")
                 + chip(str(h.get("topic") or ""), "neutral-fill")
                 + (chip(impact, IMPACT_TONE.get(impact, "neutral")) if impact else "")
                 + "</div></div></div>")
    return body


def gold_html(metals, now_ms: int) -> str:
    """Gold spot, with the feed's own freshness carried through."""
    if not getattr(metals, "available", False):
        return card_html("Gold · XAU/USD",
                         f"<p class='muted'>No gold feed: "
                         f"{html.escape(str(getattr(metals, 'error', '') or 'unavailable'))}.</p>", "neutral")
    price = getattr(metals, "xau_usd", None)
    unit = html.escape(str(getattr(metals, "unit", "troy_ounce")).replace("_", " "))
    body = (f"<div class='ti-big'>{fmt_num(price, 2, '$')}</div><p class='muted'>per {unit}")
    bid, ask = getattr(metals, "bid", None), getattr(metals, "ask", None)
    if bid is not None and ask is not None:
        body += f" · bid {fmt_num(bid, 2, '$')} / ask {fmt_num(ask, 2, '$')}"
    body += "</p>"
    if getattr(metals, "is_stale", False):
        body += ("<p><span class='ti-chip down'>stale</span> The feed reports this print as stale, so it "
                 "is not the current price.</p>")
    else:
        body += (f"<div class='ti-tags'>{chip('fresh · computed ' + _age(getattr(metals, 'computed_ms', None), now_ms), 'accent')}</div>"
                 f"<p class='muted'>Computed {html.escape(_age(getattr(metals, 'computed_ms', None), now_ms))}"
                 f" · {html.escape(str(getattr(metals, 'source', '')))}</p>")
    body += ("<div class='ti-rows'><div class='ti-split'><span>Silver</span><span class='muted'>plan-gated on the free tier</span></div>"
             "<div class='ti-split'><span>Copper</span><span class='muted'>plan-gated on the free tier</span></div></div>"
             "<p class='muted ti-note'>Gold only: silver and copper are gated behind a paid tier on this feed, so "
             "they are not shown rather than guessed at.</p>")
    return card_html("Gold · XAU/USD", body, "warn" if getattr(metals, "is_stale", False) else "neutral")


EVENT_TONE = {"sell_the_news": "warn", "spike_faded": "warn", "positioned": "warn", "confirmed": "", "absorbed": "",
              "flat": "", "reacting": "", "scheduled": "", "no_data": ""}
EVENT_LABEL = {"sell_the_news": "sell the news", "spike_faded": "spike faded", "positioned": "positioned",
               "confirmed": "confirmed", "absorbed": "absorbed", "flat": "flat into it", "reacting": "reacting",
               "scheduled": "scheduled", "no_data": "no candles"}
ACTIVE_EVENT_STATES = ("positioned", "reacting", "sell_the_news", "spike_faded", "confirmed")


def event_traps_html(reads, now_ms: int) -> str:
    """Buy the rumour, sell the news: positioning into each high-impact USD print and what it did after."""
    from core.trades import fmt_when
    if not reads:
        return card_html("Event traps", "<p class='muted'>No high-impact USD prints inside the window (five days either side).</p>",
                         "neutral")
    body = "<div class='ti-rows'>"
    for r in reads:
        trapped = r.trapped
        side = f" · {trapped}{' trapped' if trapped in ('longs', 'shorts') else ''}" if trapped else ""
        label = EVENT_LABEL.get(r.state, r.state)
        if r.state == "sell_the_news" and (r.runup_pct or 0) < 0:
            label = "buy the news"
        nums = " · ".join(x for x in (
            f"into it {r.runup_pct:+.2f}% ({r.runup_z:+.1f}σ)" if r.runup_pct is not None else "",
            f"first hour {r.spike_pct:+.2f}% ({r.spike_z:+.1f}σ)" if r.spike_pct is not None else "",
            f"since {r.since_pct:+.2f}%" if r.since_pct is not None else "",
            f"normal 4h move ±{r.expected_move_pct:.2f}%" if r.expected_move_pct is not None else "") if x)
        body += (f"<div class='ti-cal'><div class='ti-split'><strong>{html.escape(r.title)}</strong>"
                 f"{chip(label + side, EVENT_TONE.get(r.state) or 'outline')}</div>"
                 f"<span>{html.escape(fmt_when(r.time_ms))}</span><span>{html.escape(r.headline)}</span>"
                 + (f"<span class='muted'>{html.escape(nums)}</span>" if nums else "") + "</div>")
    body += ("</div><p class='muted ti-note'>Read from BTC's 1h candles against its own hourly volatility over the "
             "prior week. The calendar has no actual figures, so the surprise is read from the price. Prints in "
             "the same minute count as one.</p>")
    tone = "warn" if any(r.state in ("sell_the_news", "spike_faded", "positioned") for r in reads) else "neutral"
    return card_html("Event traps · buy the rumour, sell the news", body, tone)


NARRATIVE_TONE = {"fresh": "warn", "building": "warn", "running": "outline", "fading": "outline"}


def narratives_html(items) -> str:
    """Which headline stories are rising or dying, and so how much of each is likely priced."""
    if not items:
        return card_html("Narrative shelf-life", "<p class='muted'>No tagged topic has two or more headlines in the "
                         "feed.</p>", "neutral")
    body = "<div class='ti-rows'>"
    for n in items:
        body += (f"<div class='ti-cal'><div class='ti-split'><strong>{html.escape(n.topic.title())}</strong>"
                 f"{chip(n.state, NARRATIVE_TONE.get(n.state, 'outline'))}</div>"
                 f"<span>{html.escape(n.shelf_life)}</span>"
                 f"<span class='muted'>{n.headlines} headlines, {n.recent} in the last 6h · latest: "
                 f"{html.escape(n.latest_title)}</span></div>")
    body += ("</div><p class='muted ti-note'>An attention tracker, not a forecast: topics come from keyword tags and "
             "the feed reaches back about a day and a half, so an age marked + is a floor.</p>")
    return card_html("Narrative shelf-life", body, "neutral")


def predictions_html(preds, now_ms: int, asset: str | None = None, limit: int = 8) -> str:
    """What the crowd is pricing, and whether the quote can actually be filled."""
    if not getattr(preds, "available", False):
        return card_html("Prediction markets",
                         f"<p class='muted'>No odds feed: "
                         f"{html.escape(str(getattr(preds, 'error', '') or 'unavailable'))}.</p>", "neutral")
    markets = list(getattr(preds, "markets", []) or [])
    if asset:
        markets = [m for m in markets if asset in (m.get("assets") or [])]
    tradeable = [m for m in markets if m.get("band") in ("clean", "watch")]
    body = (f"<p><strong>{len(markets)} market(s)</strong>"
            + (" on the Fed, rates and the economy" if asset == "MACRO" else f" mentioning {html.escape(asset)}" if asset else "")
            + f" · {len(tradeable)} with a quote worth quoting</p><div class='ti-rows'>")
    for m in markets[:limit]:
        band = str(m.get("band") or "unknown")
        question = html.escape(str(m.get("question") or ""))[:120]
        url = str(m.get("url") or "")
        linked = (f"<a href='{html.escape(url)}' target='_blank' rel='noopener noreferrer'>{question}</a>"
                  if url.startswith("https://") else question)
        prob = (m.get("probability") or 0) * 100
        days = m.get("days_left")
        assets = " ".join(str(a) for a in (m.get("assets") or [])[:2])
        body += (f"<div class='ti-odds'><div><span class='ti-news-title'>{linked}</span><br><span class='muted'>"
                 f"{html.escape(assets)}{' · ' if assets else ''}volume {fmt_num(m.get('volume_24h'), 0, '$')} · "
                 f"ends in {fmt_num(days, 0) if days is not None else '—'}d</span></div>"
                 f"<div class='ti-odds-p'>{_bar(prob)}<strong>{fmt_num(prob, 1, suffix='%')}</strong></div>"
                 f"<div>{chip(band, BAND_TONE.get(band, 'neutral'))}"
                 + (f"<span class='muted'>{fmt_num(m.get('band_score'), 0)}</span>" if m.get("band_score") is not None else "")
                 + (f"<br><span class='muted'>{html.escape(str(m.get('band_reason')))}</span>"
                    if m.get("band_reason") and band != "clean" else "")
                 + "</div></div>")
    body += "</div>"
    fragile = [m for m in markets[:limit] if m.get("band") == "fragile"]
    if fragile:
        reason = next((str(m.get("band_reason")) for m in fragile if m.get("band_reason")), "")
        body += (f"<p class='muted'><strong>{len(fragile)} of these are fragile.</strong> "
                 + html.escape(reason or "The quote can move or fill badly.")
                 + " A probability on a fragile market is a printed number, not a forecast.</p>")
    attribution = str(getattr(preds, "attribution", "") or "")
    if attribution:
        body += f"<p class='muted ti-note'>{html.escape(attribution)}</p>"
    return card_html("Prediction markets", body, "neutral")


# ---------- the sidebar clock ----------
# Rendered as a self-contained ticking component rather than a formatted string: Streamlit only redraws
# on a rerun, so a server-rendered clock sits frozen at the page-load time, which is worse than none.
CLOCK_HTML = """<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;600&family=Barlow+Condensed:wght@600&display=swap" rel="stylesheet">
<div id="ti-clock" style="font:12px Barlow,system-ui,sans-serif;color:__TEXT__;line-height:1.35">
<div style="font-size:11px;letter-spacing:.08em;text-transform:uppercase;font-weight:600;opacity:.7">Clock</div>
<span id="ti-utc" style="font:600 24px 'Barlow Condensed',Barlow,system-ui,sans-serif"></span><br>
<span id="ti-pkt" style="opacity:.7"></span></div>
<script>
function pad(n){return String(n).padStart(2,'0')}
function tick(){
  var now = new Date();
  // PKT is UTC+5 with no daylight saving, so a fixed offset is exact for every date
  var pkt = new Date(now.getTime() + 5*3600*1000);
  var days = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
  var mons = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  document.getElementById('ti-utc').textContent =
    pad(now.getUTCHours())+':'+pad(now.getUTCMinutes())+':'+pad(now.getUTCSeconds())+' UTC';
  document.getElementById('ti-pkt').textContent =
    '('+pad(pkt.getUTCHours())+':'+pad(pkt.getUTCMinutes())+':'+pad(pkt.getUTCSeconds())+' PKT - '
    + days[pkt.getUTCDay()]+' '+pad(pkt.getUTCDate())+' '+mons[pkt.getUTCMonth()]+')  PKT is UTC+5';
}
tick(); setInterval(tick, 1000);
</script>"""


def clock_html(dark: bool) -> str:
    """Both zones, ticking: UTC first and large, because every candle boundary in this system is a UTC
    boundary; PKT after it in brackets, the zone the trader lives in."""
    return CLOCK_HTML.replace("__TEXT__", palette(dark)["text"])


def rates_html(macro, now_ms: int) -> str:
    """The dollar, the 10-year, the 2-year and the 2s10s spread, each with the date it is from.

    Every value carries its own as-of date because these are daily series published with a lag - a
    reading two days old is normal and is labelled so, rather than presented as live."""
    if not getattr(macro, "available", False):
        return card_html("US macro",
                         f"<p class='muted'>No macro feed: "
                         f"{html.escape(str(getattr(macro, 'error', '') or 'unavailable'))}.</p>", "neutral")
    from core.trades import fmt_date

    rows = ""
    for s in (getattr(macro, "series", {}) or {}).values():
        label = html.escape(str(s.get("label") or s.get("id") or ""))
        if not s.get("available"):
            rows += (f"<tr><td>{label}</td><td colspan='3' class='muted'>"
                     f"{html.escape(str(s.get('note') or 'unavailable'))}</td></tr>")
            continue
        unit = str(s.get("unit") or "")
        is_yield = unit == "%"
        value = fmt_num(s.get("value"), 2, suffix="%" if is_yield else "")
        change = s.get("change")
        if change is None:
            moved = "<span class='muted'>no week-ago value</span>"
        else:
            # yields move in basis points, the dollar index in points
            size = change * 100 if is_yield else change
            text = f"{size:+.0f} bp" if is_yield else f"{size:+.2f}"
            loud = abs(change) >= (0.15 if is_yield else 1.5)
            moved = f"<span class='ti-chip {'warn' if loud else 'neutral'}'>{html.escape(text)}</span>"
        when = html.escape(fmt_date(s.get("as_of_ms")))
        stale = (" <span class='ti-chip down'>stale</span>" if s.get("stale") else "")
        rows += (f"<tr><td>{label}</td><td><strong>{value}</strong></td><td>{moved}</td>"
                 f"<td class='muted'>as of {when}{stale}</td></tr>")

    body = ("<table><thead><tr><th>Series</th><th>Latest</th><th>1 week</th><th>Date</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")
    spread = getattr(macro, "spread_2s10s", None)
    if spread is not None:
        state = "inverted - the market prices cuts ahead" if spread < 0 else "positively sloped"
        body += (f"<p>2s10s spread <strong>{spread * 100:+.0f} bp</strong> "
                 f"<span class='muted'>({html.escape(state)}; both yields from the same day)</span></p>")
    delta = getattr(macro, "delta_2y", None)
    if delta is not None:
        from core.data.macro import delta_2y_read
        read = delta_2y_read(delta)
        tone = {"contraction": "down", "expansion": "up"}.get(read["state"], "neutral")
        body += (f"<p>2-year minus funds rate <strong>{delta * 100:+.0f} bp</strong> "
                 f"{chip(read['label'], tone)} <span class='muted'>({html.escape(read['note'])}; "
                 "both from the same day)</span></p>")
    if getattr(macro, "error", None):
        body += (f"<p class='muted'>Partial: {html.escape(str(macro.error))[:200]}</p>")
    origin = _macro_origin(macro.source)
    body += (f"<p class='muted'>Daily series from {html.escape(origin)}, published with a business-day lag or two - a "
             "reading a couple of days old is normal. A move of 15 bp in a yield or 1.5 points in the "
             "dollar over a week is highlighted.</p>")
    return card_html("US macro", body, "neutral")


def _macro_origin(source: str) -> str:
    names = {"fred": "FRED", "treasury.gov": "the US Treasury yield curve", "newyorkfed.org": "the New York Fed"}
    parts = [p for p in str(source or "").split("+") if p]
    if not parts or any(p not in names for p in parts):
        return str(source)
    if parts == ["fred"]:
        return "FRED"
    if "fred" not in parts:
        return ", ".join(names[p] for p in parts) + " (FRED unreachable)"
    return "FRED, with " + " and ".join(names[p] for p in parts if p != "fred") + " where FRED refused"


def dominance_html(dom, now_ms: int) -> str:
    """Bitcoin's share of the crypto market and where capital is rotating (roadmap item 10)."""
    if not getattr(dom, "available", False):
        return card_html("BTC dominance",
                         f"<p class='muted'>No dominance feed: "
                         f"{html.escape(str(getattr(dom, 'error', '') or 'unavailable'))}.</p>", "neutral")
    from core.data.dominance import is_stale, rotation
    read = rotation(dom)
    tone = {"into_btc": "up", "into_alts": "down"}.get(read["state"], "neutral")
    label = {"into_btc": "rotating into BTC", "into_alts": "rotating to alts", "flat": "no rotation",
             "unknown": "no history yet"}[read["state"]]
    body = f"<div class='ti-big'>{fmt_num(dom.btc_pct, 1)}%</div><p class='muted'>of the crypto market is bitcoin"
    if dom.eth_pct is not None:
        body += f" · ETH {fmt_num(dom.eth_pct, 1)}%"
    if dom.stable_pct is not None:
        body += f" · stablecoins {fmt_num(dom.stable_pct, 1)}%"
    body += "</p>"
    rows = ""
    for what, value in (("24h", dom.change_24h_pp), ("7d", dom.change_7d_pp)):
        text = f"{value:+.2f} pp" if value is not None else "no sample yet"
        rows += f"<div class='ti-split'><span>Share change {what}</span><span>{html.escape(text)}</span></div>"
    if dom.total_mcap_usd:
        cap = f"{fmt_num(dom.total_mcap_usd / 1e12, 2, '$')}T"
        if dom.mcap_change_24h_pct is not None:
            cap += f" ({dom.mcap_change_24h_pct:+.1f}% 24h)"
        rows += f"<div class='ti-split'><span>Whole market</span><span>{html.escape(cap)}</span></div>"
    body += f"<div class='ti-rows'>{rows}</div>"
    body += f"<div class='ti-tags'>{chip(label, tone)}"
    if is_stale(dom, now_ms):
        body += chip("stale", "down")
    body += f"</div><p>{html.escape(read['note'])}.</p>"
    body += ("<p class='muted ti-note'>CoinGecko, read " + html.escape(_age(dom.as_of_ms, now_ms)) + ". The share's "
             "change comes from the dashboard's own samples (one every pass), so it starts empty and fills in "
             "over the first day and week.</p>")
    return card_html("BTC dominance", body, "warn" if read["state"] == "into_alts" else "neutral")


def dollar_html(fx, spot, now_ms: int) -> str:
    """The dollar index reconstructed from the ECB's six rates, against bitcoin over the same week of
    sessions (roadmap item 11)."""
    from core.data.fx import btc_change_between, dollar_read
    from core.trades import fmt_date
    title = "Dollar index · reconstructed"
    if not getattr(fx, "available", False) or getattr(fx, "dxy", None) is None:
        why = (getattr(fx, "dxy_note", None) if getattr(fx, "available", False) else getattr(fx, "error", None)) or "unavailable"
        return card_html(title, f"<p class='muted'>No dollar index: {html.escape(str(why))}.</p>", "neutral")
    btc = btc_change_between(getattr(spot, "frames", None) or {}, fx.dxy_week_ago_ms, fx.dxy_as_of_ms)
    read = dollar_read(fx, btc)
    tone = {"spike_divergence": "down", "spike": "down", "slide": "up"}.get(read["state"], "neutral")
    label = {"spike_divergence": "spike + BTC rally: false-breakout signal", "spike": "dollar spike", "slide": "dollar sliding",
             "quiet": "quiet", "unknown": "no week-ago value"}[read["state"]]
    body = (f"<div class='ti-big'>{fmt_num(fx.dxy, 2)}</div><p class='muted'>ICE's DXY formula on the ECB's fixes of "
            f"{html.escape(fmt_date(fx.dxy_as_of_ms))}")
    if fx.dxy_stale:
        body += " " + chip("stale", "down")
    body += "</p>"
    rows = ""
    for what, value in (("1 week", fx.dxy_change_1w_pct), ("1 month", fx.dxy_change_1m_pct)):
        text = f"{value:+.2f}%" if value is not None else "no earlier value"
        rows += f"<div class='ti-split'><span>Dollar index {what}</span><span>{html.escape(text)}</span></div>"
    rows += ("<div class='ti-split'><span>Bitcoin, same dates</span><span>"
             + (f"{btc:+.1f}%" if btc is not None else "<span class='muted'>no daily candles for those dates</span>") + "</span></div>")
    body += f"<div class='ti-rows'>{rows}</div>"
    body += f"<div class='ti-tags'>{chip(label, tone)}</div><p>{html.escape(read['note'])}.</p>"
    body += ("<p class='muted ti-note'>Rebuilt from the euro, yen, sterling, Canadian dollar, krona and franc at ICE's "
             "fixed weights, on the ECB's daily reference rates rather than live spot: within a few tenths of the real "
             "index and a day behind it by design. A move of 1% in a week is a spike or a slide; a spike while bitcoin "
             "is up 3% between the same two dates is the false-breakout signal.</p>")
    return card_html(title, body, "warn" if read["state"] == "spike_divergence" else "neutral")


def yen_html(fx, macro, now_ms: int) -> str:
    """USD/JPY and the carry-trade read (roadmap item 10): the pace of the yen, and the US-Japan rate gap
    when the owner has set the BoJ rate."""
    if not getattr(fx, "available", False):
        return card_html("Yen carry · USD/JPY",
                         f"<p class='muted'>No USD/JPY feed: "
                         f"{html.escape(str(getattr(fx, 'error', '') or 'unavailable'))}.</p>", "neutral")
    from core.data.fx import yen_read
    from core.trades import fmt_date
    effr = None
    if getattr(macro, "available", False):
        s = (getattr(macro, "series", {}) or {}).get("EFFR") or {}
        effr = s.get("value") if s.get("available") else None
    read = yen_read(fx, effr)
    tone = {"unwind_risk": "down", "carry_on": "up"}.get(read["state"], "neutral")
    label = {"unwind_risk": "unwind risk", "carry_on": "carry on", "quiet": "quiet",
             "unknown": "no week-ago quote"}[read["state"]]
    body = f"<div class='ti-big'>{fmt_num(fx.rate, 2)}</div><p class='muted'>yen per dollar, ECB fix of {html.escape(fmt_date(fx.as_of_ms))}"
    if fx.stale:
        body += " " + chip("stale", "down")
    body += "</p>"
    rows = ""
    for what, value in (("1 week", fx.change_1w_pct), ("1 month", fx.change_1m_pct)):
        text = f"{value:+.2f}%" if value is not None else "no earlier quote"
        rows += f"<div class='ti-split'><span>USD/JPY {what}</span><span>{html.escape(text)}</span></div>"
    boj = fx.boj_rate_pct
    rows += ("<div class='ti-split'><span>BoJ policy rate</span><span>"
             + (f"{boj:.2f}% (hand-set)" if boj is not None else "<span class='muted'>not set</span>") + "</span></div>")
    if effr is not None:
        rows += f"<div class='ti-split'><span>US funds rate</span><span>{effr:.2f}%</span></div>"
    if read["carry_pct"] is not None:
        rows += f"<div class='ti-split'><span>Carry (US minus Japan)</span><span>{read['carry_pct']:+.2f} pp</span></div>"
    body += f"<div class='ti-rows'>{rows}</div>"
    body += f"<div class='ti-tags'>{chip(label, tone)}</div><p>{html.escape(read['note'])}.</p>"
    body += ("<p class='muted ti-note'>A fall of 1.5% or more in a week is the unwind warning (August 2024: "
             "USD/JPY fell about 12% in four weeks and bitcoin lost a quarter in days). The BoJ rate is set by hand "
             "(BOJ_POLICY_RATE_PCT) because it changes only at scheduled meetings.</p>")
    return card_html("Yen carry · USD/JPY", body, "warn" if read["state"] == "unwind_risk" else "neutral")


def exchange_flows_html(f: dict) -> str:
    """Coins arriving on exchanges or leaving them, measured against the past year, with its track record."""
    from core.trades import fmt_date
    if not f.get("available"):
        return card_html("Exchange flows", f"<p class='muted'>Unavailable: {html.escape(str(f.get('note', '')))}.</p>",
                         "neutral")
    tone = {"distribution": "down", "accumulation": "up"}.get(f["state"], "neutral")
    z = f.get("net_7d_z")
    head = {"distribution": "coins arriving on exchanges", "accumulation": "coins leaving exchanges",
            "neutral": "exchange flows within their normal range"}[f["state"]]
    body = (f"<div class='ti-dir {tone}'>{html.escape(f['state'].title())}</div>"
            f"<p>{html.escape(head[0].upper() + head[1:])}: 7-day netflow <strong>{f['net_7d_btc']:+,.0f} BTC</strong>"
            + (f" ({z:+.1f}σ against the past year)" if z is not None else "") + "</p><div class='ti-grid3'>"
            + _kv("Net, last day", f"{f['net_1d_btc']:+,.0f} BTC")
            + _kv("Net, 30 days", f"{f['net_30d_btc']:+,.0f} BTC")
            + _kv("Reserve, 30d", "—" if f.get("reserve_30d_change_btc") is None else
                  f"{f['reserve_30d_change_btc']:+,.0f} BTC ({f['reserve_30d_change_pct']:+.2f}%)")
            + "</div>")
    if f.get("divergence"):
        body += f"<p><span class='ti-chip warn'>price divergence</span> {html.escape(f['divergence'])}.</p>"
    if f.get("inflow_spike"):
        body += (f"<p><span class='ti-chip warn'>inflow spike</span> {f['inflow_1d_btc']:,.0f} BTC sent to exchanges "
                 f"on the last day, {f['inflow_spike_z']:+.1f}σ against the past 90 days.</p>")
    flags = (" · preliminary (Coin Metrics flash figures)" if f.get("preliminary") else "") + \
            (f" · {f['age_days']:.0f} days old" if f.get("stale") else "")
    body += (f"<p class='muted ti-note'>As of {html.escape(fmt_date(f['as_of_ms']))}{html.escape(flags)}. "
             f"{html.escape(f['scope'][0].upper() + f['scope'][1:])}. {html.escape(f['track_record'])}</p>")
    return card_html("Exchange flows · on-chain", body, tone)


def cot_html(cot, now_ms: int) -> str:
    """Who is positioned which way in CME Bitcoin futures, from the CFTC's weekly report.

    The as-of date leads, because this is weekly data: positions as of Tuesday, released Friday, and by
    the following Thursday it describes positioning from before the current weekly candle opened. The
    headline is the COT index - where the large speculators' net sits within its own 52-week range -
    because that, not the raw number, is what says whether the trade is crowded."""
    if not getattr(cot, "available", False):
        return card_html("CME Bitcoin positioning (CFTC)",
                         f"<p class='muted'>No positioning report: "
                         f"{html.escape(str(getattr(cot, 'error', '') or 'unavailable'))}.</p>", "neutral")
    from core.data.cot import CROWDED_LONG, CROWDED_SHORT
    from core.trades import fmt_date

    when = html.escape(fmt_date(cot.as_of_ms)) if cot.as_of_ms else "unknown"
    age = cot.age_days
    # the weekday comes from the date itself: holiday weeks move the as-of day off its usual Tuesday
    body = (f"<p><strong>Positions as of {when}</strong> <span class='muted'>· released the following Friday"
            + (f" · {age:.0f} days old" if age is not None else "") + "</span>")
    if cot.stale:
        body += (" <span class='ti-chip down'>stale</span></p><p class='muted'>Older than this report "
                 "should ever be - a release was missed, as happens during a US government shutdown. "
                 "Do not read this as current positioning.</p>")
    else:
        body += "</p>"

    def contracts(n):
        if n is None:
            return "—"
        text = f"{n:+,} contracts"
        if cot.contract_btc:
            text += f" (~{n * cot.contract_btc:+,.0f} BTC)"
        return text

    index = cot.cot_index
    if index is None:
        body += (f"<p class='muted'>Not enough history for a positioning index "
                 f"({cot.weeks_in_index} weeks; needs 26).</p>")
    else:
        if index >= CROWDED_LONG:
            read, tone = "crowded long", "down"
        elif index <= CROWDED_SHORT:
            read, tone = "crowded short", "up"
        else:
            read, tone = "neither extreme", "neutral"
        body += (f"<p>Large speculators: <span class='ti-chip {tone}'>{html.escape(read)}</span> "
                 f"<strong>{index:.0f} of 100</strong> <span class='muted'>against their own "
                 f"{cot.weeks_in_index}-week range</span></p>")

    rows = [("Large speculators (net)", contracts(cot.spec_net),
             f"{cot.spec_net_change:+,} on the week" if cot.spec_net_change is not None else ""),
            ("Commercials (net)", contracts(cot.commercial_net), ""),
            ("Small traders (net)", contracts(cot.small_trader_net), ""),
            ("Open interest", f"{cot.open_interest:,} contracts" if cot.open_interest is not None else "—",
             f"{cot.open_interest_change:+,} on the week" if cot.open_interest_change is not None else "")]
    body += "<table><tbody>" + "".join(
        f"<tr><td>{html.escape(a)}</td><td><strong>{html.escape(b)}</strong></td>"
        f"<td class='muted'>{html.escape(c)}</td></tr>" for a, b, c in rows) + "</tbody></table>"

    traders = cot.traders or {}
    if traders.get("commercials_long") is not None and traders.get("commercials_short") is not None:
        body += (f"<p class='muted'>Commercials are only {traders['commercials_long']} long and "
                 f"{traders['commercials_short']} short traders here, so their net is a handful of "
                 "hedgers rather than a market read; the speculators are the signal.</p>")
    body += (f"<p class='muted'>{html.escape(cot.market or 'CME Bitcoin')}. Weekly data - context for "
             "the weekly and monthly view, never for an intraday call. A reading of "
             f"{CROWDED_LONG}+ is conventionally crowded long, {CROWDED_SHORT} or below crowded short.</p>")
    return card_html("CME Bitcoin positioning (CFTC)", body, "warn" if cot.stale else "neutral")


# ---------- Industry layout: hero, header bar, rail ----------

DIR_GLYPH = {"BULLISH": "▲", "BEARISH": "▼"}


def _left(ms: int) -> str:
    mins = max(0, int(ms // 60_000))
    if mins >= 1440:
        return f"{mins // 1440}d {(mins % 1440) // 60:02d}h"
    return f"{mins // 60}h {mins % 60:02d}m"


def desk_hero_html(number: int, profile, category, now_ms: int) -> str:
    """The desk's title block and the countdown to the candle its summary is pinned to.

    The countdown is the one number on the desk that changes the reading of everything else: a summary
    anchored three minutes before its candle closes is about to be scored, not about to be acted on."""
    from core.trades import fmt_when

    opened, closes = profile.window_open(now_ms), profile.window_close(now_ms)
    span = max(1, closes - opened)
    pct = min(100, max(0, round(100 * (now_ms - opened) / span)))
    tfs = " / ".join(profile.timeframes)
    meta = "".join(f"<span>{html.escape(x)}</span>" for x in (
        f"{category.chart_tf} chart · {category.context_tf} context", f"Reads {tfs}",
        f"Judges the next {profile.horizon}", f"Anchored to the {profile.window_label} candle"))
    return (f"<div class='ti-hero'><div class='ti-hero-main'>"
            f"<span class='ti-kicker'>{number:02d} · Desk</span><h1>{html.escape(profile.label)}</h1>"
            f"<div class='ti-hero-meta'>{meta}</div></div>"
            f"<div class='ti-countdown blueprint'>{CORNERS}"
            f"<div class='ti-countdown-top'><span>{html.escape(profile.window_title)} candle closes in</span>"
            f"<span>{pct}% elapsed</span></div>"
            f"<span class='ti-countdown-left'>{_left(closes - now_ms)}</span>"
            f"<div class='ti-bar'><div style='width:{pct}%'></div></div>"
            f"<span class='ti-countdown-at'>{html.escape(fmt_when(closes))}</span></div></div>")


def engine_hero_html(number: int, title: str, sub: str) -> str:
    return (f"<div class='ti-hero'><div class='ti-hero-main'><span class='ti-kicker'>{number:02d} · Engine</span>"
            f"<h1>{html.escape(title)}</h1><p class='ti-hero-p'>{html.escape(sub)}</p></div></div>")


def market_label(symbol: str | None) -> str:
    """The market the candles came from: the BTC perpetual, or spot when the perp feed is down."""
    return "BTC perp" if symbol and "perp" in symbol else "BTC / USD spot"


def top_bar_html(price, change_pct, updated: str, symbol: str | None = None) -> str:
    """BTC price, its 24h move and the snapshot time - the line every screen is read against."""
    tone = "" if change_pct is None else ("up" if change_pct >= 0 else "down")
    change = "" if change_pct is None else f"<span class='ti-top-chg {tone}'>{fmt_pct(change_pct)} 24h</span>"
    return (f"<div class='ti-top'><span class='ti-label'>{html.escape(market_label(symbol))}</span>"
            f"<span class='ti-top-price'>{fmt_num(price, 0, '$')}</span>{change}"
            f"<span class='ti-top-upd'>{html.escape(updated)}</span></div>")


GAMMA_READ = {
    "positive": ("POSITIVE GAMMA · BALANCE", "up",
                 "Dealers hedge against the move: they sell rallies and buy dips. Expect a range. "
                 "Fade the edges toward the walls, target the point of control, and do not trust breakouts."),
    "negative": ("NEGATIVE GAMMA · IMBALANCE", "down",
                 "Dealers hedge with the move: they chase it. Expect expansion. Ride momentum, enter on "
                 "VWAP pullbacks, and use the walls as targets rather than as ceilings."),
}


def gamma_bar_html(g: dict | None, price: float | None = None, desk: str = "") -> str:
    """The regime every desk trades inside: dealer gamma from the Deribit chain, with its key levels."""
    if not g or not g.get("available"):
        why = (g or {}).get("note") or "options chain unavailable"
        return (f"<div class='ti-gamma neutral'><i class='ti-gamma-mark'></i><span class='ti-gamma-reg'>GAMMA REGIME UNKNOWN</span>"
                f"<span class='ti-gamma-play'>{html.escape(why)}</span></div>")
    label, tone, play = GAMMA_READ.get(g.get("regime"), ("GAMMA NEUTRAL", "neutral", "Net dealer gamma is flat at spot."))
    zgl = g.get("zero_gamma_level")
    side = ""
    if zgl and price:
        side = f" · price {'above' if price >= zgl else 'below'} the flip by {fmt_num(abs(price - zgl), 0, '$')}"
    net = g.get("net_gex_usd_per_1pct")
    net_txt = "—" if net is None else f"{'+' if net >= 0 else '-'}${abs(net) / 1e6:,.1f}M"
    levels = [("Put wall", g.get("put_wall")), ("Zero gamma", zgl), ("Max gamma", g.get("max_gamma_strike")),
              ("Call wall", g.get("call_wall"))]
    lv = "".join(f"<span><b>{n}</b> {fmt_num(v, 0, '$')}</span>" for n, v in levels)
    n_exp = len(g.get("expiries") or [])
    days = g.get("horizon_days") or 30
    scope = (f"{desk}: options settling in the next " + ("24 hours" if days == 1 else f"{days:g} days")) if desk else ""
    tip = (f"Net GEX {net_txt} per 1% move, from {g.get('options_used', 0)} options across {n_exp} expiries in the "
           f"next {'24 hours' if days == 1 else f'{days:g} days'}. Assumes the naive dealer sign: calls positive, puts negative. "
           "Real dealer positioning is not published.")
    return (f"<div class='ti-gamma {tone}' title='{html.escape(tip)}'><i class='ti-gamma-mark'></i>"
            f"<span class='ti-gamma-reg'>{label}</span>"
            + (f"<span class='ti-gamma-scope'>{html.escape(scope)}</span>" if scope else "") +
            f"<span class='ti-gamma-net'>net {net_txt} / 1%{html.escape(side)}</span>"
            f"<span class='ti-gamma-lv'>{lv}</span>"
            f"<span class='ti-gamma-play'>{html.escape(play + _wall_sides(g, price))}</span></div>")


def _wall_sides(g: dict, price: float | None) -> str:
    """A call wall is normally above price (a ceiling) and a put wall below (a floor). On a short expiry
    either can sit on the other side - big open interest at a strike price has already crossed - and then
    "ceiling" and "floor" read backwards, so the bar says what they are instead."""
    if not price:
        return ""
    cw, pw = g.get("call_wall"), g.get("put_wall")
    odd = [f"the call wall ({fmt_num(cw, 0, '$')}) is below price" if cw and cw < price else "",
           f"the put wall ({fmt_num(pw, 0, '$')}) is above price" if pw and pw > price else ""]
    odd = [o for o in odd if o]
    if not odd:
        return ""
    one = len(odd) == 1
    return (" Note: " + " and ".join(odd) + f". Price has already crossed {'that strike' if one else 'those strikes'}, so "
            f"read {'it as a level' if one else 'them as levels'} price may be pulled back to, not as a ceiling or a floor.")


def rail_tone(verdict, analysis) -> str:
    """up, down or neutral for the desk's current call, so the rail can colour its read."""
    d = (verdict.anchored.direction if verdict is not None else
         analysis.direction.direction if analysis is not None else "")
    return tone_for_direction(d)


def rail_style_html(tones: list[str], timeframes: list[str], dark: bool, signal: bool) -> str:
    """Per-desk rules for the rail: each read in its direction's colour (green and red when signal colours
    are on, steel and ink when not), and the chart timeframe set beside the desk's name. Generated per run
    because Streamlit gives no way to style one radio caption differently from the next."""
    pal = palette(dark, signal)
    colour = {"up": pal["up"], "down": pal["down"], "neutral": pal["muted"]}
    # the n-th option is the n-th child of the radio group, whether Streamlit renders each option as a
    # bare label or wraps it: label:nth-of-type matched every option as the first once it was wrapped
    opt = 'section[data-testid="stSidebar"] [role="radiogroup"] > :nth-child'
    rules = []
    for i, (tone, tf) in enumerate(zip(tones, timeframes), start=1):
        rules.append(f"{opt}({i}) [data-testid=\"stCaptionContainer\"] p {{ color: {colour.get(tone, pal['muted'])} !important; }}")
        rules.append(f"{opt}({i}) [data-testid=\"stMarkdownContainer\"] p::after {{ content: \"{html.escape(tf)}\"; "
                     f"font-family: 'Barlow', sans-serif; font-weight: 400; font-size: 0.75rem; "
                     f"letter-spacing: 0; text-transform: none; color: {pal['muted']}; margin-left: 10px; }}")
    return "<style>" + "\n".join(rules) + "</style>"


def rail_read(verdict, analysis) -> str:
    """The one-line read under a desk in the rail: the anchored call if there is one, else the live read."""
    if verdict is not None:
        d, c = verdict.anchored.direction, verdict.anchored.confidence
    elif analysis is not None:
        d, c = analysis.direction.direction, analysis.direction.confidence
    else:
        return "no data"
    return f"{DIR_GLYPH.get(d, '◆')} {d} · {c:.0%}"


def chart_head_html(a, signal: bool = False, symbol: str | None = None, call_tf: str | None = None) -> str:
    """The chart's title and legend, as the design frames the figure. `call_tf` is the desk's own candle:
    when the chart is a coarser view, the title says so and names the candle the call was made on."""
    legend = ("<span><i class='sw ema21'></i>EMA 21</span><span><i class='sw ema50'></i>EMA 50</span>"
              "<span><i class='sw up'></i>up</span><span><i class='sw down'></i>down</span>"
              "<span title='The volatility envelope drawn as bars: body ±0.5σ, wick ±1σ. Not predicted candles.'>"
              "<i class='sw env'></i>envelope</span>")
    # the series legend is drawn inside the chart itself (it also covers EMA 100/200 and the forecast),
    # so the frame carries the title only rather than a second, shorter legend
    del legend
    view = f" view · call on {html.escape(call_tf)}" if call_tf and call_tf != a.chart_tf else ""
    return (f"<div class='ti-chart-head'><span class='ti-chart-title'>{html.escape(market_label(symbol))} · {html.escape(a.chart_tf)}{view}</span>"
            "</div>")


# ---------- the timeframe cascade (bias / anchor / engine) ----------
CASCADE_TONE = {"A": "up", "B": "warn", "C": "down", "N": "neutral", "?": "neutral"}
ROLE_WORDS = {"bias": "Bias · sets the vector", "anchor": "Anchor · the candle being called",
              "engine": "Engine · where change shows first"}


CHECK_WORDS = {"close_outside_value": "close outside value", "volume_expansion": "volume expansion",
               "vwap_acceptance": "VWAP acceptance"}


def value_breaks_html(reads: dict) -> str:
    """The desk's value-area breaks on 1H/4H/1D: the latest one on each, which of the three conditions it
    met, and what came after it. Computed from completed candles in code."""
    rows = ""
    tone = "neutral"
    for tf, r in reads.items():
        if not r.available:
            rows += f"<tr><td><strong>{html.escape(tf)}</strong></td><td class='muted' colspan='2'>{html.escape(r.note or r.headline)}</td></tr>"
            continue
        # a held break reads in its own direction; a failed one in the opposite one (a failed break down is
        # a bear trap, which is bullish); an unqualified poke has no direction yet
        cls = "muted"
        if r.state in ("qualified", "pullback"):
            cls = "up" if r.direction == "up" else "down"
        elif r.state == "failed":
            cls = "down" if r.direction == "up" else "up"
        if cls != "muted":
            tone = cls
        detail = ""
        if r.state != "none":
            ticks = " · ".join(f"<span style='white-space:nowrap'>{'■' if ok else '□'} {CHECK_WORDS[k]}</span>"
                               for k, ok in r.checks)
            when = "the last completed candle" if r.bars_ago == 0 else f"{r.bars_ago} candles ago"
            detail = (f"edge {fmt_num(r.edge, 0, '$')} · VWAP {fmt_num(r.vwap, 0, '$')} · volume "
                      f"{'—' if r.volume_ratio is None else f'{r.volume_ratio:.1f}x'} median · broke {when}<br>{ticks}")
            if r.pullback_bars_ago is not None:
                detail += f"<br>first pullback {'on the last completed candle' if r.pullback_bars_ago == 0 else f'{r.pullback_bars_ago} candles ago'}"
        rows += (f"<tr><td><strong>{html.escape(tf)}</strong></td><td class='{cls}'>{html.escape(r.headline)}</td>"
                 f"<td class='muted'>{detail}</td></tr>")
    body = (f"<table class='ti-cascade'><tbody>{rows}</tbody></table>"
            "<p class='muted ti-note'>A break counts only when a completed candle closes outside the value area "
            "with volume at least 1.5x its 20-candle median and on the far side of VWAP anchored at the open of "
            "the next timeframe up. Read on 1H, 4H and 1D only.</p>")
    return card_html("Value-area breaks", body, tone)


def harmonics_html(found: dict) -> str:
    """Harmonic patterns on the desk's 1H/4H/1D, valid only beside a VWAP, value-area or gamma level."""
    from core.indicators.harmonics import TRACK_RECORD
    rows, tone = "", "neutral"
    for tf, hs in found.items():
        for h in hs:
            cls = ("up" if h.side == "bullish" else "down") if h.valid else "muted"
            if h.valid and tone == "neutral":
                tone = cls
            stage = h.stage.replace("_", " ")
            extra = (f" · {h.distance_pct:+.2f}% from price" if h.distance_pct is not None else "")
            rows += (f"<tr><td><strong>{html.escape(tf)}</strong></td>"
                     f"<td class='{cls}'>{html.escape(h.side.title() + ' ' + h.name)}</td>"
                     f"<td>{chip(stage, 'warn' if h.stage == 'in_zone' else 'outline')} "
                     f"{chip('valid' if h.valid else 'unconfirmed', 'accent' if h.valid else 'outline')}"
                     + (f" {chip('RSI divergence', 'accent')}" if h.rsi_divergence else "")
                     + "</td>"
                     f"<td class='muted'>zone {fmt_num(h.prz[0], 0, '$')}–{fmt_num(h.prz[1], 0, '$')}{extra}"
                     f" · targets {fmt_num(h.targets[0], 0, '$')} / {fmt_num(h.targets[1], 0, '$')}"
                     f" · invalid past {fmt_num(h.invalidation, 0, '$')}"
                     + (f"<br>at the zone: {html.escape(', '.join(h.confluence))}" if h.confluence else "")
                     + (f"<br>{html.escape(h.rsi_read)}" if h.rsi_read else "")
                     + "</td></tr>")
    if not rows:
        body = ("<p class='muted'>No Gartley, Bat, Butterfly, Crab or Cypher forming, in its zone or just "
                f"completed on {', '.join(found) or 'the 1H, 4H or 1D'}.</p>")
    else:
        body = f"<table class='ti-cascade'><tbody>{rows}</tbody></table>"
    body += ("<p class='muted ti-note'>Swings from an ATR zigzag on completed candles; ratios to the standard "
             "XABCD tables. A pattern is valid only when its reversal zone sits on a VWAP, value-area or gamma "
             "level. The second confirmation is a regular RSI divergence at D: price goes past B, RSI(14) does "
             "not. "
             f"{html.escape(TRACK_RECORD)}</p>")
    return card_html("Harmonic patterns", body, tone)


def cascade_html(c, invalidation: float | None = None, price: float | None = None) -> str:
    """The desk's cascade: which state it is in, what that means, and each timeframe's read.

    The state is computed in code from the candles; this card only reports it. A control shift that has
    also closed beyond the desk's own anchored invalidation says so, because that is the stronger case."""
    arrows = {"bullish": "▲ bullish", "bearish": "▼ bearish", "neutral": "◆ neutral"}
    tone = CASCADE_TONE.get(c.state, "neutral")
    if c.state == "A" and c.bias is not None:
        tone = "up" if c.bias.direction == "bullish" else "down"
    body = (f"<div class='ti-split'><div class='ti-dir {tone}'>State {html.escape(c.state)} · "
            f"{html.escape(c.title)}</div></div><p>{html.escape(c.playbook)}</p>")
    if c.state == "C" and invalidation is not None and price is not None and c.bias is not None:
        broke = price < invalidation if c.bias.direction == "bullish" else price > invalidation
        if broke:
            body += (f"<p><span class='ti-chip down'>beyond invalidation</span> Price {fmt_num(price, 0, '$')} "
                     f"is also past the anchored invalidation at {fmt_num(invalidation, 0, '$')}.</p>")
    rows = ""
    for r in (c.bias, c.anchor, *c.engine):
        if r is None:
            continue
        d = arrows.get(r.direction, r.direction) if r.available else "not enough candles"
        cls = {"bullish": "up", "bearish": "down"}.get(r.direction, "muted") if r.available else "muted"
        rows += (f"<tr><td><strong>{html.escape(r.timeframe)}</strong></td><td class='muted'>{ROLE_WORDS[r.role]}</td>"
                 f"<td class='{cls}'>{html.escape(d)}</td>"
                 f"<td class='muted'>EMA {html.escape(r.ema)} · structure {html.escape(r.structure)}</td></tr>")
    body += f"<table class='ti-cascade'><tbody>{rows}</tbody></table>"
    if c.vwap is not None:
        body += (f"<p class='muted'>VWAP from the open of the current {html.escape(c.bias.timeframe if c.bias else '')} "
                 f"candle: <strong>{fmt_num(c.vwap, 0, '$')}</strong>"
                 + (f" · {c.closes_beyond_vwap} completed {html.escape(c.engine[-1].timeframe)} closes against the bias"
                    if c.closes_beyond_vwap and c.engine else "") + "</p>")
    if c.pullback:
        pb = c.pullback
        body += ("<span class='ti-label'>Pullback bands · how deep is still normal on the "
                 f"{html.escape(pb['timeframe'])}</span><div class='ti-grid3'>"
                 + _kv("50th", fmt_num(pb["p50"], 0, "$")) + _kv("80th", fmt_num(pb["p80"], 0, "$"))
                 + _kv("95th", fmt_num(pb["p95"], 0, "$"), "down") + "</div>")
    body += ("<p class='muted ti-note'>Read from the candles in code, not by a model. The engine timeframes warn "
             "early; only the bias and the anchor set the call.</p>")
    return card_html("Timeframe cascade", body, tone)


# ---------- the forecast pane (his Section 8) ----------
FORECAST_HORIZON = {"next 4h": "next 4 hours", "next 24h": "next 24 hours"}


def forecast_html(f, tr, horizon_label: str) -> str:
    """The odds beside the forecast chart: where the median path ends, the 68% range, the chance of
    finishing higher, the chance of trading at each level, the path candle by candle in UTC and PKT, and
    how the same model has done on this desk's own history."""
    from core.trades import fmt_when
    from core.indicators.volatility import memory_label

    horizon = FORECAST_HORIZON.get(horizon_label, horizon_label)
    if not getattr(f, "available", False):
        return card_html(f"Forecast · {horizon}", f"<p class='muted'>No forecast: {html.escape(f.reason)}.</p>")
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    end_ms = f.steps[-1].time_ms + f.bar_ms if f.steps else None
    body = (f"<p>Most likely path ends near <strong>{money(f.end_median)}</strong> by "
            f"{html.escape(fmt_when(end_ms))}.</p>"
            f"<p>68% range <strong>{money(f.end_low)} to {money(f.end_high)}</strong> · "
            f"chance it ends higher <strong>{f.p_up:.0%}</strong></p>")
    reachable = [lv for lv in f.levels if lv.p_touch >= 0.01]   # a wall 10% away at 0% is not a level today
    if reachable:
        rows = "".join(f"<tr><td>{html.escape(lv.label)}</td><td>{money(lv.price)}</td>"
                       f"<td><strong>{lv.p_touch:.0%}</strong></td></tr>" for lv in reachable)
        body += ("<p class='muted'>Chance price trades at each level before the horizon ends:</p>"
                 "<table><thead><tr><th>Level</th><th>Price</th><th>Odds</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>")
    rows = "".join(f"<tr><td>{html.escape(fmt_when(s.time_ms + f.bar_ms))}</td><td>{money(s.close)}</td>"
                   f"<td class='muted'>{money(s.band_low)} to {money(s.band_high)}</td>"
                   f"<td>{s.p_above_now:.0%}</td></tr>" for s in f.steps)
    body += ("<table><thead><tr><th>Candle closes</th><th>Path</th><th>68% range</th><th>Above now</th></tr></thead>"
             f"<tbody>{rows}</tbody></table>")

    if tr is not None and tr.origins and tr.band_hit is not None:
        lean = ""
        if tr.direction_hit is not None and tr.base_up is not None:
            edge = tr.direction_hit - max(tr.base_up, 1 - tr.base_up)
            verdict = ("the lean beat simply betting on the usual direction"
                       if edge > 0.02 else "the lean has no proven edge here. Read the range, not the lean")
            lean = (f" The path's lean was right {tr.direction_hit:.0%} of the time, while price rose "
                    f"{tr.base_up:.0%} of the time anyway: {verdict}.")
        body += (f"<p class='muted'>Track record, replayed on this desk's last {tr.origins:,} candles: the 68% "
                 f"range held {tr.band_hit:.0%} of the time (aim: 68%).{html.escape(lean)}</p>")
    memory = memory_label(f.hurst)
    parts = [f"Hurst {f.hurst:.2f} ({memory})" if f.hurst is not None else "no Hurst reading (short history)",
             "volatility of the last 50 candles"]
    if f.gamma_regime:
        parts.append(f"{f.gamma_regime} dealer gamma ({'narrows' if f.gamma_scale < 1 else 'widens'} the range "
                     f"{abs(1 - f.gamma_scale):.0%}; not testable on history)")
    body += (f"<p class='muted ti-note'>The path is the median of 4,000 simulated paths, not a promise: built from "
             f"{html.escape(', '.join(parts))}. Hollow candles are the path; the dashed lines are the 68% range.</p>")
    return card_html(f"Forecast · {horizon}", body, "neutral")


# ---------- 1-agent vs 15-agent ----------
MODE_WORDS = {"1-agent": "1-agent · one model reading the whole state",
              "15-agent": "15-agent · ten specialists, a volatility agent, two desks, accuracy, Director"}


def plan_html(plan) -> str:
    """The plan as numbers - what the alerts will watch."""
    if plan is None:
        return ""
    if plan.side == "NONE":
        return card_html("Plan · no trade", f"<p>{html.escape(plan.why_none or 'No edge in this data.')}</p>")
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    tone = "down" if plan.side == "SHORT" else "up"
    # _kv takes escaped values: everything below is a number or a word the schema fixes, except the
    # confirmation lines, which _li escapes
    body = ("<div class='ti-grid4'>"
            + _kv("Side", plan.side) + _kv("Entry zone", f"{money(plan.zone_low)} – {money(plan.zone_high)}")
            + _kv("Stop", money(plan.stop)) + _kv("Targets", " · ".join(money(t) for t in plan.targets))
            + "</div><div class='ti-grid4'>"
            + _kv("Confirms on", f"{plan.confirm_timeframe} close {'below' if plan.side == 'SHORT' else 'above'} "
                                 f"{money(plan.confirm_close)}" if plan.confirm_close else plan.confirm_timeframe)
            + _kv("Taker buy/sell", (f"{'below' if plan.side == 'SHORT' else 'above'} {plan.taker_ratio_limit:.2f}"
                                    if plan.taker_ratio_limit else "—"))
            + _kv("Risk · leverage", f"{plan.risk_pct or '—'}% · {plan.max_leverage or '—'}x")
            + _kv("Valid for", f"{plan.expires_hours:.0f}h") + "</div>")
    if plan.confirmations:
        body += "<span class='ti-label'>Confirmation rules</span>" + _li(plan.confirmations)
    if getattr(plan, "event_regime", ""):
        body += (f"<p>Made inside the {html.escape(plan.event_regime)} event regime: size halved by the regime rule, "
                 "stop asked for beyond the next structural level. The day plan's no-range rule is the day plan's.</p>")
    return card_html(f"Plan · {plan.side.lower()} · watched by the alerts", body, tone)


def cases_html(report) -> str:
    """The bull case and the bear case side by side, with how strongly each is held."""
    if not report.desks:
        return ""
    cols = ""
    for side in ("bullish", "bearish"):
        d = report.desks.get(side)
        if d is None:
            continue
        cols += (f"<div><div class='ti-split'><span class='ti-h4'>{'Bull' if side == 'bullish' else 'Bear'} case</span>"
                 f"<span class='muted'>conviction {d.conviction:.0f}/10</span></div>"
                 f"{_bar(d.conviction * 10, 'up' if side == 'bullish' else 'down')}<p>{html.escape(d.summary)}</p>"
                 + (_li(d.convergence[:4]) if d.convergence else "") + "</div>")
    return f"<div class='ti-two'>{cols}</div>"


def compare_html(r1, r15) -> str:
    """The two pipelines on one table: the call, the odds, the plan and what each cost."""
    same = bool(r1.snapshot_id and r1.snapshot_id == r15.snapshot_id)

    def call(r):
        d = r.director
        if d is None:
            return "failed", "—", "—"
        top = max(d.scenarios, key=lambda s: s.probability)
        return CLASS_WORDS.get(d.trap_classification, d.trap_classification), \
            f"{html.escape(top.name)} · {top.probability:.0f}%", \
            html.escape(d.trade_plan.new_entry_conditions[:220])

    def plan(r):
        p = r.plan
        if p is None:
            return "none written"
        if p.side == "NONE":
            return "no trade"
        return (f"{p.side} {fmt_num(p.zone_low, 0, '$')}–{fmt_num(p.zone_high, 0, '$')} · stop "
                f"{fmt_num(p.stop, 0, '$')} · T1 {fmt_num(p.targets[0], 0, '$')}")

    def cost(r):
        return f"{len(r.runs)} calls · {r.wall_time_s:.0f}s · {r.total_tokens:,} tokens"

    c1, c15 = call(r1), call(r15)
    rows = [("Classification", c1[0], c15[0]), ("Main scenario", c1[1], c15[1]),
            ("Entry conditions", c1[2], c15[2]), ("Plan as numbers", plan(r1), plan(r15)),
            ("Bull · bear conviction",
             " · ".join(f"{r1.desks[s].conviction:.0f}" for s in ("bullish", "bearish") if s in r1.desks) or "—",
             " · ".join(f"{r15.desks[s].conviction:.0f}" for s in ("bullish", "bearish") if s in r15.desks) or "—"),
            ("Cost", cost(r1), cost(r15)), ("Report", r1.report_id, r15.report_id)]
    body = ("<table><thead><tr><th></th><th>1-agent</th><th>15-agent</th></tr></thead><tbody>"
            + "".join(f"<tr><td class='muted'>{html.escape(k)}</td><td>{a}</td><td>{b}</td></tr>" for k, a, b in rows)
            + "</tbody></table>")
    note = ("Both read the same market snapshot." if same else
            "These two read different snapshots, so they are not like for like: use Run both to compare fairly.")
    return card_html("1-agent vs 15-agent", body + f"<p class='muted ti-note'>{note}</p>", "neutral")


def scorecard_html(cards: dict) -> str:
    """How each pipeline's calls turned out, scored by the same rules."""
    def rate(h):
        return f"{h.rate:.0%} of {h.n}" if h.n else "not scored yet"
    rows = ""
    for mode in ("1-agent", "15-agent"):
        c = cards.get(mode)
        if c is None:
            rows += f"<tr><td>{mode}</td><td colspan='4' class='muted'>no reports yet</td></tr>"
            continue
        p = c["plans"]
        plans = (f"{p.get('target', 0)} target · {p.get('stop', 0)} stop · {p.get('cancelled', 0)} cancelled · "
                 f"{p.get('not_triggered', 0)} never triggered · {p.get('open', 0)} open" if sum(p.values()) else "—")
        rows += (f"<tr><td><strong>{mode}</strong></td><td>{c['reports']}</td><td>{rate(c['h24'])}</td>"
                 f"<td>{rate(c['d7'])}</td><td>{plans}</td></tr>")
    body = ("<table><thead><tr><th>Pipeline</th><th>Reports</th><th>Call right, 24h</th><th>Call right, 7d</th>"
            f"<th>Plans</th></tr></thead><tbody>{rows}</tbody></table>"
            "<p class='muted ti-note'>The trap call is scored by where price is 24h and 7 days later. A plan is "
            "scored as traded: price reaches the zone, a candle closes beyond the confirmation level, then stop "
            "or first target, whichever is touched first. Fewer than 10 scored reports is too few to choose on.</p>")
    return card_html("Scorecard · 1-agent vs 15-agent", body, "neutral")


# ---------- the summary box at the foot of every desk ----------
def layman_summary_html(a: CategoryAnalysis, label: str, derivs: dict | None, fear_greed: int | None,
                        now_ms: int, evidence=None) -> str:
    """His Section 9 (v22), in his layout, at the foot of every desk: big picture, timeline, the zone and
    why, three targets, the safety line, the seven confluences, the directive, the warning."""
    from core.layman_summary import lines

    s = lines(a, derivs, fear_greed, now_ms, evidence)
    e = lambda t: html.escape(t, quote=False)  # noqa: E731
    long = s["side"] == "LONG"
    first = "the first high to expect" if long else "the first low to expect"
    marks = {True: ("✔", "up"), False: ("✘", "down"), None: ("–", "muted")}
    rows = "".join(f"<li class='{marks[c['agrees']][1]}'>{marks[c['agrees']][0]} {e(c['label'][0].upper() + c['label'][1:])}: "
                   f"{e(c['note'])}</li>" for c in s["confluences"]) or "<li class='muted'>– No level to judge against.</li>"
    verb = "Buy" if long else "Sell" if s["side"] == "SHORT" else "No zone"
    zone_line = f"{verb} {e(s['entry'])} · {e(s['bias'])}" if s["entry"] != "—" else e(s["bias"])
    tone = {"TRADE": "up" if long else "down", "WAIT": "warn"}.get(s["verdict"], "muted")
    return (f"<div class='ti-read ti-layman'><span class='ti-kicker'>Summary · {html.escape(label)}</span>"
            f"<p><strong>🧭 BIG PICTURE</strong><br>{e(s['summary'])}</p>"
            + (f"<p class='ti-directive warn'><strong>🛋 WEEKEND TAPE</strong><br>{e(s['weekend']['note'])}</p>"
               if s.get("weekend") else "")
            + (f"<p class='ti-directive {'up' if s['anomaly']['side'] == 'LONG' else 'down'}'><strong>🪤 ANOMALY TRAP</strong><br>"
               f"{e(s['anomaly']['headline'])}</p>" if s.get("anomaly") else "")
            + "<p><strong>🕒 TIMELINE</strong></p><ul>"
            f"<li>Now: {e(s['phase_now'])}</li>"
            f"<li>Turning window: {e(s['window1'])}</li></ul>"
            f"<p class='muted ti-note'>Kill zones, measured: {e(s['kill_zones'])}</p>"
            f"<p><strong>🎯 BOUNCE ZONE</strong><br>{zone_line}<br><span class='muted'>Why: {e(s['zone_why'])}</span></p>"
            "<p><strong>📈 TARGETS</strong></p><ul>"
            f"<li>Target 1 ({first}): {e(s['target1'])}</li>"
            f"<li>Target 2: {e(s['target2'])}</li>"
            f"<li>Target 3: {e(s['target3'])}</li></ul>"
            f"<p><strong>🛡 SAFETY LINE</strong><br>{e(s['safety'])}</p>"
            f"<p><strong>✅ VERIFIED CONFLUENCES · {e(s['score'])}, 3 needed</strong></p><ul class='ti-confl'>{rows}</ul>"
            f"<p class='ti-directive {tone}'><strong>📣 DIRECTIVE</strong><br>{e(s['directive'])}</p>"
            f"<p><strong>⚠️ WARNING</strong><br>{e(s['warning'])}</p>"
            "<p class='muted ti-note'>Levels come from this desk's own analysis; the zone is the nearest level the "
            "bias acts from, a quarter ATR either side. The trade box opens only when three of the seven "
            "confluences agree, each read from its own feed. Not trading advice.</p></div>")


def sine_experimental_html(warning, ny_now: bool, record, history_note: str = "") -> str:
    """The sine-wave turn warning, labelled EXPERIMENTAL on every line that could be read as a call."""
    from core.indicators import sine_wave as sw
    from core.trades import fmt_date, fmt_when

    if warning is not None:
        way = "a turn UP (cycle bottom)" if warning.side == "bottom" else "a turn DOWN (cycle top)"
        status = (f"<p><strong>⚠ Signal: {way}</strong> on the 15-minute candle that closed "
                  f"{html.escape(fmt_when(warning.at_ms))} at {fmt_num(warning.price, 0, '$')}. "
                  "A big turn may start within 30 minutes. Experimental: do not trade on it alone.</p>")
        tone = "up" if warning.side == "bottom" else "down"
    elif ny_now:
        status = "<p>No signal right now. It is watching the 15-minute candles during New York hours.</p>"
        tone = "neutral"
    else:
        status = ("<p>Off: it only reads New York hours, 18:00–22:00 PKT (13:00–17:00 UTC), the one window where "
                  "it showed anything.</p>")
        tone = "neutral"

    since = f"{fmt_date(record.since_ms)}"
    if record.signals:
        rec = (f"<p><strong>Live record since {since}:</strong> {record.signals} signals, {record.hits} followed by a "
               f"big turn within 30 minutes ({record.hit_rate:.0%}), {record.right_way} of them the turn it named. "
               + (f"Any New York candle: {record.base:.1%}, so {record.lift:.1f}x. " if record.base else "")
               + ("Too few to judge yet: about 100 signals are needed." if record.signals < 100 else "")
               + "</p>")
    else:
        rec = (f"<p><strong>Live record since {since}:</strong> no settled signals yet. A signal is scored about "
               "6.5 hours after it, once the turn it predicted can be confirmed.</p>")
    return card_html("Sine wave turn warning · EXPERIMENTAL, NOT PROVEN", (
        status + rec
        + f"<p class='muted ti-note'>Backtest: {html.escape(sw.MEASURED)} On 1h, 4h and daily candles, and outside "
        "New York hours, it did no better than a random hour. Not used by the agents, the plans or the Discord "
        "alerts; it stays only if the live record holds."
        + (f" {html.escape(history_note)}" if history_note else "") + "</p>"), tone)


# ---------- Quant Forecast (Hammad's AI Quant Master Agent) ----------
QF_STATUS = {"on track": ("ON-TRACK", "up"), "caution": ("TIER-1 CAUTION", "warn"),
             "model held": ("TIER-2 MODEL HELD", "up"), "invalidated": ("TIER-3 INVALIDATED", "down"),
             "locked": ("LOCKOUT MODE", "down")}
_ORDINAL = {2: "2nd", 3: "3rd", 4: "4th"}


def qf_volatility_regime_html(sim: dict) -> str:
    """Monochrome quantitative volatility card for one Quant Forecast horizon."""
    if not sim or not sim.get("available"):
        return card_html("Volatility regime", "<p class='muted'>Simulation unavailable.</p>")
    money = lambda x: fmt_num(x, 0, "$") if x is not None else "—"  # noqa: E731
    rv = sim.get("rv_ann")
    iv = sim.get("iv_ann")
    spread = sim.get("iv_rv_spread")
    iv_atm = sim.get("iv_atm")
    badge_tone = "warn" if sim.get("volatility_regime") in ("VOL EXPANSION", "IV CRUSH / OVERPRICED") else "up" if sim.get("volatility_regime") == "NORMAL" else "neutral"
    rv_text = "—" if rv is None else f"{rv * 100:.1f}%"
    iv_text = "—" if iv_atm is None else f"{float(iv_atm):.1f}%"
    spread_text = "—" if spread is None else f"{spread * 100:+.1f} pp"
    r68 = sim.get("range_68") or [None, None]
    r95 = sim.get("range_95") or [None, None]
    body = (f"<p class='ti-wire-head'><strong>Volatility regime</strong> "
            f"{chip(html.escape(str(sim.get('volatility_regime') or 'NORMAL')), badge_tone)}</p>"
            "<div class='ti-grid3'>"
            + _kv("GARCH realized vol", rv_text)
            + _kv("Options implied vol", iv_text)
            + _kv("IV–RV spread", spread_text)
            + "</div><div class='ti-grid3'>"
            + _kv("68% range (±1σ)", f"{money(r68[0])} – {money(r68[1])}")
            + _kv("95% range (±2σ)", f"{money(r95[0])} – {money(r95[1])}")
            + _kv("Method", html.escape(str((sim.get("garch") or {}).get("method") or sim.get("method") or "Monte Carlo")))
            + "</div>")
    return card_html("Volatility Regime", body, badge_tone)


def qf_drift_attribution_html(sim: dict) -> str:
    """Directional drift and exact factor attribution card."""
    if not sim or not sim.get("available"):
        return card_html("Directional Drift", "<p class='muted'>Simulation unavailable.</p>")
    attribution = sim.get("factor_attribution") or {}
    net = float(attribution.get("net_score", sim.get("net_drift", 0.0)))
    regime = str(sim.get("directional_regime") or attribution.get("regime")
                 or "neutral").upper()
    tone = "up" if regime == "BULLISH" else "down" if regime == "BEARISH" else "neutral"
    factors = attribution.get("factors") or {}
    rows = ""
    for name, item in factors.items():
        score = float(item.get("score", 0.0))
        weight = float(item.get("weight", 0.0))
        contribution = float(item.get("contribution", score * weight))
        rows += (f"<tr><td>{html.escape(name)}</td><td>{score:+.2f}</td>"
                 f"<td>{weight:.0%}</td><td><strong>{contribution:+.3f}</strong></td></tr>")
    body = (f"<p class='ti-wire-head'><strong>Directional drift</strong> {chip(regime, tone)} "
            f"<span class='muted'>Net {net:+.3f}</span></p>"
            "<table><thead><tr><th>Factor</th><th>Score</th><th>Weight</th><th>Contribution</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")
    return card_html("Directional Drift & Factor Attribution", body, tone)


def qf_level_odds_html(sim: dict) -> str:
    """Key structural level distances and exact Monte Carlo touch probabilities."""
    if not sim or not sim.get("available"):
        return card_html("Level-Touch Probabilities", "<p class='muted'>Simulation unavailable.</p>")
    spot = float(sim.get("origin") or 0.0)
    rows = []
    for lv in sim.get("level_odds") or []:
        price = float(lv.get("price") or 0.0)
        distance = float(lv.get("distance_pct", (price / spot - 1.0) * 100.0 if spot else 0.0))
        probability = max(0.0, min(1.0, float(lv.get("p_touch", 0.0))))
        rows.append(
            f"<tr><td>{html.escape(str(lv.get('label') or 'Level'))}</td>"
            f"<td>{'$' + format(price, ',.2f')}</td>"
            f"<td>{distance:+.2f}%</td><td><strong>{probability:.1%}</strong></td></tr>"
        )
    body = ("<table><thead><tr><th>Level</th><th>Price</th><th>Distance</th><th>Touch probability</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")
    if not rows:
        body = "<p class='muted'>No structural levels are available from the current feed.</p>"
    return card_html("Level-Touch Probabilities", body)


def qf_plain_outlook_html(sim: dict) -> str:
    """Plain-English candle, volatility and schedule summary for a Quant Forecast horizon."""
    if not sim or not sim.get("available"):
        return card_html("Plain outlook",
                         "<p class='muted'>No plain outlook yet: candle history is incomplete.</p>")
    candles = sim.get("projected_candles") or []
    if candles:
        final = candles[-1]
        first = candles[0]
        formation = final.get("formation")
        if not formation:
            formation = ("Bullish Expansion" if final["close"] >= first["open"] and final["bullish"]
                         else "Bearish Breakdown"
                         if final["close"] < first["open"] and not final["bullish"]
                         else "Choppy Inside Bar")
    else:
        formation = "Choppy Inside Bar"
    tier = sim.get("volatility_tier") or sim.get("plain_volatility") or "Moderate"
    squeeze = sim.get("squeeze_state") or "Choppy Range"
    schedule = sim.get("volatility_schedule") or {}
    body = ("<div class='ti-grid3'>"
            + _kv("Expected candle formation", html.escape(formation))
            + _kv("Squeeze state", html.escape(squeeze))
            + _kv("Plain volatility", chip(html.escape(tier),
                                           "warn" if tier in ("High", "Very High") else "neutral"))
            + "</div>")
    if schedule.get("kind") == "week":
        rows = [item.get("text") or f"{item.get('day')} — {item.get('label')}"
                for item in schedule.get("schedule") or []]
        body += "<p class='muted'>" + html.escape(" · ".join(rows)) + "</p>"
    elif schedule.get("prime_window"):
        prime = schedule["prime_window"]
        pivot = schedule.get("pivot_window") or {}
        body += (f"<p>Prime volatility window: <strong>{html.escape(prime.get('text') or '—')}</strong></p>"
                 f"<p>Expected reversal / pivot window: <strong>{html.escape(pivot.get('text') or '—')}</strong></p>")
    return card_html("Plain-English Outlook", body,
                     "up" if "Bullish" in formation else "down" if "Bearish" in formation else "neutral")


def qf_horizon_audit_html(audit: dict) -> str:
    """Horizon mistake review from completed forecast windows."""
    windows = int(audit.get("windows") or 0)
    logbook = audit.get("logbook") or []
    multiplier = float(audit.get("calibration_multiplier") or 1.0)
    drift = float(audit.get("drift_bias_adjustment") or 0.0)
    elasticity = float(audit.get("velocity_elasticity") or 0.65)
    velocity_expansion = audit.get("velocity_expansion_factor")
    clamp_weight = audit.get("htf_clamp_weight")
    effective_sigma = audit.get("effective_sigma_mult")

    def diagnostic(value) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    def hit_rate(count: int) -> str:
        return f"{count}/{windows} ({100 * count / windows:.0f}%)" if windows else f"{count}/0"

    def audit_history() -> str:
        if not logbook:
            return ""
        entries = []
        for item in logbook[:5]:
            outcome = item.get("outcome") or {}
            diagnosis = outcome.get("root_cause") or item.get("lesson") or "Graded outcome saved"
            rectification = outcome.get("rectification_summary") or \
                "No rectification summary recorded."
            entries.append(
                "<li><strong>Mistake diagnosis:</strong> "
                f"{html.escape(str(diagnosis))}<br><strong>Audit Team rectification:</strong> "
                f"{html.escape(str(rectification))}</li>")
        return "<p class='muted'>Audit Team post-mortems</p><ul>" + "".join(entries) + "</ul>"

    if not windows:
        body = ("<div class='ti-grid3'>"
                + _kv("Graded windows", "0")
                + _kv("Direction hits", "0/0")
                + _kv("Scenario A Hit %", "0/0")
                + _kv("Scenario B Recovery %", "0/0")
                + _kv("Double Failures", str(int(audit.get("double_failures") or 0)))
                + _kv("Active sigma multiplier", f"×{multiplier:.2f}")
                + _kv("Velocity elasticity κ", f"{elasticity:.3f}")
                + _kv("Velocity tail Eᵥ", diagnostic(velocity_expansion))
                + _kv("HTF clamp weight", diagnostic(clamp_weight))
                + _kv("Effective sigma μ", diagnostic(effective_sigma))
                + _kv("Drift bias adjustment", f"{drift:+.3f}")
                + "</div><p class='muted'>No closed horizon window has been graded yet.</p>")
        body += audit_history()
        return card_html("Horizon Self-Audit & Mistake Review", body)
    direction = int(audit.get("direction_hit") or 0)
    invalid = int(audit.get("invalidation_held") or 0)
    high = int(audit.get("high_hit") or 0)
    low = int(audit.get("low_hit") or 0)
    tier = int(audit.get("volatility_tier_hit") or 0)
    scenario_a_hits = int(audit.get("scenario_a_hits") or 0)
    scenario_b_recoveries = int(audit.get("scenario_b_recoveries") or 0)
    double_failures = int(audit.get("double_failures") or 0)
    body = ("<div class='ti-grid3'>"
            + _kv("Closed windows", str(windows))
            + _kv("Direction hits", f"{direction}/{windows}")
            + _kv("Scenario A Hit %", hit_rate(scenario_a_hits))
            + _kv("Scenario B Recovery %", hit_rate(scenario_b_recoveries))
            + _kv("Double Failures", f"{double_failures}/{windows}")
            + _kv("Active sigma multiplier", f"×{multiplier:.2f}")
            + _kv("Velocity elasticity κ", f"{elasticity:.3f}")
            + _kv("Velocity tail Eᵥ", diagnostic(velocity_expansion))
            + _kv("HTF clamp weight", diagnostic(clamp_weight))
            + _kv("Effective sigma μ", diagnostic(effective_sigma))
            + _kv("Drift bias adjustment", f"{drift:+.3f}")
            + "</div><div class='ti-grid3'>"
            + _kv("Invalidation held", f"{invalid}/{windows}")
            + _kv("Projected high hits", f"{high}/{windows}")
            + _kv("Projected low hits", f"{low}/{windows}")
            + _kv("Volatility tier hits", f"{tier}/{windows}")
            + "</div>")
    verdict = str(audit.get("latest_verdict") or "").upper()
    badge = ("<span class='ti-chip up'>✓ MET</span>" if verdict == "MET" else
             "<span class='ti-chip down' style='opacity:.58'>✗ MISSED</span>"
             if verdict == "MISSED" else "")
    body += (f"<p>{badge} <strong>Latest root cause:</strong> "
             f"{html.escape(str(audit.get('root_cause') or audit.get('mistake') or '—'))}</p>")
    body += (f"<p><strong>Latest Audit Team rectification:</strong> "
             f"{html.escape(str(audit.get('rectification_summary') or '—'))}</p>")
    body += audit_history()
    return card_html("Horizon Self-Audit & Mistake Review", body,
                     "warn" if audit.get("mistake") else "neutral")


def qf_auto_recovery_notice_html() -> str:
    """Explain that a double-invalidated plan was retained and automatically replaced."""
    message = (
        "Both Scenario A and Scenario B invalidated — logging post-mortem to audit memory "
        "and auto-recalibrating."
    )
    return card_html(
        "Automatic plan recovery",
        f"<p role='status'>{html.escape(message)}</p>",
        "warn",
    )


def _scenario_b_target(sim: dict) -> float | None:
    """Return a deterministic reversal target from the stored horizon outputs."""
    stored = sim.get("scenario_b_target") or (sim.get("scenario_b_plan") or {}).get("target")
    if isinstance(stored, dict):
        stored = stored.get("price")
    if stored is not None:
        try:
            target = float(stored)
        except (TypeError, ValueError, OverflowError):
            return None
        return target if math.isfinite(target) else None
    try:
        origin = float(sim.get("origin") or 0.0)
        sigma_dollars = abs(origin) * math.sqrt(sum(
            float(value) ** 2 for value in (sim.get("sigma_per_bar") or [])))
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(origin) or not math.isfinite(sigma_dollars):
        return None
    invalidation = sim.get("invalidation") or {}
    regime = str(sim.get("directional_regime") or "").lower()
    if regime == "bearish" and invalidation.get("above") is not None:
        try:
            level = float(invalidation["above"])
        except (TypeError, ValueError, OverflowError):
            return None
        wall = sim.get("dealer_call_wall")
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
        wall = sim.get("dealer_put_wall")
        try:
            wall = float(wall)
        except (TypeError, ValueError, OverflowError):
            wall = None
        if wall is not None and math.isfinite(wall) and wall < level:
            return wall
        return round(origin - 2.0 * sigma_dollars, 2)
    return None


def qf_horizon_overview_html(sim: dict, now_ms: int | None = None) -> str:
    """Master overview for a dedicated 1h/4h/1d/1w/1M quantitative forecast page."""
    if not sim or not sim.get("available"):
        return card_html("Horizon master overview",
                         "<p class='muted'>Forecast unavailable: the required candle history is not present.</p>")
    from core.qf_alerts import at_label
    money = lambda x: fmt_num(x, 0, "$") if x is not None else "—"  # noqa: E731
    scenario_state = str(sim.get("plan_status") or "SCENARIO A ACTIVE")
    if sim.get("horizon") == "1M" and scenario_state.upper() == "SUPERSEDED":
        now = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
        outcome = sim.get("outcome") or {}
        invalidated = bool(
            outcome.get("double_invalidated")
            or outcome.get("invalidation_a_breached")
            or outcome.get("invalidation_b_breached")
            or sim.get("invalidation_breached")
        )
        if now < int(sim.get("window_close_ms") or 0) and not invalidated:
            scenario_state = "SCENARIO A ACTIVE"
    scenario_b_active = scenario_state.upper().startswith("SCENARIO B")
    active_view = sim.get("active_scenario_view") or {}
    summary_sim = sim
    if scenario_b_active and not active_view:
        from core import qf_horizons
        summary_sim = dict(sim)
        if not (sim.get("scenario_b_target")
                or (sim.get("scenario_b_plan") or {}).get("target")):
            fallback_target = _scenario_b_target(sim)
            if fallback_target is not None:
                summary_sim["scenario_b_target"] = {"price": fallback_target}
        summary_sim = qf_horizons.apply_active_scenario(summary_sim, scenario_state)
        active_view = summary_sim.get("active_scenario_view") or {}
    display_view = active_view or {}
    hi = display_view.get("projected_high") or sim.get("projected_high") or {}
    lo = display_view.get("projected_low") or sim.get("projected_low") or {}
    inv = display_view.get("invalidation") or sim.get("invalidation") or {}
    regime = str(sim.get("directional_regime") or "neutral").upper()
    if scenario_b_active:
        regime = str(active_view.get("direction") or "RANGE").upper()
    include_date = sim.get("horizon") in ("1w", "1M")
    structure = str(sim.get("market_structure") or "")
    structure_label = ("TRENDING BULLISH" if structure.endswith("BULLISH)") else
                       "TRENDING BEARISH" if structure.endswith("BEARISH)") else
                       "CHOPPY RANGE" if structure.startswith("CHOPPY") else
                       f"TRENDING {regime}" if regime in ("BULLISH", "BEARISH") else "CHOPPY RANGE")
    if scenario_b_active:
        structure_label = f"SCENARIO B ACTIVE · {regime} REVERSAL"
    tone = "up" if "BULLISH" in structure_label else "down" if "BEARISH" in structure_label else "neutral"
    inv_text = " / ".join(f"{side} {money(value)}" for side, value in inv.items()) or "—"
    liquidity_magnet = sim.get("primary_liq_magnet")
    magnet_fallback = liquidity_magnet is None
    if magnet_fallback:
        wall_key = "dealer_put_wall" if regime == "BEARISH" else (
            "dealer_call_wall" if regime == "BULLISH" else None)
        liquidity_magnet = sim.get(wall_key) if wall_key else None
    correlation = str(sim.get("cross_horizon_correlation") or sim.get("higher_tf_alignment")
                      or "Higher-horizon context unavailable")
    directive = summary_sim.get("three_line_directive") or []
    display_close = display_view.get("projected_close") or sim.get("projected_close") or {}

    def math_value(key: str) -> str:
        value = sim.get(key)
        return "—" if value is None else f"{float(value):.3f}"

    body = "<div style='overflow-wrap: break-word; max-width: 100%;'>"
    verdict = sim.get("previous_window_verdict") or {}
    if verdict:
        calibration = verdict.get("calibration") or {}
        multiplier = float(calibration.get(
            "sigma_multiplier", sim.get("sigma_calibration_multiplier", 1.0)))
        drift = float(calibration.get(
            "drift_bias_adjustment", sim.get("drift_bias_adjustment", 0.0)))
        badge = ("<span class='ti-chip up'>✓ MET</span>" if verdict.get("met") else
                 "<span class='ti-chip down' style='opacity:.58'>✗ MISSED</span>")

        def accuracy_label(key: str) -> str:
            value = verdict.get(key)
            return f"{float(value):.2f}%" if value is not None else "—"

        body += ("<div class='ti-qf-verdict' style='margin:0 0 10px;padding:8px 10px;"
                 "border:1px solid currentColor;overflow-wrap:break-word;max-width:100%;'>"
                 f"{badge}<strong>Previous window</strong> · "
                 f"{html.escape(str(verdict.get('summary') or 'Forecast window graded'))}"
                 f"<p class='muted'>High accuracy {accuracy_label('high_accuracy_pct')} · "
                 f"Low accuracy {accuracy_label('low_accuracy_pct')} · "
                 f"Close accuracy {accuracy_label('close_accuracy_pct')}</p>"
                 f"<p><strong>Root cause:</strong> "
                 f"{html.escape(str(verdict.get('root_cause') or verdict.get('summary') or '—'))}</p>"
                 f"<p class='muted'>Updated sigma multiplier ×{multiplier:.2f} · "
                 f"Drift bias {drift:+.3f}</p></div>")
    else:
        body += (f"<p class='muted'>Active calibration: sigma ×"
                 f"{float(sim.get('sigma_calibration_multiplier') or 1.0):.2f} · "
                 f"drift bias {float(sim.get('drift_bias_adjustment') or 0.0):+.3f}</p>")
    body += (f"<p class='ti-wire-head'><strong>{html.escape(sim.get('horizon_label') or 'Horizon')}</strong> "
            f"{chip(structure_label, tone)}</p>"
            f"<p class='muted'>Correlated: {html.escape(correlation)}</p>"
            + ("<div class='ti-wire-line'><strong>3-Line Plain-English Directive</strong><ol>" + "".join(
                f"<li>{html.escape(str(line).split(' · Correlated:', 1)[0].split('. ', 1)[-1])}</li>"
                for line in directive
            ) + "</ol></div>" if directive else "")
            + "<div class='ti-grid3'>"
            + (
                _kv("Scenario B active destination",
                    money((active_view.get("target") or {}).get("price")), "up")
                + _kv("Scenario B expected close",
                     money(active_view.get("expected_close")))
                + _kv("Scenario B invalidation", inv_text, "down")
                if scenario_b_active else
                _kv("Projected high", f"{money(hi.get('price'))} "
                    f"<span class='muted'>{html.escape(at_label(hi.get('t_ms'), include_date) if hi.get('t_ms') else '—')}</span>")
                + _kv("Projected low", f"{money(lo.get('price'))} "
                      f"<span class='muted'>{html.escape(at_label(lo.get('t_ms'), include_date) if lo.get('t_ms') else '—')}</span>")
                + _kv("Whole-horizon invalidation", inv_text, "down")
            )
            + "</div>"
            + f"<p class='muted'>Primary liquidity magnet{(' (dealer wall fallback)' if magnet_fallback and liquidity_magnet is not None else '')}: "
            f"{money(liquidity_magnet)}</p>")
    body += ("<div class='ti-grid3'>"
             + _kv("Velocity tail Eᵥ", math_value("velocity_expansion_factor"))
             + _kv("HTF clamp w", math_value("htf_clamp_weight"))
             + _kv("Effective sigma μ", math_value("effective_sigma_mult"))
             + _kv("Velocity elasticity κ", math_value("velocity_elasticity"))
             + _kv("Alignment score", math_value("align_score"))
             + "</div>")
    sequence = {} if scenario_b_active else sim.get("path_sequence") or {}
    first, second = sequence.get("first_target") or {}, sequence.get("second_target") or {}
    single_destination = sim.get("horizon") in ("1h", "4h", "1d", "1w")
    if first and second and not single_destination:
        first_time = first.get("time_pkt") or (
            at_label(int(first["t_ms"])) if first.get("t_ms") else "—")
        second_time = second.get("time_pkt") or (
            at_label(int(second["t_ms"])) if second.get("t_ms") else "—")
        close_price = display_close.get(
            "price", sequence.get("final_close"))
        body += (f"<p class='ti-wire-line'><strong>Expected sequence:</strong> "
                 f"1st: Hit {money(first.get('price'))} at {html.escape(first_time)} "
                 f"→ 2nd: Move to {money(second.get('price'))} at {html.escape(second_time)} "
                 f"→ Close ~{money(close_price)}</p>")
    scenario_a = sim.get("scenario_a") or {}
    scenario_b = sim.get("scenario_b_plan") or {}
    scenario_b_target = _scenario_b_target(sim)

    def levels_text(levels: dict) -> str:
        return " / ".join(
            f"{side} {money(value)}" for side, value in levels.items()) or "—"

    if scenario_a:
        a_first = scenario_a.get("first_target") or {}
        a_second = scenario_a.get("second_target") or {}
        a_first_time = a_first.get("time_pkt") or (
            at_label(a_first.get("t_ms"), include_date) if a_first.get("t_ms") else "—")
        a_second_time = a_second.get("time_pkt") or (
            at_label(a_second.get("t_ms"), include_date) if a_second.get("t_ms") else "—")
        if single_destination:
            body += (
                "<div class='ti-wire-line'><strong>Scenario A · Locked at anchor</strong>"
                f"<p>Origin {money(sim.get('origin'))} · "
                f"{html.escape(str(scenario_a.get('direction') or 'RANGE'))} "
                f"{html.escape(str(scenario_a.get('sigma_band') or '1σ'))} · "
                f"Exact destination {money(scenario_a.get('exact_target_price', sim.get('exact_target_price')))} "
                f"at {html.escape(str(scenario_a.get('exact_target_time_pkt') or sim.get('exact_target_time_pkt') or '—'))} · "
                f"Expected close {money(scenario_a.get('expected_close'))}</p>"
                f"<p>Invalidation: {html.escape(levels_text(scenario_a.get('invalidation') or scenario_a.get('invalidation_a') or {}))}</p>"
                "</div>")
        else:
            body += (
                "<div class='ti-wire-line'><strong>Scenario A · Locked at anchor</strong>"
                f"<p>Origin {money(sim.get('origin'))} · "
                f"{html.escape(str(scenario_a.get('direction') or 'RANGE'))} "
                f"{html.escape(str(scenario_a.get('sigma_band') or '1σ'))} · "
                f"Target 1 {money(a_first.get('price'))} at {html.escape(str(a_first_time))} · "
                f"Target 2 {money(a_second.get('price'))} at {html.escape(str(a_second_time))} · "
                f"Expected close {money(scenario_a.get('expected_close'))}</p>"
                f"<p>Invalidation A: {html.escape(levels_text(scenario_a.get('invalidation_a') or {}))}</p>"
                "</div>")
    if scenario_b or scenario_b_active:
        trigger = (scenario_b.get("trigger") or {}).get("levels") or {}
        active_zone = active_view.get("trade_zone") or {}
        bridge = active_view.get("higher_tf_bridge") or {}
        zone_label = (f"{money(active_zone.get('low'))}–{money(active_zone.get('high'))}"
                      if active_zone.get("low") is not None
                      and active_zone.get("high") is not None else "—")
        path = active_view.get("path") or {}
        if scenario_b_active:
            body += (
                "<div class='ti-wire-line up'><strong>SCENARIO B ACTIVE · "
                f"{html.escape(str(active_view.get('direction') or scenario_b.get('direction') or '—'))} "
                "reversal</strong>"
                f"<p>Active locked destination: <strong>{money(scenario_b_target)}</strong> · "
                f"Expected close {money(active_view.get('expected_close'))}</p>"
                f"<p>Invalidation A trigger: {html.escape(levels_text(trigger))} · "
                f"Invalidation B: {html.escape(levels_text(active_view.get('invalidation') or {}))}</p>"
                f"<p>Reversal zone: {zone_label} · Path: "
                f"{money(path.get('origin'))} → {zone_label} → {money(scenario_b_target)} → "
                f"{money(path.get('expected_close'))}</p></div>")
            cap = bridge.get("cap_zone") or {}
            if bridge.get("classification"):
                cap_text = (
                    f"{html.escape(str(cap.get('source') or 'Locked higher-timeframe level'))}: "
                    f"{money(cap.get('low'))}–{money(cap.get('high'))}"
                    if cap.get("price") is not None else
                    html.escape(str(bridge.get("cap_unavailable_reason")
                                    or "No locked weekly/monthly cap is available."))
                )
                body += (
                    "<div class='ti-wire-line'><strong>Higher-timeframe guardrail</strong>"
                    f"<p>{html.escape(str(bridge.get('classification')))} · "
                    f"{html.escape(str(bridge.get('parent_horizon') or '').upper())} "
                    f"{html.escape(str(bridge.get('parent_direction') or ''))} · "
                    f"cap / exhaustion zone {cap_text}</p></div>"
                )
        else:
            body += (
                "<div class='ti-wire-line'><strong>Scenario B · Locked contingency</strong>"
                f"<p>Trigger only if Invalidation A breaks "
                f"({html.escape(levels_text(trigger))}) · "
                f"{html.escape(str(scenario_b.get('direction') or '—'))} reversal · "
                f"<strong>Scenario B Target: {money(scenario_b_target)}</strong> · Expected close "
                f"{money(scenario_b.get('expected_close'))}</p>"
                f"<p>Invalidation B: "
                f"{html.escape(levels_text(scenario_b.get('invalidation_b') or {}))}</p>"
                "</div>")
    status_text = html.escape(scenario_state)
    if "DOUBLE INVALIDATION" in scenario_state.upper():
        body += (
            "<div class='ti-wire-line down' role='alert'><strong>DRAWING BOARD / STAND-DOWN</strong>"
            "<p>Both locked scenarios failed. No new directional call until the next scheduled anchor.</p>"
            f"<p>State: {status_text}</p></div>")
    elif scenario_a or scenario_b:
        body += f"<p class='muted'><strong>Double-Failure Status:</strong> {status_text}</p>"
    zones = sim.get("trade_zones") or {}
    short_zone, long_zone = zones.get("short_zone") or {}, zones.get("long_zone") or {}
    if scenario_b_active and active_view.get("trade_zone"):
        active_zone = active_view["trade_zone"]
        body += ("<div class='ti-wire-line'><strong>Active Scenario B reversal zone</strong>"
                 f"<p>{money(active_zone.get('low'))}–{money(active_zone.get('high'))} · "
                 f"{html.escape(str(active_zone.get('directive') or 'Reversal zone'))}</p></div>")
    elif short_zone or long_zone:
        body += ("<table style='table-layout:fixed;width:100%;overflow-wrap:break-word'>"
                 "<thead><tr><th>Reversal zone</th><th>Price band</th><th>Trigger</th></tr></thead><tbody>"
                 f"<tr><td>Short Zone</td><td>{money(short_zone.get('low'))}–{money(short_zone.get('high'))}</td>"
                 f"<td>{html.escape(short_zone.get('directive') or 'Resistance rejection')}</td></tr>"
                 f"<tr><td>Long Zone</td><td>{money(long_zone.get('low'))}–{money(long_zone.get('high'))}</td>"
                 f"<td>{html.escape(long_zone.get('directive') or 'Support reversal')}</td></tr></tbody></table>")
        body += f"<p class='muted'>Whole-horizon invalidation: {html.escape(inv_text)}</p>"
    if sim.get("horizon") == "1w" and sim.get("daily_velocity_blocks"):
        body += _weekly_velocity_blocks_table(
            sim.get("daily_velocity_blocks") or [], now_ms=now_ms)
    status = scenario_state
    if status:
        body += f"<p class='muted'>Window status: <strong>{html.escape(str(status))}</strong></p>"
    step_breakdown = display_view.get("step_breakdown") or sim.get("step_breakdown") or []
    monthly_labels = []
    if sim.get("horizon") == "1M" and sim.get("window_open_ms") and sim.get("window_close_ms"):
        month_open = datetime.fromtimestamp(
            int(sim["window_open_ms"]) / 1000, timezone.utc)
        month_close = datetime.fromtimestamp(
            int(sim["window_close_ms"]) / 1000, timezone.utc)
        days_to_monday = (-month_open.weekday()) % 7 or 7
        weekly_closes = []
        close = (month_open + timedelta(days=days_to_monday)).replace(
            hour=0, minute=0, second=0, microsecond=0)
        while close < month_close:
            weekly_closes.append(close)
            close += timedelta(days=7)
        displayed_closes = weekly_closes[:max(0, len(step_breakdown) - 1)]

        def date_range(start: datetime, end: datetime) -> str:
            start_label = f"{start:%b} {start.day}"
            end_label = f"{end:%b} {end.day}" if start.month != end.month else str(end.day)
            return f"{start_label}–{end_label}"

        for index, weekly_close in enumerate(displayed_closes):
            start = (month_open if index == 0 else
                     displayed_closes[index - 1] - timedelta(days=1))
            end = weekly_close - timedelta(days=1)
            date_label = date_range(start, end)
            monthly_labels.append((
                f"Week {index + 1} ({date_label} · Mon 05:00 PKT)",
                f"{date_label} · Mon 05:00 PKT"))
        month_end_start = (weekly_closes[-1] - timedelta(days=1)
                           if weekly_closes else month_open)
        month_end_label = date_range(month_end_start, month_close)
        monthly_labels.append((
            f"Month-End ({month_end_label} · 05:00 PKT)",
            f"{month_end_label} · 05:00 PKT"))

    rows = []
    for index, step in enumerate(step_breakdown):
        if index < len(monthly_labels):
            step_label, time_label = monthly_labels[index]
            high_time = low_time = time_label
        else:
            step_label = step.get("step")
            high_time = step.get("high_time_pkt") or "—"
            low_time = step.get("low_time_pkt") or "—"
        high_label = f"{money(step.get('high'))} · {high_time}"
        low_label = f"{money(step.get('low'))} · {low_time}"
        values = [step_label, high_label, low_label,
                  money(step.get("close")), step.get("candle_type") or step.get("direction"),
                  step.get("volatility") or "Moderate"]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in values) + "</tr>")
    if rows:
        headings = ["Step · PKT", "Projected high", "Projected low", "Projected close",
                    "Candle type", "Volatility"]
        body += ("<table style='table-layout:fixed;width:100%;overflow-wrap:break-word'><thead><tr>"
                 + "".join(f"<th>{html.escape(item)}</th>" for item in headings) +
                 "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    body += "</div>"
    return card_html("Horizon master overview", body, tone)


def qf_daily_decision_html(decision: dict) -> str:
    """Render the daily call using trader-facing language and only locked levels."""
    if not decision:
        return card_html(
            "Today's Market Decision",
            "<p class='muted'>A daily decision is not available until locked horizon plans are present.</p>",
        )
    bias = str(decision.get("overall_bias") or "Range-Bound")
    tone = "up" if bias.lower() == "bullish" else "down" if bias.lower() == "bearish" else "neutral"
    active = decision.get("active_levels") or {}
    safe = decision.get("safe_danger_levels") or {}

    def money(value) -> str:
        return fmt_num(value, 0, "$") if value is not None else "—"

    safe_line = (
        f"Move holds while price stays {safe.get('safe_direction')} {money(safe.get('safe_price'))}"
        if safe.get("safe_price") is not None else "No separate safe level is locked."
    )
    danger_line = (
        f"Move fails on a confirmed close {safe.get('danger_direction')} "
        f"{money(safe.get('danger_price'))}"
        if safe.get("danger_price") is not None else "No separate failure level is locked."
    )
    cap = safe.get("higher_timeframe_cap") or {}
    cap_line = (
        f"{str(cap.get('horizon') or '').upper()} ceiling/floor zone "
        f"{money(cap.get('low'))}–{money(cap.get('high'))}"
        if cap.get("price") is not None else None
    )
    confidence = decision.get("directional_confidence")
    body = (
        f"<p class='ti-wire-head'><strong>Today's overall bias: "
        f"{html.escape(bias)}</strong> {chip(f'{float(confidence):.0%} confidence' if confidence is not None else 'Live', tone)}</p>"
        f"<p><strong>Price roadmap:</strong> {html.escape(str(decision.get('roadmap') or 'No locked roadmap is available.'))}</p>"
        "<div class='ti-grid3'>"
        + _kv("Safe level", html.escape(safe_line), "up")
        + _kv("Danger level", html.escape(danger_line), "down")
        + _kv("Active destination", money(active.get("roadmap_target_price") or active.get("target_price")))
        + "</div>"
    )
    if cap_line:
        body += f"<p class='ti-wire-line'><strong>Broader-trend ceiling or floor:</strong> {html.escape(cap_line)}</p>"
    confluences = decision.get("confluences") or []
    if confluences:
        body += "<div class='ti-wire-line'><strong>What supports this view</strong><ul>"
        body += "".join(
            f"<li><strong>{html.escape(str(item.get('label') or 'Market signal'))}:</strong> "
            f"{html.escape(str(item.get('detail') or 'Current reading unavailable'))}</li>"
            for item in confluences[:3]
        )
        body += "</ul></div>"
    return card_html("Today's Market Decision", body, tone)


def qf_horizon_decision_html(sim: dict, now_ms: int | None = None) -> str:
    """Render the selected horizon's plain-English decision from its active scenario view."""
    from core import qf_horizons

    if not sim or not sim.get("available"):
        return card_html(
            "Horizon Decision",
            "<p class='muted'>A decision is not available until this horizon has a locked forecast.</p>",
        )
    active = sim.get("active_scenario_view") or {}
    if not active:
        sim = qf_horizons.apply_active_scenario(
            dict(sim), str(sim.get("plan_status") or "SCENARIO A ACTIVE"))
        active = sim["active_scenario_view"]
    card = sim.get("decision_card") or qf_horizons._horizon_decision_card(sim, active)
    horizon = str(sim.get("horizon") or "")
    title = str(card.get("title") or "Horizon Decision")
    bias = str(card.get("overall_bias") or "Range-Bound")
    scenario = str(card.get("active_scenario") or "Scenario A")
    target = active.get("target") or {}
    invalidation = active.get("invalidation") or {}
    danger_side, danger_price = next(iter(invalidation.items()), (None, None))
    safe_side = "above" if danger_side == "below" else "below" if danger_side == "above" else None
    close_ms = int(sim.get("window_close_ms") or 0)
    open_ms = int(sim.get("window_open_ms") or 0)

    def money(value) -> str:
        return fmt_num(value, 0, "$") if value is not None else "—"

    def pkt(value: int) -> str:
        return qf_horizons._pkt_time(value) if value else "— PKT"

    if horizon == "1h":
        timeframe = f"The active 1-hour window ends at {pkt(close_ms)}."
    elif horizon == "4h":
        timeframe = f"The active 4-hour window closes at {pkt(close_ms)}."
    elif horizon == "1d":
        timeframe = f"The active 24-hour window runs {pkt(open_ms)} → {pkt(close_ms)}."
    elif horizon == "1w":
        timeframe = "The locked weekly roadmap resets Monday at 05:00 PKT."
    else:
        timeframe = "The locked monthly roadmap resets on the 1st at 05:00 PKT."

    body = (
        f"<p class='ti-wire-head'><strong>Overall bias: {html.escape(bias)}</strong> "
        f"{chip(html.escape(scenario), 'up' if scenario == 'Scenario B' else 'neutral')}</p>"
        f"<p class='ti-wire-line'>{html.escape(timeframe)} "
        f"Active destination: <strong>{money(target.get('price'))}</strong>.</p>"
        "<div class='ti-grid3'>"
        + _kv("Safe level",
             f"Move holds {safe_side} {money(danger_price)}" if danger_price is not None
             else "No separate safe level is locked.", "up")
        + _kv("Danger / invalidation",
             f"Fails {danger_side} {money(danger_price)}" if danger_price is not None
             else "No separate failure level is locked.", "down")
        + _kv("Active destination", money(target.get("price")))
        + "</div>"
    )
    if horizon == "4h":
        bridge = active.get("higher_tf_bridge") or {}
        cap = bridge.get("cap_zone") or {}
        if cap.get("price") is not None:
            cap_text = (
                f"Nearest locked parent: {str(cap.get('horizon') or '').upper()} · "
                f"{money(cap.get('low'))}–{money(cap.get('high'))} "
                f"(cap {money(cap.get('price'))})")
        else:
            cap_text = str(bridge.get("cap_unavailable_reason")
                           or "No opposing locked parent cap is active for this direction.")
        body += (f"<p class='ti-wire-line'><strong>HTF-capped exhaustion zone:</strong> "
                 f"{html.escape(cap_text)}</p>")
    if horizon in ("1w", "1M"):
        zones = card.get("structural_zones") or {}
        support = zones.get("support") or {}
        resistance = zones.get("resistance") or {}
        body += (
            "<div class='ti-wire-line'><strong>Locked roadmap levels</strong>"
            f"<p>Hold support {money(support.get('low'))}–{money(support.get('high'))}; "
            f"break resistance {money(resistance.get('low'))}–{money(resistance.get('high'))}.</p>"
            f"<p>Confluence support: {html.escape(str(sim.get('higher_tf_alignment') or 'Locked parent context'))}</p>"
            "</div>"
        )
    elif horizon == "1d":
        body += (
            f"<p class='muted'>{html.escape(scenario)} is the active 1D plan; "
            f"the 1D bias is {html.escape(bias)}.</p>")
    return card_html(title, body, "up" if bias.lower() == "bullish" else
                     "down" if bias.lower() == "bearish" else "neutral")


def qf_wire_html(plan: dict, status: str = "on track", trap: str | None = None, live: dict | None = None) -> str:
    """The layman summary side panel (Hammad, message 5): the regime, its confidence and hit rate, where the
    plan stands, the one-sentence directive, the low and high with their times in PKT, the whole-day
    invalidation level, and the chop / expansion windows. No model names, no math."""
    from core import quant_forecast as qf
    from core.qf_alerts import at_label, regime_line, windows_line
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    tone = {"bullish": "up", "bearish": "down", "locked": "down"}.get(plan["regime"], "neutral")
    label, s_tone = QF_STATUS.get(status, (status.upper(), ""))
    head = (f"<p class='ti-wire-head'><strong>{html.escape(regime_line(plan, trap, live))}</strong> "
            f"{chip(label, s_tone)}</p>")
    body = head + f"<p class='ti-wire-line'>{html.escape(qf.wire_line(plan))}</p>"
    if plan["regime"] == "locked":
        if plan.get("day_range"):
            body += (f"<p class='muted'>Today's range so far: {money(plan['day_range'][0])} – "
                     f"{money(plan['day_range'][1])} · next plan at {html.escape(at_label(plan['end_ms']))}</p>")
        return card_html("1-Day master overview", body, tone)
    ph, pl, inv = plan["projected_high"], plan["projected_low"], plan["invalidation"]
    body += ("<div class='ti-grid3'>"
             + _kv("Predicted daily low", f"{money(pl['price'])} <span class='muted'>{html.escape(at_label(pl['t_ms']))}</span>")
             + _kv("Predicted daily high", f"{money(ph['price'])} <span class='muted'>{html.escape(at_label(ph['t_ms']))}</span>")
             + _kv("Whole-day invalidation", " / ".join(f"{side} {money(v)}" for side, v in inv.items()), "down")
             + "</div>")
    if windows_line(plan):
        body += f"<p class='muted'>{html.escape(windows_line(plan))}</p>"
    mg = plan.get("magnitude")
    if mg:
        body += (f"<p class='muted'>Target widened {money(mg['from'])} → {money(mg['to'])} ({html.escape(mg['level'])}) "
                 f"at {html.escape(at_label(mg['t_ms']))}: {html.escape(mg['trigger'])}.</p>")
    return card_html(f"1-Day master overview · plan #{plan['version']} · {at_label(plan['created_ms'])}", body, tone)


def qf_schedule_html(plan: dict, now_ms: int) -> str:
    """The volatility schedule side panel (Hammad, message 5): no prose. The next three hours one by one,
    then the day in 4-hour blocks, each with its expected move in basis points, its character, its 68%
    range and the levels inside it."""
    from core import quant_forecast as qf
    from core.qf_alerts import _clock, window_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    sched = qf.volatility_schedule(plan, now_ms)
    if not sched["blocks"]:
        return card_html("Volatility schedule", "<p class='muted'>Nothing scheduled on a locked day.</p>")
    body = ""
    if sched["next"]:
        rows = "".join(f"<tr><td>{_clock(h['t_ms'])[1]} PKT</td><td><strong>{h['bps']} bps</strong></td>"
                       f"<td class='muted'>{money(h['low'])} – {money(h['high'])}</td>"
                       f"<td>{html.escape(h['character'].title())}</td></tr>" for h in sched["next"])
        body += ("<p class='muted'>Next hours (PKT) · expected move · one-sigma range · character</p>"
                 f"<table><tbody>{rows}</tbody></table>")
    rows = ""
    for b in sched["blocks"]:
        lv = ", ".join(f"{money(x['price'])}" for x in b["levels"]) or "—"
        cls = " class='muted'" if b["done"] else ""
        rows += (f"<tr{cls}><td>{html.escape(window_label(b['start_ms'], b['end_ms']))}</td>"
                 f"<td><strong>{b['bps']} bps</strong></td><td>{html.escape(b['character'].title())}</td>"
                 f"<td>{money(b['low'])} – {money(b['high'])}</td><td class='muted'>{html.escape(lv)}</td></tr>")
    body += ("<p class='muted'>4-hour blocks · expected move · character · 68% range · levels inside it</p>"
             "<table><thead><tr><th>Block (PKT)</th><th>Move</th><th>Character</th><th>Range</th>"
             f"<th>Levels</th></tr></thead><tbody>{rows}</tbody></table>")
    return card_html("Volatility schedule", body)


def qf_timeline_html(plan: dict, now_ms: int, h1=None, horizon_sim: dict | None = None) -> str:
    """Concise step-by-step timeline for the daily Quant Forecast plan."""
    from core.qf_tree import timeline_tree
    from core.qf_alerts import _clock, at_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    nodes = timeline_tree(plan, now_ms, h1)
    if not nodes:
        return card_html("Timeline", "<p class='muted'>No windows on a locked day: stand aside until the next session.</p>")
    cls = {"COMPLETED_FADED": "done", "ACTIVE_HIGHLIGHTED": "active", "PENDING": "pending"}
    body = ""
    directive = (horizon_sim or {}).get("three_line_directive") or plan.get("three_line_directive") or []
    correlation = (horizon_sim or {}).get("cross_horizon_correlation") or \
        (horizon_sim or {}).get("higher_tf_alignment")
    if correlation:
        body += f"<p class='muted'>Correlated: {html.escape(str(correlation))}</p>"
    if directive:
        body += "<div class='ti-wire-line'><strong>3-Line Plain-English Directive</strong><ol>" + "".join(
            f"<li>{html.escape(str(line).split(' · Correlated:', 1)[0].split('. ', 1)[-1])}</li>"
            for line in directive
        ) + "</ol></div>"
    for n in nodes:
        (_, ks), (_, ke) = _clock(n["start_ms"]), _clock(n["end_ms"])
        regime = str(plan.get("regime") or "neutral").upper()
        direction = "RANGE" if regime == "NEUTRAL" else regime
        high, low = plan.get("projected_high") or {}, plan.get("projected_low") or {}
        high_time = at_label(int(high["t_ms"])) if high.get("t_ms") else "—"
        low_time = at_label(int(low["t_ms"])) if low.get("t_ms") else "—"
        invalidation = plan.get("invalidation") or {}
        invalid_text = " / ".join(f"{side} {money(value)}" for side, value in invalidation.items()) or "—"
        reason = {
            "chop": "Price is expected to consolidate before the next directional move.",
            "expansion": "This is the most likely window for a larger directional move.",
            "normal": "Price is expected to move steadily within the projected range.",
        }.get(n["phase"], "Price is expected to trade within the projected range.")
        body += (f"<div class='ti-tl ti-tl-{cls[n['state']]}'>"
                 f"<p class='ti-tl-head'>{n['emoji']} <strong>{ks}–{ke} PKT</strong></p>"
                 f"<p class='ti-tl-status'>{html.escape(n['status'])}</p>"
                 f"<p><strong>Confluence direction:</strong> {html.escape(direction)}</p>"
                 f"<p><strong>Projected high:</strong> {money(high.get('price'))} at {high_time} · "
                 f"<strong>Projected low:</strong> {money(low.get('price'))} at {low_time}</p>"
                 f"<p><strong>Invalidation:</strong> {html.escape(invalid_text)}</p>"
                 f"<p class='muted'>{html.escape(reason)}</p></div>")
    return card_html("Timeline", body)


def _weekly_velocity_blocks_table(blocks: list[dict], now_ms: int | None = None) -> str:
    money = lambda value: fmt_num(value, 0, "$") if value is not None else "—"  # noqa: E731
    rows = []
    for block in blocks:
        bounds = block.get("block_range") or []
        block_range = (f"{money(bounds[0])} – {money(bounds[1])}"
                       if len(bounds) >= 2 else "—")
        status = str(block.get("status") or "LOCKED")
        if (now_ms is not None and block.get("window_open_ms") is not None
                and block.get("window_close_ms") is not None):
            block_open = int(block["window_open_ms"])
            block_close = int(block["window_close_ms"])
            status = ("COMPLETE" if now_ms >= block_close else
                      "ACTIVE" if now_ms >= block_open else "UPCOMING")
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(block.get('day') or '—'))}</td>"
            f"<td>{money(block.get('exact_level'))}</td>"
            f"<td>{block_range}</td>"
            f"<td>{html.escape(status)}</td>"
            "</tr>")
    return ("<div class='ti-wire-line'><strong>Weekly Velocity Blocks</strong>"
            "<div style='overflow-x:auto'><table><thead><tr><th>Day</th>"
            "<th>Pre-Allocated Velocity Level</th><th>Block Range</th><th>Status</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>")


def qf_monday_html(week: dict | None, horizon_plan: dict | None = None,
                   now_ms: int | None = None) -> str:
    """The Sticky Monday Master Plan (Hammad, message 8, panel B): the week's bias, the dealers' walls and
    the baseline levels, anchored for the week."""
    from core.qf_alerts import at_label
    if not week:
        return card_html("Sticky Monday master plan", "<p class='muted'>Written on the first pass after Monday "
                                                     "05:00 PKT, once the Weekly desk has read the chart.</p>")
    money = lambda x: fmt_num(x, 0, "$") if x is not None else "—"  # noqa: E731
    bias = week["weekly_bias"]
    tone = {"BULLISH": "up", "BEARISH": "down"}.get(bias, "neutral")
    put_wall, call_wall = (week.get("weekly_gex_walls") or [None, None])[:2]
    base = week.get("baseline") or {}
    body = (f"<p class='ti-wire-head'><strong>Weekly bias</strong> {chip(bias, tone)}</p>"
            f"<p class='ti-wire-line'>{html.escape(week.get('macro_baseline_summary', ''))}</p>"
            "<div class='ti-grid3'>"
            + _kv("Baseline floor / ceiling", f"{money(base.get('floor'))} / {money(base.get('ceiling'))}")
            + _kv("Dealer walls (put / call)", f"{money(put_wall)} / {money(call_wall)}")
            + _kv("Weekly view flips", money(week.get("invalidation")) if week.get("invalidation") else "—", "down")
            + "</div>")
    if put_wall is not None and call_wall is not None and float(put_wall) == float(call_wall):
        body += (f"<p class='ti-wire-line'>Options dealers' primary gamma pin sits at "
                 f"{money(put_wall)}</p>")
    elif put_wall is not None and call_wall is not None:
        body += (f"<p class='ti-wire-line'>Options dealers' primary gamma walls sit at "
                 f"{money(put_wall)} below and {money(call_wall)} above.</p>")
    blocks = ((horizon_plan or {}).get("daily_velocity_blocks")
              or week.get("daily_velocity_blocks") or [])
    if blocks:
        body += _weekly_velocity_blocks_table(blocks, now_ms=now_ms)
    return card_html(f"Sticky Monday master plan · week of {at_label(week['week_ms']).split(' (')[0]}", body, tone)


def qf_audit_html(report: dict | None) -> str | None:
    """The self-audit feedback card (Hammad, message 9, panel D), only when a level was missed."""
    if not report:
        return None
    from core.qf_alerts import at_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    body = (f"<p class='ti-wire-line'>{html.escape(report['note'])}</p>"
            f"<p class='muted'>Projected {report['side']} {money(report['projected'])} · printed {money(report['actual'])}"
            + (f" · the day traded {report['range_ratio']}x the expected range" if report.get("range_ratio") else "")
            + f" · {html.escape(at_label(report['day_ms']).split(' (')[0])}</p>")
    return card_html("Self-audit report", body, "warn")


def qf_directive_html(plan: dict) -> str:
    """The standalone trade directive (Hammad, message 6, panel C): pure figures, no prose."""
    from core.qf_tree import trade_directive
    from core.qf_alerts import window_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    d = trade_directive(plan)
    # one HTML block with no blank lines: Streamlit renders panels as Markdown, and a blank line would end the
    # block and hand the rest to the Markdown parser (collapsed lines, "$…$" read as LaTeX)
    if d["direction"] == "NONE":
        body = (f"<p class='ti-wire-head'>{chip('NONE', 'neutral')} <strong>{html.escape(d['asset'])}</strong></p>"
                f"<p>{html.escape(d['setup_type'])}</p>")
        return card_html("Intraday trade directive", body, "neutral")
    lo, hi = d["entry_zone"]
    tone = "up" if d["direction"] == "LONG" else "down"
    body = (f"<p class='ti-wire-head'>{chip(d['direction'], tone)} <strong>{html.escape(d['asset'])}</strong> "
            f"<span class='muted'>{html.escape(d['setup_type'])}</span></p>"
            "<div class='ti-grid3'>"
            + _kv("Stop loss (whole-day invalidation)", money(d["stop_loss_invalidation"]), "down")
            + _kv("Entry zone", f"{money(lo)} – {money(hi)}")
            + _kv("R:R to TP3", f"{d['risk_reward']}" if d["risk_reward"] else "—")
            + "</div><div class='ti-grid3'>"
            + _kv("TP1", money(d["tp1"]), tone) + _kv("TP2", money(d["tp2"]), tone) + _kv("TP3", money(d["tp3"]), tone)
            + "</div>"
            f"<p class='muted'>Active window: {html.escape(window_label(d['active_start_ms'], d['active_end_ms']))}</p>")
    return card_html("Intraday trade directive", body, tone)


def qf_book_html(report: dict | None, now_ms: int) -> str:
    """Drawer: the recorded order book's last hour - depth now, sweeps, scoops - from the worker's report
    (core.book_metrics). Says plainly when nothing is recorded or the report is stale."""
    from core.qf_alerts import at_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    title = "Order book · scoop & sweep (provisional)"
    if not report:
        return card_html(title, "<p class='muted'>No order-book report yet: the recorder writes one a minute once it "
                                "is running on the server.</p>")
    age_min = (now_ms - report["ts_ms"]) / 60_000
    if age_min > 15:
        return card_html(title, f"<p class='muted'>Last report {age_min:.0f} min ago ({html.escape(at_label(report['ts_ms']))}): "
                                "the recorder or the worker is not running.</p>", "down")
    d = report.get("depth") or {}
    body = ("<div class='ti-grid3'>"
            + _kv("Resting within 25 bps", f"{d.get('bid_025', 0):.1f} / {d.get('ask_025', 0):.1f} BTC "
                                           "<span class='muted'>bids / asks</span>")
            + _kv("Within 100 bps", f"{d.get('bid_100', 0):.1f} / {d.get('ask_100', 0):.1f} BTC")
            + _kv("Imbalance (25 bps)", f"{d.get('imbalance_025', 0):+.2f}",
                  "up" if d.get("imbalance_025", 0) > 0.2 else "down" if d.get("imbalance_025", 0) < -0.2 else "")
            + "</div>")
    sw = report.get("sweeps") or []
    if sw:
        rows = "".join(f"<tr><td>{html.escape(at_label(s['t_ms']))}</td><td>{html.escape(s['side'])} {html.escape(s['direction'])}</td>"
                       f"<td>{money(s['from'])} → {money(s['to'])} ({s['move_bps']:+.0f} bps in {s['seconds']}s)</td>"
                       f"<td><strong>{s['cleared_btc']:.1f} BTC</strong> cleared</td></tr>" for s in reversed(sw))
        body += ("<p class='muted'>Sweeps in the last hour (resting size price ran through within a minute):</p>"
                 f"<table><tbody>{rows}</tbody></table>")
    else:
        body += "<p class='muted'>No sweep in the last hour.</p>"
    sc = report.get("scoops") or []
    if sc:
        rows = "".join(f"<tr><td>{html.escape(s['side'])} wall {money(s['price'])}</td><td><strong>{s['wall_btc']:.1f} BTC</strong>"
                       f" <span class='muted'>now {s['now_btc']:.1f}</span></td><td>tested {s['tested_minutes']} min</td>"
                       f"<td>{html.escape(s['outcome'])}</td></tr>" for s in reversed(sc))
        body += ("<p class='muted'>Scoops (walls price tested without going through):</p>"
                 f"<table><tbody>{rows}</tbody></table>")
    else:
        body += "<p class='muted'>No wall tested in the last hour.</p>"
    rec = report.get("recorded") or {}
    since = at_label(rec["since_ms"]) if rec.get("since_ms") else "—"
    body += (f"<p class='muted ti-note'>Gate.io BTC_USDT perpetual, one snapshot every 5 s, recorded since {html.escape(since)} "
             f"({rec.get('rows', 0):,} rows, {rec.get('mb', 0)} MB). {html.escape(report.get('method', ''))} "
             "These thresholds are ours and provisional; nothing gates on them yet.</p>")
    return card_html(title, body)


def qf_status_html(status: str, messages: list[str] | str | None, plans_today: list[dict]) -> str:
    """Drawer: where the plan stands and the messages the bot has sent about today."""
    from core import quant_forecast as qf
    label, tone = QF_STATUS.get(status, (status.upper(), ""))
    failed = sum(1 for r in plans_today if r["status"] == "invalidated")
    nth = _ORDINAL.get(qf.LOCK_AFTER_INVALIDATIONS, f"{qf.LOCK_AFTER_INVALIDATIONS}th")
    body = (f"<p>{chip(label, tone)} plan #{plans_today[-1]['version'] if plans_today else 0} today · "
            f"{failed} invalidated so far (the {nth} locks the day)</p>")
    msgs = [messages] if isinstance(messages, str) else list(messages or [])
    if msgs:
        body += "<p class='muted'>Sent about today (newest first):</p>" + "".join(
            f"<p class='ti-note-item' style='white-space:pre-line'>{html.escape(x)}</p>" for x in msgs)
    return card_html("Audit & alert status", body, {"up": "up", "down": "down"}.get(tone, "neutral"))


def qf_gameplan_html(plan: dict, live: dict) -> str:
    """Drawer: the regime with its odds and record, the plan in words and who wrote them, the windows, the
    coordinates, both scenarios. The main view carries only the wire plan (qf_wire_html)."""
    from core.qf_alerts import at_label, regime_word, window_label
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    tone = {"bullish": "up", "bearish": "down"}.get(plan["regime"], "neutral")
    odds = []
    if plan.get("p_scenario_a") is not None:
        odds.append(f"{plan['p_scenario_a']:.0%} by the model")
    from core.qf_alerts import record_words
    odds += record_words(plan, live)
    if not live.get("days"):
        odds.append("live record: building (no finished day yet)")
    body = (f"<p><strong>{html.escape(regime_word(plan))}</strong> · {html.escape(' · '.join(odds))}</p>"
            + qf_words_html(plan))
    if plan["regime"] != "locked":
        rows = "".join(f"<tr><td>{'Chop / range' if w['phase'] == 'chop' else 'Expansion'}</td>"
                       f"<td>{html.escape(window_label(w['start_ms'], w['end_ms']))}</td>"
                       f"<td class='muted'>{money(w['lower'])} – {money(w['upper'])}</td></tr>"
                       for w in plan.get("windows") or [])
        if rows:
            body += ("<table><thead><tr><th>Phase</th><th>Time (PKT)</th><th>Box</th></tr></thead>"
                     f"<tbody>{rows}</tbody></table>")
        ph, pl, inv = plan["projected_high"], plan["projected_low"], plan["invalidation"]
        body += ("<div class='ti-grid3'>"
                 + _kv("Predicted low / pullback floor",
                       f"{money(pl['price'])} <span class='muted'>{html.escape(at_label(pl['t_ms']))}</span>")
                 + _kv("Predicted high target",
                       f"{money(ph['price'])} <span class='muted'>{html.escape(at_label(ph['t_ms']))}</span>")
                 + _kv("Hard invalidation (4h close)", " / ".join(f"{side} {money(v)}" for side, v in inv.items()), "down")
                 + "</div>")
        w = plan.get("writeup") or {}
        a, b = (w["scenario_a"], w["scenario_b"]) if w.get("summary") else (plan["scenario_a"], plan["scenario_b"])
        body += (f"<p><strong>Scenario A ({plan['p_scenario_a']:.0%}):</strong> {html.escape(a)}</p>"
                 f"<p><strong>Scenario B ({1 - plan['p_scenario_a']:.0%}):</strong> {html.escape(b)}</p>")
    elif plan.get("day_range"):
        body += (f"<p class='muted'>Today's range so far: {money(plan['day_range'][0])} – "
                 f"{money(plan['day_range'][1])}.</p>")
    body += qf_preflight_html(plan)
    return card_html(f"Plan detail · #{plan['version']} · made {at_label(plan['created_ms'])}", body, tone)


def qf_preflight_html(plan: dict) -> str:
    """Drawer: what the Trap Head and Economic Data checks found before this plan was built."""
    from core.qf_alerts import at_label
    pre = plan.get("preflight")
    if not pre:
        return ""
    bits = [pre.get("trap", {}).get("label") or "Trap Agent: not checked"]
    if plan.get("preflight_override") == "trap":
        bits.append("direction overridden to NEUTRAL / RANGE-BOUND")
    for w in pre.get("macro") or []:
        bits.append(f"{w['title']} at {at_label(w['t_ms'])}: forced chop window "
                    f"{at_label(w['start_ms'])} – {at_label(w['end_ms'])}")
    if not pre.get("macro"):
        bits.append("no high-impact USD release in the window")
    out = f"<p class='muted ti-note'>Pre-flight: {html.escape(' · '.join(bits))}.</p>"
    if pre.get("errors"):
        out += f"<p class='muted ti-note'>Not checked: {html.escape('; '.join(pre['errors']))}.</p>"
    return out


def qf_words_html(plan: dict) -> str:
    """The game plan in words: the AI's, checked against the numbers, or the code's own when there is none
    or it failed a check - and which one the reader is looking at."""
    from core import quant_forecast as qf
    from core.qf_alerts import at_label
    w = plan.get("writeup") or {}
    if w.get("summary"):
        return (f"<p>{html.escape(w['summary'])}</p><p class='muted ti-note'>Written by {html.escape(w.get('model') or 'the AI')} "
                "from the numbers on this card; every price, time and percentage was checked against them.</p>")
    note = (f"The AI write-up was not used ({html.escape(w['rejected'])}), so this is the code's own text."
            if w.get("rejected") else "Written from the numbers by the code.")
    return f"<p>{html.escape(qf.directive(plan, at_label))}</p><p class='muted ti-note'>{note}</p>"


def qf_levels_html(plan: dict) -> str:
    """The levels with the chance price trades there before the day ends, and why the plan leans as it does."""
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    reach = [lv for lv in plan.get("levels") or [] if lv["p_touch"] >= 0.01]
    body = ""
    if reach:
        rows = "".join(f"<tr><td>{html.escape(lv['label'])}</td><td>{money(lv['price'])}</td>"
                       f"<td><strong>{lv['p_touch']:.0%}</strong></td></tr>" for lv in reach)
        body += ("<p class='muted'>Chance price trades at each level before the day ends:</p>"
                 "<table><thead><tr><th>Level</th><th>Price</th><th>Odds</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>")
    zones = plan.get("liquidation_zones") or []
    if zones:
        body += "<p class='muted'>" + html.escape(" · ".join(
            f"{'estimated liquidation zone' if z['oi_surge'] else 'air pocket'} {money(z['low'])}–{money(z['high'])}"
            for z in zones)) + "</p>"
        body += ("<p class='muted ti-note'>Estimated from the 1h volume profile's air pockets where Gate.io open "
                 "interest surged: not exchange liquidation data.</p>")
    parts = plan.get("parts") or {}
    if parts:
        rows = "".join(f"<tr><td>{html.escape(k.replace('_', ' '))}</td><td>{v['value']:+.2f}</td>"
                       f"<td class='muted'>{html.escape(v['note'])}</td></tr>" for k, v in parts.items())
        g = plan.get("garch") or {}
        body += (f"<p class='muted'>Why it leans {plan['score']:+.2f} (-1 bearish … +1 bullish; "
                 "under ±0.20 is no lean):</p>"
                 "<table><thead><tr><th>Read</th><th>Score</th><th>What it saw</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>")
        if g:
            body += (f"<p class='muted'>GARCH(1,1): alpha {g['alpha']:.2f}, beta {g['beta']:.2f}; volatility now "
                     f"{g['compression']:.0%} of its usual level{' (compressed)' if g.get('compressed') else ''}.</p>")
    body += _qf_model_notes(plan)
    return card_html("Levels and the lean", body or "<p class='muted'>Nothing to show for a locked day.</p>")


def _qf_model_notes(plan: dict) -> str:
    """The self-calibration and the liquidation gravity the plan was built with, in one short line each."""
    money = lambda x: fmt_num(x, 0, "$")  # noqa: E731
    out = ""
    c = plan.get("calibration") or {}
    if c.get("days") and c.get("ratio") is not None:
        out += (f"<p class='muted'>Volatility auto-calibrated: sigma ×{c['scale']:.2f}. The last {c['days']} days traded "
                f"{c['ratio']:.2f}× the range the model expected (bounded {c['bounds'][0]}–{c['bounds'][1]}).</p>")
    elif c:
        out += "<p class='muted'>Volatility not calibrated: too little history behind this plan.</p>"
    gr = plan.get("gravity") or {}
    if gr.get("active"):
        names = ", ".join(f"{a['label']} {money(a['price'])}" for a in gr["attractors"][:6])
        out += (f"<p class='muted'>Liquidation gravity on (k {gr['k']:.2f}): the simulated paths drift towards the nearest "
                f"liquidation zone, air pocket or dealer wall, at most half an hour's sigma an hour. Pulling: {html.escape(names)}.</p>")
    elif gr.get("shadow"):
        sh = gr["shadow"]
        out += (f"<p class='muted'>Liquidation gravity measured in shadow (k {sh['k']:.2f}): steered by the plan's "
                f"{len(gr['attractors'])} liquidation zones and dealer walls it would have projected a high of "
                f"{money(sh['projected_high'])} and a low of {money(sh['projected_low'])}. It does not steer the live plan: "
                "the 60-day backtest made the level-touch odds worse. Its record is kept beside the live one below.</p>")
    elif gr:
        out += "<p class='muted'>Liquidation gravity off: no liquidation zone or dealer wall to pull today.</p>"
    return out


def _qf_record_line(rec: dict, name: str) -> str:
    n = rec.get("days") or 0
    if not n:
        return f"<p><strong>{name}:</strong> no finished days yet.</p>"
    return (f"<p><strong>{name}, {n} days:</strong> direction calls right {rec.get('direction_right', 0)} of "
            f"{rec.get('direction_days', 0)} · range days held {rec.get('range_held', 0)} of {rec.get('range_days', 0)} "
            f"(a range day is right whenever its box holds, so it is counted apart) · predicted high "
            f"within tolerance {rec['high_hit']} · low {rec['low_hit']} · high's time within 2h "
            f"{rec['high_time_hit']} · low's time within 2h {rec['low_time_hit']} · closed inside the 68% envelope "
            f"{rec['band_held']} · invalidated {rec['invalidated']}</p>")


def _qf_shadow_line(rec: dict, name: str = "Live") -> str:
    """Liquidation gravity's shadow record against the live plan on the same days, or nothing."""
    n = rec.get("shadow_days") or 0
    if not n:
        return ""
    return (f"<p><strong>{name}:</strong> shadow only, on the {n} of those days with a level to pull: "
            f"it would have put the high within tolerance {rec['shadow_high_hit']} times (the live plan {rec['live_high_hit_on_shadow_days']}) "
            f"and the low {rec['shadow_low_hit']} times (the live plan {rec['live_low_hit_on_shadow_days']}).</p>")


def qf_shadow_card_html(live: dict, backtest: dict | None = None) -> str:
    """Hammad's ask: the shadow ledger visible on its own, labelled, never mixed into the live record."""
    body = _qf_shadow_line(live, "Live") + (_qf_shadow_line(backtest, "Backtest") if backtest else "")
    if not body:
        return ""
    return card_html("Liquidation gravity · shadow ledger", body + (
        "<p class='muted ti-note'>A parallel record only: the live plan is never steered by it. It stays in shadow "
        "until it beats the live plan on enough days to mean something.</p>"))


def qf_record_html(backtest: dict | None, live: dict, history: list[dict]) -> str:
    """How the morning plans have done: replayed on past days, and live once days finish. The shadow
    ledger follows on its own card."""
    from core.qf_alerts import REGIME_WORD
    from core.trades import fmt_date
    body = _qf_record_line(live, "Live")
    if backtest:
        body += _qf_record_line(backtest, "Backtest")
        if backtest.get("days"):
            body += (f"<p class='muted ti-note'>{html.escape(backtest.get('method', ''))}; "
                     "a high or low counts as right within a quarter of the projected day's range.</p>")
    rows = ""
    for r in history[:14]:
        o = r.get("outcome") or {}
        res = ("not finished" if not o else "no forecast" if not o.get("scored") else
               ("right" if o["scenario_a_right"] else "wrong")
               + f" · high {fmt_num(o['high'], 0, '$')} · low {fmt_num(o['low'], 0, '$')}")
        rows += (f"<tr><td>{html.escape(fmt_date(r['day_ms']))} #{r['version']}</td>"
                 f"<td>{html.escape(REGIME_WORD.get(r['regime'], r['regime']))}</td>"
                 f"<td>{html.escape(r['status'])}</td><td class='muted'>{html.escape(res)}</td></tr>")
    if rows:
        body += ("<table><thead><tr><th>Day · plan</th><th>Regime</th><th>Status</th><th>Result</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>")
    return card_html("Track record", body) + qf_shadow_card_html(live, backtest)
