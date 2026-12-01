"""Quant Forecast audit and alerts: the day's plan watched on every pass (the 24/7 worker's, and the page's).

The tiers, as agreed with Hammad (28 Oct):

* CAUTION (tier 1) - a closed 15-minute candle moves more than CAUTION_SIGMA times that hour's expected
  15-minute move against the plan, or the last hour's taker delta turns against it at CVD_FLIP_X times
  its usual size, while invalidation holds. On a neutral plan any such move counts, either way. At most
  one caution an hour.
* MODEL HELD (tier 2B) - after a shock like that, price takes back at least half of it within
  HOLD_WINDOW_MS without breaking invalidation.
* INVALIDATED (tier 3) - a decisive breach of the whole-day invalidation level
  (core.quant_forecast.invalidation_hit: a 4h close or two hourly closes in a row beyond the level; the
  single-candle tests were retired 30 Oct). The plan is replaced by Scenario B - a new forecast for the rest of the day, drawn
  on a secondary chart under the voided one; the LOCK_AFTER_INVALIDATIONS-th failure locks the day instead.
* The magnitude scaler (core.quant_forecast.magnitude_scale) runs on every pass that finds the plan intact
  and widens its target once when open interest or taker flow shows more force than the simulation gave it.
  Every message carries the compact timeline (which window is active, which is next) - message 6.
* Wording batch 2 (6 Nov, the owner agreed the rewrite): the bot's messages are plain sentences with one
  header shape ("📊 DAY PLAN · Thu 05 Nov · BTC $80,467", "⚠️ SHARP MOVE · BTC $76,840", "🟢 PLAN HELD",
  "🔴 DAY PLAN OFF", "🔴 DAY PLAN OFF AGAIN"); the stat line, the chop list and the spec's phrases
  ("Order flow metrics are moving differently than baseline projection", "Macro structure breached") are
  gone from Discord. The dashboard's wire panel keeps regime_line and windows_line. A MODEL HELD within
  HELD_GAP_MS of its own caution is not sent: both said the plan stands about the same candle.

Detection is read from the candles each pass, so it holds no state of its own; what is new is decided by
the alert ledger's unique keys, and who replaces a plan by the one-statement update in the store. A plan's
row is written before its AI write-up is asked for, so a day can never be left with no active plan by a slow
or failing model, and a pass that finds the day's last plan closed with nothing after it (a crash between
the two steps) builds the replacement then. An alert older than SEND_WITHIN_MS (the worker was down) is
skipped: an hour-old caution is not news."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone

import pandas as pd

from core import qf_preflight
from core import quant_forecast as qf
from core.alerts import Event

log = logging.getLogger(__name__)

HOUR_MS = qf.HOUR_MS
M15_MS = 900_000
CAUTION_SIGMA = 2.0
CVD_BARS = 4                     # the last hour of 15-minute taker delta
CVD_TYPICAL_ROWS = 96            # its usual size, from the day before
CVD_FLIP_X = 1.5
HOLD_WINDOW_MS = HOUR_MS
HELD_GAP_MS = 30 * 60_000        # a hold this soon after its caution repeats it (5 Nov: 15 minutes apart)
SEND_WITHIN_MS = 30 * 60_000
LEAN_WORD = {"bullish": "Leaning higher", "bearish": "Leaning lower", "neutral": "Range day",
             "locked": "Stand aside (locked)"}
REGIME_WORD = {"bullish": "BULLISH EXPANSION", "bearish": "BEARISH EXPANSION",
               "neutral": "NEUTRAL / RANGE-BOUND", "locked": "LOCKOUT MODE: HIGH CHOP / STAND ASIDE"}


def _money(x) -> str:
    return "—" if x is None else f"${x:,.0f}"


def _clock(ms: int) -> tuple[str, str]:
    u = datetime.fromtimestamp(ms / 1000, timezone.utc)
    k = datetime.fromtimestamp(ms / 1000 + 5 * 3600, timezone.utc)
    return f"{u:%H:%M}", f"{k:%H:%M}"


def at_label(ms: int, include_date: bool = False) -> str:
    """Return a timestamp in Pakistan Standard Time."""
    pkt = datetime.fromtimestamp(ms / 1000 + 5 * 3600, timezone.utc)
    return f"{pkt:%a %d · %H:%M} PKT" if include_date else f"{pkt:%H:%M} PKT"


def window_label(start_ms: int, end_ms: int) -> str:
    """Return a time range in Pakistan Standard Time."""
    (_, start), (_, end) = _clock(start_ms), _clock(end_ms)
    return f"{start}–{end} PKT"


def _against(regime: str) -> int:
    """Which way a move hurts the plan: -1 down hurts a bullish plan, +1 up a bearish one, 0 either way."""
    return {"bullish": -1, "bearish": 1}.get(regime, 0)


def _sigma_15m(plan: dict, t_ms: int) -> float | None:
    """The plan's expected 15-minute move (as a log return) for the hour holding t_ms: half the whole
    hour's sigma (a quarter of its variance). The whole hour's, not the first hour's remaining-minutes
    sigma, which is scaled down for the path and would make an ordinary candle look like a shock."""
    for h in plan.get("hours") or []:
        if t_ms <= h["t_ms"]:
            return h.get("sigma_full_pct", h["sigma_pct"]) / 100 / 2
    return None


def _closed_since(df: pd.DataFrame | None, bar_ms: int, since_ms: int, now_ms: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "close"])
    t = df["timestamp"].astype("int64")
    return df[(t + bar_ms > since_ms) & (t + bar_ms <= now_ms)].reset_index(drop=True)


def shocks(plan: dict, m15: pd.DataFrame | None, now_ms: int) -> list[dict]:
    """Closed 15-minute candles since the plan was made that moved CAUTION_SIGMA times the expected
    15-minute move against it (either way on a neutral plan)."""
    rows = _closed_since(m15, M15_MS, plan["created_ms"], min(now_ms, plan["end_ms"]))
    if m15 is None or rows.empty:
        return []
    allc = m15.set_index(m15["timestamp"].astype("int64"))["close"].astype(float)
    sign = _against(plan["regime"])
    out = []
    for t, close in zip(rows["timestamp"].astype("int64"), rows["close"].astype(float)):
        prev = allc.get(int(t) - M15_MS)
        s = _sigma_15m(plan, int(t) + M15_MS)
        if prev is None or not s or prev <= 0:
            continue
        r = math.log(close / prev)
        size = r * sign if sign else abs(r)
        if size > CAUTION_SIGMA * s:
            out.append({"t_ms": int(t) + M15_MS, "from": round(float(prev), 2), "to": round(close, 2),
                        "sigmas": round(abs(r) / s, 1)})
    return out


def cvd_flips(plan: dict, flow15: pd.DataFrame | None, now_ms: int) -> list[dict]:
    """The moments the last hour's taker delta turned against a directional plan at CVD_FLIP_X its usual
    size (the first 15 minutes of each such stretch only)."""
    sign = _against(plan["regime"])
    if not sign or flow15 is None or flow15.empty or "delta" not in flow15:
        return []
    f = flow15[flow15["timestamp"].astype("int64") + M15_MS <= now_ms].reset_index(drop=True)
    roll = f["delta"].astype(float).rolling(CVD_BARS).sum()
    typical = roll.abs().rolling(CVD_TYPICAL_ROWS, min_periods=24).mean().shift(CVD_BARS)
    against = (roll * sign > 0) & (roll.abs() > CVD_FLIP_X * typical)
    out = []
    for i in range(len(f)):
        t_close = int(f["timestamp"].iloc[i]) + M15_MS
        if t_close <= plan["created_ms"] or t_close > plan["end_ms"]:
            continue
        if bool(against.iloc[i]) and not (i > 0 and bool(against.iloc[i - 1])):
            out.append({"t_ms": t_close, "delta_btc": round(float(roll.iloc[i]), 1)})
    return out


def held_after(shock: dict, m15: pd.DataFrame | None, now_ms: int, invalidated_ms: int | None) -> int | None:
    """When price took back half the shock within HOLD_WINDOW_MS, invalidation intact; else None."""
    if m15 is None:
        return None
    rows = _closed_since(m15, M15_MS, shock["t_ms"], min(now_ms, shock["t_ms"] + HOLD_WINDOW_MS))
    half = shock["to"] + 0.5 * (shock["from"] - shock["to"])
    down = shock["to"] < shock["from"]
    for t, close in zip(rows["timestamp"].astype("int64"), rows["close"].astype(float)):
        t_close = int(t) + M15_MS
        if invalidated_ms is not None and t_close >= invalidated_ms:
            return None
        if (close >= half) if down else (close <= half):
            return t_close
    return None


def audit(plan: dict, frames: dict, flow15: pd.DataFrame | None, now_ms: int) -> dict:
    """Where the active plan stands now: status, the cautions and holds since it was made, and the
    invalidation if price has broken it."""
    if plan.get("regime") == "locked":
        return {"status": "locked", "cautions": [], "holds": [], "invalidation": None}
    h1, m15 = frames.get("1h"), frames.get("15m")
    inv = qf.invalidation_hit(plan, h1, now_ms) if h1 is not None else None
    inv_ms = inv["close_ms"] if inv else None
    cautions = []
    for s in shocks(plan, m15, now_ms):
        if inv_ms is None or s["t_ms"] < inv_ms:
            cautions.append({**s, "why": "move"})
    for c in cvd_flips(plan, flow15, now_ms):
        if inv_ms is None or c["t_ms"] < inv_ms:
            cautions.append({**c, "why": "flow"})
    cautions.sort(key=lambda c: c["t_ms"])
    holds = []
    for s in (c for c in cautions if c["why"] == "move"):
        t = held_after(s, m15, now_ms, inv_ms)
        if t is not None:
            holds.append({"t_ms": t, "shock_ms": s["t_ms"], "from": s["from"], "to": s["to"]})
    last_c = cautions[-1]["t_ms"] if cautions else None
    last_h = holds[-1]["t_ms"] if holds else None
    status = ("invalidated" if inv else
              "model held" if last_h and (last_c is None or last_h >= last_c) and now_ms - last_h <= 4 * HOUR_MS else
              "caution" if last_c and now_ms - last_c <= HOUR_MS else "on track")
    return {"status": status, "cautions": cautions, "holds": holds, "invalidation": inv}


# ---------- the messages ----------

def _inv_text(plan: dict) -> str:
    inv = plan.get("invalidation") or {}
    parts = [f"{'below' if side == 'below' else 'above'} {_money(v)}" for side, v in inv.items()]
    return " or ".join(parts) if parts else "none"


def record_words(plan: dict, live: dict | None) -> list[str]:
    """The record that matters for this plan's kind: direction calls for a directional plan, range days
    for a neutral one, from the backtest and the live days."""
    key = ("range_held", "range_days", "range held") if plan.get("regime") == "neutral" else         ("direction_right", "direction_days", "direction right")
    out = []
    for name, rec in (("backtest", plan.get("backtest") or {}), ("live", live or {})):
        if rec.get(key[1]):
            out.append(f"{name}: {key[2]} {rec[key[0]]} of {rec[key[1]]} days")
    return out


def trap_label(plan: dict) -> str | None:
    """'Trap Agent: Clear' or 'Trap Agent: BULL TRAP active (4H)', from the pre-flight the plan was built with."""
    return ((plan.get("preflight") or {}).get("trap") or {}).get("label")


def regime_word(plan: dict) -> str:
    """The regime as the reader sees it: 'EVENT REGIME · Congressional Elections' on an event day
    (election-day fix 3), else REGIME_WORD."""
    ev = plan.get("event_regime")
    if ev:
        return f"EVENT REGIME · {ev.get('title')}"
    return REGIME_WORD[plan["regime"]]


def _event_title(plan: dict) -> str | None:
    ev = plan.get("event_regime")
    return ev.get("title") if ev else None


def _event_clause(plan: dict) -> str:
    """' on an event day (Congressional Elections)' or '': every tier names the event (fix 3)."""
    t = _event_title(plan)
    return f" on an event day ({t})" if t else ""


def lean_line(plan: dict, live: dict | None = None) -> str:
    """'Leaning higher · 60% confidence · record 1 of last 3 days.' - the bot's second line."""
    t = _event_title(plan)
    bits = [f"Event day: {t}" if t else LEAN_WORD.get(plan["regime"], plan["regime"])]
    p = plan.get("p_scenario_a")
    if p is not None:
        bits.append(f"{p:.0%} confidence")
    rate = qf.hit_rate(plan, live)
    if rate:
        bits.append(rate.replace("live: ", "record ").replace("backtest: ", "backtest record "))
    return " · ".join(bits) + "."


def trap_sentence(plan: dict, trap: str | None = None) -> str:
    """'A bull trap is active on the 4-hour chart: the day is held to a range.' from the pre-flight's
    label ('Trap Agent: BULL TRAP active (4H)'), or '' when it is clear."""
    import re
    label = trap or trap_label(plan) or ""
    m = re.match(r"Trap Agent: (.+?) active \((\d+)H\)", label)
    if not m:
        return ""
    names = [n.strip().lower() for n in m.group(1).split("+")]
    who = " and a ".join(names)
    return f"A {who} {'are' if len(names) > 1 else 'is'} active on the {m.group(2)}-hour chart: the day is held to a range."


def directive_sentence(plan: dict) -> str:
    """The directive without the event prefix the header already carries."""
    w = qf.wire_line(plan)
    if _event_title(plan) and w.startswith("Event regime (") and "): " in w:
        w = w.split("): ", 1)[1]
        w = w[:1].upper() + w[1:]
    return w


def range_line(plan: dict) -> str:
    """'Expected range $79,600–$80,800 until 05:00 PKT, low near 08:00 PKT, high
    near 19:00 PKT. Plan is off below $79,000.' The times only when they are an hour or more
    apart (5 Nov: 'Low at 13:00 → High at 13:00')."""
    pl, ph = plan["projected_low"], plan["projected_high"]
    line = f"Expected range {_money(pl['price'])}–{_money(ph['price'])} until {at_label(plan['end_ms'])}"
    if abs(int(pl["t_ms"]) - int(ph["t_ms"])) >= HOUR_MS:
        line += f", low near {at_label(pl['t_ms'])}, high near {at_label(ph['t_ms'])}"
    label = "Plan B" if plan.get("version") else "Plan"
    return f"{line}. {label} is off {_inv_text(plan)}."


def busiest_line(plan: dict) -> str:
    """'Busiest hours today: 13:00–14:00 and 17:00–21:00 PKT.' - the
    expansion windows, at most two; '' without any."""
    ws = sorted((w for w in plan.get("windows") or [] if w["phase"] == "expansion"), key=lambda w: w["start_ms"])[:2]
    if not ws:
        return ""
    pkt = " and ".join(f"{_clock(w['start_ms'])[1]}–{_clock(w['end_ms'])[1]}" for w in ws)
    return f"Busiest hours today: {pkt} PKT."


def trade_line(plan: dict) -> str:
    return directive_line(plan).replace(" · TP ", " · targets ")


def _span(n: dict) -> str:
    """Return a window in Pakistan Standard Time."""
    (_, start), (_, end) = _clock(n["start_ms"]), _clock(n["end_ms"])
    return f"{start}–{end} PKT"


def _nodes(plan: dict, now_ms: int | None) -> tuple[dict | None, dict | None]:
    from core.qf_tree import current_and_next, timeline_tree
    return current_and_next(timeline_tree(plan, plan["created_ms"] if now_ms is None else now_ms))


def now_line(plan: dict, now_ms: int) -> str:
    """'Now: chop, $74,887–$77,170.' (or 'Next: …' before the first window), '' on a locked plan."""
    active, nxt = _nodes(plan, now_ms)
    n, word = (active, "Now") if active else (nxt, "Next")
    return f"{word}: {n['phase']}, {_money(n['low'])}–{_money(n['high'])}." if n else ""


def now_next_line(plan: dict, now_ms: int | None = None) -> str:
    """'Now (05:00–10:00 PKT): normal, $79,370–$81,579. Next (…): chop, $…–$….'"""
    active, nxt = _nodes(plan, now_ms)
    bits = [f"{word} ({_span(n)}): {n['phase']}, {_money(n['low'])}–{_money(n['high'])}."
            for word, n in (("Now", active), ("Next", nxt)) if n]
    return " ".join(bits)


def _window_clause(plan: dict, t_ms: int) -> str:
    """' in the chop window (21:00–05:00 PKT)' or ''."""
    active, nxt = _nodes(plan, t_ms)
    n = active or nxt
    return f" in the {n['phase']} window ({_span(n)})" if n else ""


def regime_line(plan: dict, trap: str | None = None, live: dict | None = None) -> str:
    """'BULLISH EXPANSION | 62% Confidence | live: 7 of last 10 days | Trap Agent: Clear' - the top line of
    the wire plan (Hammad, message 5). The hit rate is the last RECENT_DAYS, live once a day has finished."""
    p = plan.get("p_scenario_a")
    bits = [regime_word(plan)]
    if p is not None:
        bits.append(f"{p:.0%} Confidence")
    rate = qf.hit_rate(plan, live)
    if rate:
        bits.append(rate)
    trap = trap or trap_label(plan)
    if trap:
        bits.append(trap)
    return " | ".join(bits)


def windows_line(plan: dict) -> str:
    """'Chop 05:00–11:00 PKT · Expansion 18:00–21:00 PKT' or ''."""
    parts = []
    for phase, word in (("chop", "Chop"), ("expansion", "Expansion")):
        ws = [window_label(w["start_ms"], w["end_ms"]) for w in plan.get("windows") or [] if w["phase"] == phase]
        if ws:
            parts.append(f"{word} " + ", ".join(ws[:3]))
    return " · ".join(parts)


def coordinates_line(plan: dict) -> str:
    pl, ph = plan["projected_low"], plan["projected_high"]
    return (f"Low {_money(pl['price'])} at {at_label(pl['t_ms'])} → High {_money(ph['price'])} at "
            f"{at_label(ph['t_ms'])}")


def _node_label(n: dict) -> str:
    return f"{n['emoji']} {window_label(n['start_ms'], n['end_ms'])} {n['phase']} {_money(n['low'])}–{_money(n['high'])}"


def timeline_line(plan: dict, now_ms: int | None = None) -> str:
    """The compact timeline tree for a message, using PKT-only windows."""
    from core.qf_tree import current_and_next, timeline_tree
    nodes = timeline_tree(plan, plan["created_ms"] if now_ms is None else now_ms)
    active, nxt = current_and_next(nodes)
    bits = []
    if active:
        bits.append("Now " + _node_label(active))
    if nxt:
        bits.append("Next " + _node_label(nxt))
    done = sum(1 for n in nodes if n["state"] == "COMPLETED_FADED")
    if nodes and done:
        bits.append(f"{done} of {len(nodes)} windows passed")
    return " · ".join(bits)


def window_state(plan: dict, now_ms: int) -> str:
    """Return the active window for a tier message's tag in PKT."""
    from core.qf_tree import current_and_next, timeline_tree
    active, nxt = current_and_next(timeline_tree(plan, now_ms))
    n = active or nxt
    return f"{window_label(n['start_ms'], n['end_ms'])} {n['phase']} window" if n else "no window"


def directive_line(plan: dict) -> str:
    """'Trade: LONG · entry $79,600–$79,900 · stop $79,000 · TP $80,200 / $80,500 / $80,800' or ''."""
    from core.qf_tree import trade_directive
    d = trade_directive(plan)
    if d["direction"] == "NONE":
        return ""
    return (f"Trade: {d['direction']} · entry {_money(d['entry_zone'][0])}–{_money(d['entry_zone'][1])} · "
            f"stop {_money(d['stop_loss_invalidation'])} · TP {_money(d['tp1'])} / {_money(d['tp2'])} / {_money(d['tp3'])}")


def plan_headline(plan: dict, live: dict | None = None, title: str = "DAY PLAN",
                  trap: str | None = None, now_ms: int | None = None) -> str:
    """The day's plan as the bot sends it (wording batch 2): the header with the date and the price; the lean,
    the confidence and the record; a trap holding the day to a range, when one is; the event's note on an
    event day; the one-sentence directive; the expected range, until when, and where the plan is off; the
    window now and next; the busiest hours; the trade figures on a directional day. The record's detail,
    the chop list and the stat line stay on the dashboard's drawer."""
    d = datetime.fromtimestamp(plan["day_ms"] / 1000, timezone.utc)
    lines = [f"📊 {title} · {d:%a %d %b} · BTC {_money(plan['origin'])}", lean_line(plan, live)]
    if plan["regime"] == "locked":
        lines.append(plan["scenario_a"] + f" Until {at_label(plan['end_ms'])}.")
        if plan.get("day_range"):
            lines.append(f"Today's range so far: {_money(plan['day_range'][0])}–{_money(plan['day_range'][1])}.")
        return "\n".join(lines)
    if trap_sentence(plan, trap):
        lines.append(trap_sentence(plan, trap))
    if plan.get("event_regime"):
        lines.append(f"{plan['event_regime'].get('note')}.")
    lines += [directive_sentence(plan), range_line(plan)]
    for extra in (now_next_line(plan, now_ms), busiest_line(plan), trade_line(plan)):
        if extra:
            lines.append(extra)
    return "\n".join(lines)


def caution_headline(plan: dict, c: dict, price: float | None = None) -> str:
    """Tier 1: what moved, in which window, the plan still stands and where it is off, what to do. The
    flow variant carries the spot price in its header (its shock has no 'to'; 5 Nov sent None)."""
    stands = f"The day plan still stands: it is only off {_inv_text(plan)}. Do nothing new; "
    if c["why"] == "move":
        return "\n".join(ln for ln in [
            f"⚠️ SHARP MOVE · BTC {_money(c['to'])}",
            f"A 15-minute candle moved {c['sigmas']}x its usual size ({_money(c['from'])} → {_money(c['to'])})"
            f"{_window_clause(plan, c['t_ms'])}{_event_clause(plan)}.",
            stands + "watch the next 15-minute close.",
            now_line(plan, c["t_ms"])] if ln)
    sellers, wc = float(c.get("delta_btc") or 0) < 0, _window_clause(plan, c["t_ms"])
    return "\n".join(ln for ln in [
        f"⚠️ {'SELLING' if sellers else 'BUYING'} PRESSURE AGAINST THE PLAN · BTC {_money(price)}",
        f"In the last hour {'sellers' if sellers else 'buyers'} did {abs(float(c.get('delta_btc') or 0)):,.0f} BTC more than "
        f"the other side, against the plan's direction{(',' + wc) if wc else ''}{_event_clause(plan)}.",
        stands + "if it continues, expect a PLAN HELD or DAY PLAN OFF message.",
        now_line(plan, c["t_ms"])] if ln)


def held_headline(plan: dict, h: dict) -> str:
    """Tier 2B: the move did not break the plan; price stayed on the right side of the line."""
    inv = plan.get("invalidation") or {}
    where = (f"above {_money(inv['below'])}" if list(inv) == ["below"] else
             f"below {_money(inv['above'])}" if list(inv) == ["above"] else
             f"inside {_money(inv.get('below'))}–{_money(inv.get('above'))}")
    t = _event_title(plan)
    stands = f"The day plan stands; it is an event day ({t})." if t else "The day plan stands."
    return "\n".join(ln for ln in [
        f"🟢 PLAN HELD · BTC {_money(h['to'])}",
        f"The sharp move to {_money(h['to'])} did not break the plan: price stayed {where}. {stands}",
        now_line(plan, h["t_ms"])] if ln)


def _closed_words(hit: dict) -> str:
    basis = str(hit.get("basis") or "")
    if basis == "4-hour close":
        return "A 4-hour candle closed"
    if basis.endswith("hourly closes in a row"):
        return "A second 1-hour candle in a row closed"
    return f"A {basis} landed" if basis else "Price closed"


def invalidated_headline(plan: dict, hit: dict, new: dict | None) -> str:
    """Tier 3: the close that ended the morning plan, then Plan B (the replacement), or the lockout."""
    close = (f"{_closed_words(hit)} at {_money(hit['close'])}, {hit['side']} the {_money(hit['level'])} line at "
             f"{at_label(hit['close_ms'])}")
    event = _event_clause(plan)
    if new is not None and new["regime"] == "locked":
        nth = _TIMES.get(qf.LOCK_AFTER_INVALIDATIONS, f"{qf.LOCK_AFTER_INVALIDATIONS}th")
        lines = [f"🔴 DAY PLAN OFF AGAIN · BTC {_money(hit['close'])}",
                 f"{close}{(',' + event) if event else ''}. That is the {nth} time today, so there is no plan for the "
                 f"rest of the day: stand aside until {at_label(new['end_ms'])}."]
        if new.get("day_range"):
            lines.append(f"Today's range so far: {_money(new['day_range'][0])}–{_money(new['day_range'][1])}.")
        return "\n".join(lines)
    head = f"🔴 DAY PLAN OFF · BTC {_money(hit['close'])}\n{close}{(',' + event) if event else ''}. The morning plan is over; "
    if new is None:
        return head + "the replacement follows on the next pass."
    return head + "here is the replacement.\n" + plan_headline(new, title="PLAN B", now_ms=new["created_ms"])


_TIMES = {2: "second", 3: "third"}


def _key(plan: dict, *parts) -> str:
    return ":".join(["qf", str(plan["day_ms"]), str(plan["version"]), *map(str, parts)])


def audit_events(plan: dict, a: dict, now_ms: int, price: float | None = None) -> list[Event]:
    """Cautions (one an hour) and holds as alert events; stale ones are dropped, not sent late.

    The hour is taken by the caution that is sent, not by a stale one that was not: the ledger's key per
    hour still keeps a second caution in the same hour from going out. A PLAN HELD goes out only for a
    shock whose caution went out, else it answers a message nobody got, and only HELD_GAP_MS or more
    after that caution, else it repeats it (5 Nov: 15 minutes apart, both saying the plan stands)."""
    out, hours_seen, sent_shocks = [], set(), set()
    for c in a["cautions"]:
        bucket = c["t_ms"] // HOUR_MS
        if bucket in hours_seen or now_ms - c["t_ms"] > SEND_WITHIN_MS:
            continue
        hours_seen.add(bucket)
        sent_shocks.add(c["t_ms"])
        out.append(Event("qf_caution", _key(plan, "caution", bucket), caution_headline(plan, c, price),
                         c.get("to") if c.get("to") is not None else price))
    for h in a["holds"]:
        if h["shock_ms"] in sent_shocks or _shock_was_sent(a, h, now_ms):
            if now_ms - h["t_ms"] <= SEND_WITHIN_MS and h["t_ms"] - h["shock_ms"] >= HELD_GAP_MS:
                out.append(Event("qf_held", _key(plan, "held", h["shock_ms"]), held_headline(plan, h), h["to"]))
    return out


def _shock_was_sent(a: dict, h: dict, now_ms: int) -> bool:
    """Whether the shock behind this hold was the first caution of its hour (so an earlier pass sent it)."""
    bucket = h["shock_ms"] // HOUR_MS
    first = next((c for c in a["cautions"] if c["t_ms"] // HOUR_MS == bucket), None)
    return bool(first) and first["t_ms"] == h["shock_ms"]


# ---------- one pass ----------

def _legacy_scheduled_horizon_events(store, m, now_ms: int, daily_plan: dict | None = None) -> list[Event]:
    """Plain-English, strictly scheduled multi-horizon Discord outlook and outcome messages."""
    from core import qf_horizons
    from datetime import datetime, timezone

    def in_window(target: int, tolerance_ms: int = 10 * 60_000) -> bool:
        return target <= now_ms < target + tolerance_ms

    def fmt_time(ms: int, include_date: bool = False) -> str:
        pkt = datetime.fromtimestamp(ms / 1000 + 5 * 3600, timezone.utc)
        return f"{pkt:%a %d · %H:%M} PKT" if include_date else f"{pkt:%H:%M} PKT"

    def structure(payload: dict) -> str:
        market_structure = str(payload.get("market_structure") or "")
        if market_structure.startswith("CHOPPY"):
            return "Choppy / range-bound"
        direction = str(payload.get("directional_regime") or "neutral").lower()
        return f"Trending {direction}" if direction in ("bullish", "bearish") else "Choppy / range-bound"

    def path_and_zones(payload: dict) -> str:
        sequence = payload.get("path_sequence") or {}
        first, second = sequence.get("first_target") or {}, sequence.get("second_target") or {}
        close = (payload.get("projected_close") or {}).get("price", sequence.get("final_close"))
        detail = ""
        if first and second:
            include_date = horizon in ("1w", "1M")
            first_time = first.get("time_pkt") or fmt_time(int(first["t_ms"]), include_date)
            second_time = second.get("time_pkt") or fmt_time(int(second["t_ms"]), include_date)
            detail = (f" First hit ${float(first['price']):,.0f} at {first_time} -> then "
                      f"${float(second['price']):,.0f} at {second_time} -> close ~${float(close):,.0f}.")
        zones = payload.get("trade_zones") or {}
        short, long = zones.get("short_zone") or {}, zones.get("long_zone") or {}
        if short and long:
            detail += (f" Short zone ${float(short['low']):,.0f}-${float(short['high']):,.0f}; "
                       f"Long zone ${float(long['low']):,.0f}-${float(long['high']):,.0f}.")
        return detail

    def outlook(sim: dict) -> str:
        hi = (sim.get("projected_high") or {}).get("price")
        lo = (sim.get("projected_low") or {}).get("price")
        inv = sim.get("invalidation") or {}
        inv_text = " / ".join(f"{side} ${float(v):,.0f}" for side, v in inv.items()) if inv else ""
        direction = structure(sim)
        tier = sim.get("volatility_tier") or sim.get("plain_volatility") or "Moderate"
        schedule = sim.get("volatility_schedule") or {}
        prime = (schedule.get("prime_window") or {}).get("text")
        bits = [f"{direction}.",
                f"High ${float(hi):,.0f}" if hi is not None else "",
                f"Low ${float(lo):,.0f}" if lo is not None else "",
                f"Volatility: {tier}" if tier else "",
                f"Prime hour: {prime}" if prime else ""]
        return (" · ".join(x for x in bits if x) + (f" · Limits: {inv_text}" if inv_text else "")
                + path_and_zones(sim))

    events: list[Event] = []
    for horizon in ("4h", "1d", "1w", "1M"):
        sim = qf_horizons.build_horizon(horizon, m, now_ms,
                                        daily_plan=daily_plan if horizon == "1d" else None)
        if not sim.get("available"):
            continue
        if horizon == "4h":
            open_ms = qf_horizons.candle_open_ms("4h", now_ms)
            close_ms = open_ms + 4 * HOUR_MS
            if in_window(open_ms):
                schedule = sim.get("volatility_schedule") or {}
                prime = (schedule.get("prime_window") or {}).get("text")
                tier = sim.get("volatility_tier") or "Moderate"
                headline = f"4-HOUR OUTLOOK · {outlook(sim)}"
                if prime:
                    headline += f"\nPrime hour: {prime}"
                key = f"qf-horizon:4h:{open_ms}:open"
                events.append(Event("qf_horizon_4h", key, headline, sim["origin"]))
            if in_window(close_ms - 10 * 60_000):
                key = f"qf-horizon:4h:{open_ms}:closed"
                events.append(Event("qf_horizon_4h_review",
                                    key, f"4-HOUR REVIEW · BTC check at {fmt_time(close_ms)}", m.spot.last))

        elif horizon == "1d":
            day_start = now_ms - now_ms % qf.DAY_MS
            if in_window(day_start):
                key = f"qf-horizon:1d:{day_start}:open"
                events.append(Event("qf_horizon_1d", key,
                                    f"1-DAY OUTLOOK · {outlook(sim)}", sim["origin"]))
            if in_window(day_start + qf.DAY_MS - 5 * 60_000):
                key = f"qf-horizon:1d:{day_start}:review"
                events.append(Event("qf_horizon_1d_review", key,
                                    f"1-DAY REVIEW · End of day at {fmt_time(day_start + qf.DAY_MS)}",
                                    m.spot.last))

        elif horizon == "1w":
            epoch_monday = 4 * qf.DAY_MS
            monday = now_ms - (now_ms - epoch_monday) % (7 * qf.DAY_MS)
            sunday = monday + 7 * qf.DAY_MS - 5 * 60_000
            if in_window(monday + 5 * 60_000):
                schedule = sim.get("volatility_schedule") or {}
                lines = "; ".join(schedule.get("plain") or [])
                key = f"qf-horizon:1w:{monday}:open"
                events.append(Event("qf_horizon_1w", key,
                                    f"1-WEEK OUTLOOK · {outlook(sim)}\n{lines}", sim["origin"]))
            if in_window(sunday):
                key = f"qf-horizon:1w:{monday}:review"
                events.append(Event("qf_horizon_1w_review", key,
                                    f"1-WEEK REVIEW · Week closes at {fmt_time(sunday, True)}", m.spot.last))

        elif horizon == "1M":
            d = datetime.fromtimestamp(now_ms / 1000, timezone.utc)
            month_open = int(datetime(d.year, d.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
            if d.month == 12:
                next_month = datetime(d.year + 1, 1, 1, tzinfo=timezone.utc)
            else:
                next_month = datetime(d.year, d.month + 1, 1, tzinfo=timezone.utc)
            month_last = int(next_month.timestamp() * 1000) - 5 * 60_000
            if in_window(month_open + 10 * 60_000):
                schedule = sim.get("volatility_schedule") or {}
                lines = "; ".join(schedule.get("plain") or [])
                guard = sim.get("sigma3_up"), sim.get("sigma3_dn")
                guard_text = (f" ±3σ guardrails: ${float(guard[1]):,.0f}–${float(guard[0]):,.0f}"
                              if guard[0] is not None and guard[1] is not None else "")
                key = f"qf-horizon:1M:{month_open}:open"
                events.append(Event("qf_horizon_1M", key,
                                    f"1-MONTH OUTLOOK · {outlook(sim)}\n{lines}{guard_text}", sim["origin"]))
            if in_window(month_last):
                key = f"qf-horizon:1M:{month_open}:review"
                events.append(Event("qf_horizon_1M_review", key,
                                    f"1-MONTH REVIEW · Month closes at {fmt_time(month_last, True)}", m.spot.last))
    return events


def scheduled_horizon_events(store, m, now_ms: int, daily_plan: dict | None = None) -> list[Event]:
    """Emit only horizon-open, invalidation, and horizon-close messages."""
    from core import qf_horizons, qf_selfaudit
    from datetime import datetime, timezone

    if datetime.fromtimestamp(now_ms / 1000, timezone.utc).year < 2000:
        return []

    def in_window(target: int) -> bool:
        return target <= now_ms < target + 10 * 60_000

    def fmt_time(ms: int, include_date: bool = False) -> str:
        pkt = datetime.fromtimestamp(ms / 1000 + 5 * 3600, timezone.utc)
        return f"{pkt:%a %d · %H:%M} PKT" if include_date else f"{pkt:%H:%M} PKT"

    def price(value) -> str:
        return f"${float(value):,.0f}" if value is not None else "—"

    def direction(payload: dict) -> str:
        structure = str(payload.get("market_structure") or "")
        if structure.startswith("CHOPPY"):
            return "Choppy / range-bound"
        value = str(payload.get("directional_regime") or payload.get("regime") or "neutral").lower()
        return f"Trending {value}" if value in ("bullish", "bearish") else "Choppy / range-bound"

    def outlook(horizon: str, payload: dict) -> str:
        hi = (payload.get("projected_high") or {}).get("price")
        lo = (payload.get("projected_low") or {}).get("price")
        inv = payload.get("invalidation") or {}
        inv_text = " / ".join(f"{side} {price(value)}" for side, value in inv.items()) or "—"
        tier = payload.get("volatility_tier") or payload.get("plain_volatility") or "Moderate"
        prime_window = (payload.get("volatility_schedule") or {}).get("prime_window") or {}
        prime = (fmt_time(int(prime_window["ms"])) if prime_window.get("ms") is not None
                 else str(prime_window.get("text") or "").split(" UTC (", 1)[0])
        prime_text = f" · Prime: {prime}" if prime else ""
        sequence = payload.get("path_sequence") or {}
        first, second = sequence.get("first_target") or {}, sequence.get("second_target") or {}
        path_text = ""
        if first and second:
            include_date = horizon in ("1w", "1M")
            first_time = first.get("time_pkt") or fmt_time(int(first["t_ms"]), include_date)
            second_time = second.get("time_pkt") or fmt_time(int(second["t_ms"]), include_date)
            close = (payload.get("projected_close") or {}).get("price", sequence.get("final_close"))
            path_text = (f" · First hit {price(first.get('price'))} at {first_time} -> then "
                         f"{price(second.get('price'))} at {second_time} -> close ~{price(close)}")
        zones = payload.get("trade_zones") or {}
        short, long = zones.get("short_zone") or {}, zones.get("long_zone") or {}
        zone_text = ""
        if short and long:
            zone_text = (f" · Short ${float(short['low']):,.0f}-${float(short['high']):,.0f} · "
                         f"Long ${float(long['low']):,.0f}-${float(long['high']):,.0f}")
        directive = payload.get("three_line_directive") or qf_horizons.three_line_directive(payload)
        return (f"{horizon} outlook · {direction(payload)} · High {price(hi)} · Low {price(lo)} · "
            f"Invalidation {inv_text} · Volatility: {tier}{prime_text}{path_text}{zone_text}\n"
            "3-Line Plain-English Directive:\n"
                + "\n".join(directive))

    events: list[Event] = []
    for horizon in ("4h", "1d", "1w", "1M"):
        row, invalidated = qf_selfaudit.monitor_horizon_plan(
            store, m, horizon, now_ms, daily_plan if horizon == "1d" else None)
        if row is None:
            continue
        sim = row.get("payload") or {}
        open_ms = int(row["window_open_ms"])
        close_ms = int(row["window_close_ms"])
        tier = sim.get("volatility_tier") or "Moderate"
        if invalidated == "INVALIDATED":
            key = f"qf-horizon:{horizon}:{open_ms}:invalidated:{row.get('version', 0)}"
            headline = (f"{horizon} invalidated · Safety level crossed · Updated direction: "
                        f"{direction(sim)} · Updated plan: {outlook(horizon, sim)}")
            events.append(Event(f"qf_horizon_{horizon}_invalidated", key, headline, m.spot.last))

        if horizon == "4h" and in_window(open_ms):
            events.append(Event("qf_horizon_4h", f"qf-horizon:4h:{open_ms}:open",
                                outlook("4h", sim), sim.get("origin")))
        elif horizon == "1d" and in_window(open_ms):
            events.append(Event("qf_horizon_1d", f"qf-horizon:1d:{open_ms}:open",
                                outlook("1d", sim), sim.get("origin")))
        elif horizon == "1w" and in_window(open_ms + 5 * 60_000):
            schedule = "; ".join(item.get("text", "") for item in
                                 (sim.get("volatility_schedule") or {}).get("schedule") or [])
            events.append(Event("qf_horizon_1w", f"qf-horizon:1w:{open_ms}:open",
                                f"{outlook('1w', sim)}\n{schedule}", sim.get("origin")))
        elif horizon == "1M" and in_window(open_ms + 10 * 60_000):
            schedule = "; ".join(item.get("text", "") for item in
                                 (sim.get("volatility_schedule") or {}).get("schedule") or [])
            guard = f" · Cascade guardrails {price(sim.get('sigma3_dn'))}–{price(sim.get('sigma3_up'))}"
            events.append(Event("qf_horizon_1M", f"qf-horizon:1M:{open_ms}:open",
                                f"{outlook('1M', sim)}\n{schedule}{guard}", sim.get("origin")))

        review_row = row
        review_open = open_ms
        close_alert_at = close_ms - 5 * 60_000
        if horizon == "4h":
            close_alert_at = open_ms
            if store is not None:
                previous = store.qf_horizon_plan("4h", open_ms - 4 * HOUR_MS)
                if previous is not None:
                    review_row = previous
                    review_open = int(previous["window_open_ms"])
                else:
                    close_alert_at = -1
            else:
                close_alert_at = -1
        if close_alert_at >= 0 and in_window(close_alert_at):
            review_sim = review_row.get("payload") or {}
            close_price = getattr(getattr(m, "spot", None), "last", None)
            headline = (f"{horizon} review · Close {price(close_price)} at "
                        f"{fmt_time(close_alert_at, horizon in ('1w', '1M'))}\n"
                        f"Forecast: {outlook(horizon, review_sim)}")
            events.append(Event(f"qf_horizon_{horizon}_review",
                                f"qf-horizon:{horizon}:{review_open}:close", headline, close_price))
    return events

def live_record(store, n: int = 10) -> dict:
    """The morning plans' live record over the last n scored days."""
    rows = [r for r in store.qf_plans(limit=200) if r["version"] == 0 and r.get("outcome")]
    return qf.record([r["outcome"] for r in rows[:n]])


def _velocity_context(store, m, now_ms: int, plan: dict) -> dict | None:
    """Use the same top-down horizon bundle for the AI write-up as the visible QF directive."""
    from core import qf_horizons

    existing = {}
    for horizon in ("1M", "1w", "1d", "4h"):
        window_open, _ = qf_horizons.window_bounds(horizon, now_ms)
        row = store.qf_horizon_plan(horizon, window_open)
        if row is not None:
            existing[horizon] = row.get("payload") or {}
    return qf_horizons.build_horizon_bundle(
        m, now_ms, daily_plan=plan, existing_horizons=existing, store=store).get("1d")


def _write_up(plan: dict, store, horizon_sim: dict | None = None) -> None:
    """Step 5: the AI's plain-English plan, checked against the numbers; kept on the plan when it passes,
    the reason kept when it does not (the code's own text is used then)."""
    from core import qf_writeup
    try:
        if horizon_sim is not None and not plan.get("quantitative"):
            plan["quantitative"] = horizon_sim
        w = qf_writeup.write(plan, live_record(store))
    except Exception as e:  # noqa: BLE001 - the plan goes out with the code's text
        w = {"rejected": f"{type(e).__name__}: {e}"}
    if w is not None:
        plan["writeup"] = w


def _publish(store, plan: dict) -> bool:
    """Write the plan's row, then - only as the process that won the row - ask for its write-up and keep
    it on the row. False when another process had already written this version."""
    pid = store.put_qf_plan(plan)
    if not pid:
        return False
    _write_up(plan, store, plan.get("quantitative"))
    if plan.get("writeup"):
        store.set_qf_payload(pid, plan)
    return True


def _replacement(store, plans: list[dict], prev: dict, hit: dict, h1, price: float, now_ms: int,
                 flow: dict, gamma: dict | None, pre: dict, m=None) -> dict | None:
    """The plan that follows an invalidated one: a fresh forecast, or the locked rest of the day once
    LOCK_AFTER_INVALIDATIONS plans have failed. None when it could not be built or was built elsewhere."""
    day, end = prev["day_ms"], prev["end_ms"]
    failed = sum(1 for r in plans if r["status"] == "invalidated")
    version = max(r["version"] for r in plans) + 1
    if failed >= qf.LOCK_AFTER_INVALIDATIONS:
        h_since = h1[h1["timestamp"].astype("int64") >= day]
        new = qf.locked_plan(now_ms, end, float(price), version,
                             float(h_since["high"].max()) if len(h_since) else None,
                             float(h_since["low"].min()) if len(h_since) else None)
    else:
        new = qf.build_plan(h1, now_ms, end, float(price), version=version, flow=flow.get("1h"), gamma=gamma,
                            **qf_preflight.plan_kwargs(pre))
        if not new.get("available"):
            return None
        new["backtest"] = prev.get("backtest")
        new["preflight"] = pre
    new["replaces"] = {"version": prev["version"], "invalidation": hit}
    if m is not None and new.get("regime") != "locked":
        new["quantitative"] = _velocity_context(store, m, now_ms, new)
    return new if _publish(store, new) else None


def run(store, m, now_ms: int, gamma: dict | None = None, weekly=None, weekly_gamma: dict | None = None) -> list[Event]:
    """Make today's plan if there is none, replace it when invalidated, audit it, score what has ended.
    Returns the alert events this pass found; the caller logs them in the ledger, which keeps them once.
    `weekly` (the Weekly desk's analysis) writes the Sticky Monday Master Plan on the week's first pass."""
    frames = m.spot.frames or {}
    h1 = frames.get("1h")
    price = m.spot.last
    if h1 is None or h1.empty or not price:
        return []
    if weekly is not None:
        from core import qf_weekly
        try:
            qf_weekly.ensure(store, weekly, weekly_gamma, now_ms, float(price))
        except Exception as e:  # noqa: BLE001 - the week's note must not stop the day's plan
            log.warning("quant forecast: weekly plan not written: %s", e)
    flow = m.taker_flow.frames if getattr(m.taker_flow, "available", False) else {}
    day = qf.day_start(now_ms)
    end = day + qf.DAY_MS
    events: list[Event] = []

    for row in store.qf_due(now_ms):
        outcome = qf.score_plan(row["payload"], h1, row.get("closed_ms"))
        if outcome is not None:
            store.score_qf_plan(row["id"], outcome, now_ms)

    plans = store.qf_plans(day)
    pre = qf_preflight.preflight(store, m, now_ms, end)     # Trap Head and Economic Data, before any plan is built
    if not plans:
        plan = qf.build_plan(h1, now_ms, end, float(price), version=0, flow=flow.get("1h"), gamma=gamma,
                             **qf_preflight.plan_kwargs(pre))
        if not plan.get("available"):
            return events
        plan["backtest"] = qf.backtest(h1, now_ms)
        plan["preflight"] = pre
        plan["quantitative"] = _velocity_context(store, m, now_ms, plan)
        if _publish(store, plan):
            events.append(Event("qf_plan", _key(plan, "plan"), plan_headline(plan, live_record(store)), plan["origin"]))
        plans = store.qf_plans(day)

    active = next((r for r in reversed(plans) if r["status"] == "active"), None)
    if active is None:
        # the day's last plan was closed and nothing followed it (a crash between the two steps, or the
        # replacement could not be built then): build it now, and send the invalidation with it
        last = plans[-1] if plans else None
        if last and last["status"] == "invalidated" and now_ms < end:
            try:
                hit = json.loads(last.get("closed_reason") or "")
            except ValueError:
                hit = {"basis": "4-hour close", "close": last["payload"]["origin"], "side": "beyond",
                       "level": 0.0, "close_ms": last.get("closed_ms") or now_ms}
            new = _replacement(store, plans, last["payload"], hit, h1, float(price), now_ms,
                                flow, gamma, pre, m)
            if new is not None:
                events.append(Event("qf_invalid", _key(last["payload"], "invalidated"),
                                    invalidated_headline(last["payload"], hit, new), hit.get("close")))
        return events
    plan = active["payload"]
    a = audit(plan, frames, flow.get("15m"), now_ms)
    hit = a["invalidation"]
    if hit is None:
        if qf.magnitude_scale(plan, h1, flow.get("1h"), now_ms):
            store.set_qf_payload(active["id"], plan)      # the target widened once; the chart's badge follows
        return events + audit_events(plan, a, now_ms, float(price))
    if not store.close_qf_plan(active["id"], "invalidated", json.dumps(hit), now_ms):
        return events                               # another process replaced it first, and sent the alert
    plans = store.qf_plans(day)
    new = _replacement(store, plans, plan, hit, h1, float(price), now_ms, flow, gamma, pre)
    events.append(Event("qf_invalid", _key(plan, "invalidated"), invalidated_headline(plan, hit, new), hit["close"]))
    return events
