# Trap Intelligence — BTC market-surveillance terminal

Streamlit dashboard with TradingView-style charts. Three layers:

1. **Deterministic analysis** per desk chart (Live 1h, Intraday 4h, Weekly 1D, Monthly 1W): EMA
   21/50/100/200, RSI with divergence detection (confirmed and forming), swing support/resistance,
   trendlines, Fibonacci time zones and retracements, chart patterns, volatility regime and expected
   range, squeeze risk, an anchored direction call with invalidation, plus Smart Money Concepts and
   liquidity protocols (below) and an active-trade stress-test.
2. **A war room per category** — eleven agents scoring a 100-point checklist, a trap audit, and a
   summary pinned to that category's candle.
3. **The 15-agent Director report** (`Run Analysis`) — ten specialists, a volatility agent, two desks,
   an accuracy agent and the Director.

Nothing on the page is invented. Every feed carries an availability flag, missing values render as `—`,
and every score can be recomputed from the probabilities and the weights in the code.

The chart canvas stays focused on candles, EMAs, nearby structural/options levels, and a hollow median
forecast with a faint 68% envelope. Fibonacci/time markers and pattern/trendline labels remain analysis
inputs but are not drawn over the candles. A four-value wall/flip/path snapshot sits below the chart;
forecast details and track records are collapsed by default.

## Run

    python -m venv .venv
    .venv/Scripts/pip install -r requirements-dev.txt
    .venv/Scripts/python -m pytest          # full suite, no network
    .venv/Scripts/python -m streamlit run app.py

Offline UI check without network: `TI_OFFLINE_FIXTURES=1 .venv/Scripts/python -m streamlit run app.py`
(serves the recorded fixtures under `tests/fixtures`; sources are labelled "fixture").

## Papu

Papu is a standalone Chief Quantitative Analyst. The minimalist screen shows one 24-hour market behavior
outlook anchored by the Quant Forecast 1d path, framed by weekly structure and 4-hour intraday timing,
plus a single YouTube/audio drop-zone; its local memory database is
`papu_memory/papu.sqlite` (ignored by Git). Papu reads Quant Forecast through read-only interfaces and
never shares the dashboard's storage adapter. Configure `PAPU_TURSO_DATABASE_URL` and
`PAPU_TURSO_AUTH_TOKEN` for a dedicated Papu database; otherwise the regular `TURSO_*` credentials
are used with Papu-only namespaced tables, or Papu falls back to its local SQLite file.

The scheduled `scripts/papu_runner.py` cycle studies at most one curated quantitative topic every
18 hours, searching YouTube and reading available captions. The curriculum is limited to GARCH
volatility regimes, BTC liquidation cascades, dealer gamma walls, liquidity sweeps/V-recoveries, and
macro event compression. Only falsifiable rules are retained; study cards are removed after at least
five live-window grades if their success score is below 40%. Install dependencies from `requirements.txt`
for caption fetching and audio transcription. Audio transcription and Gemini rule extraction use
`PAPU_GEMINI_API_KEY` (preferred) or `GEMINI_API_KEY`; without a key, YouTube captions can still be
screened for explicit if/then/invalidation statements, while audio receives a clear unavailable-key
message and is not retained. Deterministic market scripts and grading do not require an API key.

Discord sends the introduction once, then only notifies on new weekly/1–2 day scripts, invalidations,
or completed window grades. Set `PAPU_DISCORD_WEBHOOK_URL` (or the existing `DISCORD_WEBHOOK_URL`).

## Data (keyless public APIs)

Kraken spot OHLCV (Gemini exchange fallback) · USD-M futures for funding, open interest, long/short and
taker flow, tried in order **Binance → Bybit → Gate.io**, then thinner fallbacks (CoinLobster relay +
Hyperliquid composite, Kraken Futures, and finally values derived from our own stored samples) ·
Hyperliquid funding and OI · CoinLobster 24h liquidations, $100K+ whale trades and unusual-flow radar ·
Deribit options for max pain, put/call and IV skew, with a live OKX options fallback (source and primary-feed
failure shown in feed status) · DefiLlama stablecoin supply · alternative.me Fear &
Greed · Forex Factory weekly economic calendar (high-impact USD prints with forecast/previous; drives the
macro-window trigger) · CoinDesk and Cointelegraph RSS plus the cryptocurrency.cv aggregator for headlines · goldprice.dev for XAU/USD spot
(gold only; silver and copper are plan-gated) · Polymarket odds via voxodds.com, with an execution-quality
band per market · FRED for the dollar index, 10Y and 2Y yields · CFTC Commitments of Traders for
CME Bitcoin futures (Weekly and Monthly tabs only).

Binance and Bybit geo-block US egress, and Streamlit Cloud is US-hosted, which is why Gate.io sits in the
chain — the live site sources futures from it. Whichever provider answered is labelled in the sidebar.

## The war room (eleven agents per category)

Each category tab has a **Run … war room** button. Five bullish and five bearish domain agents score the
same market state against a 100-point checklist, and the Head of the War Room consults a trap agent
before publishing:

| Agent | Domain | Points |
| --- | --- | --- |
| 1 | Quant & Statistics | 20 |
| 2 | Auction Market & Volume Profile | 20 |
| 3 | Order Flow & Delta | 20 |
| 4 | ICT & Liquidity | 20 |
| 5 | On-Chain & Derivatives | 20 |

Twenty-two weighted items make up those 100 points (`core/agents/rubric.py`), each phrased once for the
bullish case and once for the bearish one. Macro and news are a global engine rather than a desk
sub-agent, following the enhanced spec. `RUBRIC_VERSION` records which checklist scored each window, so
the accuracy report never cites an old score as evidence about an item that did not exist yet.

An expander on each tab shows the **Institutional Quantitative Matrix**: every reading each sub-agent
was given, built from the same state dictionary the judges receive (`core/agents/deck.py`), so the
screen cannot disagree with the scorecard. A missing feed shows a dash, never a number. **The model only answers "does this condition hold" and
returns a probability; the weights and all arithmetic stay in code**, so a team score is auditable item by
item and a weight can change without re-running any inference.

The head's policy, also in code (`core/agents/live_recon.py`):

- a direction needs a **10-point margin** between the teams, otherwise no side is called;
- the trap agent is consulted when **both teams clear 60** or neither leads by ten;
- a trap probability of **0.60 or more overrides** the direction (`BULL TRAP RISK`);
- a team that failed to answer scores zero and the notes say it was a failure, not a reading of zero.

Each category reads its own timeframes, judges over its own horizon and pins to its own candle:

| Desk | Reads | Chart and forecast | Anchored to |
| --- | --- | --- | --- |
| Live Recon | 15m / 1h / 4h | 1h, 4 candles = the next 4h | UTC 4h candle |
| Intraday | 1h / 4h / 1D | 4h, 6 candles = the next 24h | UTC day |
| Weekly | 4h / 1D / 1W | 1D, 7 candles = the next 7 days | week opening Monday 00:00 UTC |
| Monthly | 1D / 1W / 1M | 1W, 4 candles = the next month | calendar month |

Each desk charts its middle timeframe and is pinned to its top one, the master framework's layout: the
forecast spans exactly the candle the summary is anchored to. A timeframe a war room reads that no desk
charts (Live's 15m, Monthly's 1M) gets its own brief, so every timeframe the judges are asked about has
evidence behind it. No free spot venue serves monthly candles, so 1M is built from daily candles by
calendar month (and 2W from Monday-aligned weekly pairs) in `core/data/spot.py`; with Kraken's 720 daily
candles that is about two years of months. Monthly no longer reads the same charts as Weekly. Profiles and the window maths live in `core/agents/recon_profiles.py`; the Unix epoch
fell on a Thursday, so weeks are offset to Monday and months are calendar months of any length.

### Judgments: TypeSafe (Jev), with Gemini as fallback

`core/agents/judge.py` sends all eighteen questions for one side as a single batched request to TypeSafe
System One (`jev-latest`), which returns a calibrated probability per question — that batching is what
makes an eighteen-item checklist affordable, at three requests per war-room run rather than eleven. A
`Choice` judgment backs the trap audit. Without `TYPESAFE_API_KEY` the same questions run through Gemini
JSON mode instead, so the rubric works either way; the scorecard names the provider that answered. A
failure returns an empty result rather than raising, so a dead provider degrades the report instead of
killing the run.

## The anchored summary and interim side notes

The summary is pinned to the category's candle and **stays immutable for that window** — a re-run
mid-candle never reloads or replaces it. Insert-once is enforced in SQLite, not in the caller, so no code
path can overwrite the context being traded from.

Interim re-runs are **append-only side notes** when something substantial changed: the bias flipped, a new
trap call at or above 0.60, a 15-point swing that does not flip the bias, a high-impact release landing
inside the candle, or a scan that ran degraded. Each note carries a dedup key, so an interim scan that
keeps seeing the same flip announces it once (`core/live_anchor.py`).

## Volatility matrix

`core/indicators/volatility.py` computes, per timeframe: realized volatility annualised from that
timeframe's own returns (365 days, since crypto never closes), implied volatility taken from the Deribit
options feed or shown as a dash, ATR with its percentile regime, the ±1/2/3σ channels, and the **Hurst
exponent** with a plain-English memory label.

Hurst is estimated from how return variance scales with aggregation, using overlapping windows because
that measurably cut the estimator's spread by about a third against disjoint blocks. A random walk
measures 0.50 give or take 0.03 on the history we hold, so the neutral band is two standard deviations
wide: above 0.56 trends persist, below 0.44 moves mean-revert, and inside that band the reading claims
nothing. Tests hold it to series whose behaviour is known by construction.

## Forecast envelope (spec: "Forecast: 1h candles / 4h horizon")

His architecture tree gives every desk a forecast timeframe and horizon, and his sketch draws them as
"Futuristic Projected Candles (Dotted Outlines)". Each desk now draws them on its own chart timeframe
over its own horizon.

**They are not predicted candles, and nothing here forecasts a candle's shape.** Each bar is the
volatility envelope drawn *as* a bar: the body spans half a sigma either side of the drift path, the
wicks span a full sigma, and sigma widens as the square root of the bars ahead - the random-walk scaling
the Hurst reading measures departures from. The drift is the direction engine's own confidence, capped at
the body width, so **even total confidence leaves the opposite side of the envelope open**: an envelope
that cannot go against the call is an advert, not a forecast. Every bar opens where the last one closed,
and with no measured sigma nothing is drawn at all.

They are rendered hollow, outlined in the accent colour and never in the live candle colours, and the
legend entry carries a tooltip saying what they are - a filled bar in the up/down colours would read as a
real candle, which is the one thing these must never do. A long horizon is compressed into at most 24
bars rather than truncated, so the far edge still shows the full horizon sigma.

Drawn with the existing TradingView lightweight-charts engine. His sketch is Plotly; adding it back would
have put two charting stacks and two visual languages on one page, and this engine draws the series fine.

## Closed-horizon logbook

The `1h`, `4h`, `1d`, `1w` and `1M` forecasts are graded once their window closes, using 15m, 1h, 4h
and daily candles respectively. Scenario changes require a confirmed candle close; wick touches are
recorded as warnings without changing the active scenario. The audit checks direction, the projected
high and low (0.5% tolerance), close and exact-target error (0.5%), target sequence, invalidation and
realized volatility tier. Each stored result keeps the window identity, original exact target and
projections, realized high/low/close, verdict (`MET`, `MISSED` or `INVALIDATED`) and root cause
alongside the detailed scorecard.

Closed-window learning is per horizon and only affects later projections: sigma is bounded to 0.85–1.15,
drift bias to −0.15–+0.15 and velocity elasticity to 0.85–1.15 (neutral default 1.0). Legacy stored
values are clamped when read or updated. Grading updates status and outcome separately; it does not
rewrite the locked forecast payload. Any replacement anchor is recorded as a separate version.
The daily decision card is saved and graded against the completed hourly candles; its bounded confluence
weights are informed by prior graded calls. Counter-trend Scenario B levels are displayed with a cap
from locked weekly/monthly structure or a dealer wall and do not alter the higher-timeframe plan.

## SMC and liquidity protocols

The rubric asks about structure and order flow, so both are computed from candles rather than left to a
model to eyeball, and shown on every category tab beside the agents' scores.

`core/indicators/smc.py` — swing structure; break of structure versus change of character (the
distinction is the prior bias, tracked while walking the series); fair value gaps with fill state; order
blocks taken from the last opposite candle before a break, with mitigation state; premium/discount against
the dealing range. Thin data returns "unclear", never a guess.

`core/indicators/liquidity.py` — pools of equal highs and lows, distinguishing a **sweep** (wicks through,
closes back inside) from a **break** (closes beyond), because they are opposite conclusions; cumulative
delta; volume profile point of control and value area; open interest change per timeframe window.

Two honesty rules worth knowing:

- **Delta is real taker volume.** Gate.io's BTC_USDT perpetual publishes, per period, the volume of market
  buys and market sells (`/futures/usdt/contract_stats`, keyless, from US servers - Binance has the same
  split but refuses US addresses). Their difference is the taker delta and its running sum the CVD, read
  against price with its velocity (average per bar over the last five) and acceleration. Contract sizes
  are converted with the contract's own `quanto_multiplier`; 1W and 1M are summed from the days. Where
  there is not enough taker history for a timeframe (today, 1M), the reading falls back to the candle
  close-position proxy and says so in the agent state and on screen. A "Taker delta 24h" KPI sits on
  every desk.
- **An open-interest window reports nothing unless a stored sample brackets it.** A reading from the wrong
  window is not an approximation of the right one.

## Preemptive compression and liquidation gravity

`core/gravity_engine.py` combines a tight-range/ATR squeeze with available open-interest buildup,
funding skew, tested-book absorption loss, nearby liquidation clusters and unfilled fair-value gaps. It
reports a directional pull estimate and an explicitly heuristic structural-failure probability; that
probability is not a calibrated win rate. Missing or stale feeds remain unavailable and cannot count as
zero-valued evidence.

A DEFCON-1 preemptive override is emitted only when measured compression, leverage or absorption stress,
a directional cue and the probability threshold all agree. It may surface before a candle-close break
confirmation; otherwise the ordinary confluence gate still requires three distinct aligned families.
Book absorption is used only from a fresh recorded report. The regular summary and dispatch remain
one-sided, show UTC with PKT (UTC+5), and distinguish the $1,000-$3,000+ Intraday/Swing BTC-price-move
context from the level-defined Long/Monthly context. This changes neither UTC candle anchoring nor
SQLite insert-once/deduplication and accuracy scoring.

## TRAP Intelligence (its own tab)

The watchdog for engineered moves: fakeouts, swing failures and stop runs. Candidates are found in code
and only then judged, so a trap is never asserted without the evidence that produced it and every level
on a card comes from the data.

**Two triggers, from the spec.** Liquidity taken and immediately reclaimed (the swing failure), or price
holding beyond the value-area edge while cumulative delta drains the other way. A trigger needs at least
one *independent* supporting factor from funding, open interest, the 2-sigma channel, premium/discount or
counter-trend structure — a factor that merely restates the reading which fired the trigger is not a
second signal.

**Three gates keep a candidate live**, each set from measurements over the fixture candles rather than by
taste:

- **The reclaim must have happened.** A fake break up is only a fake once price is back below the high it
  took; while price is still above it, the break is in progress.
- **The raid must be recent** — within `MAX_SWEEP_BARS` (5). Unbounded, this carded raids up to 189 bars
  old while still calling them "immediately reclaimed".
- **The candidate must not already be settled** by the price that found it, checked with the same
  `resolved_by()` the settle pass uses, so detection and settlement cannot disagree. Without these gates
  35% of declared traps were resolved seconds later, most recorded as "the break was real after all"
  against a trap declared at that very price.

The invalidation sits half an ATR beyond the raid (a quarter ATR is a hair trigger — ordinary noise would
resolve a live trap within minutes), and the payoff target is the point of control, pushed out when that
sits nearer than the invalidation so a card never advertises a trade that risks more than it makes.

**Ten sub-agents, then the Head, then the desk.** The strongest candidate goes to five domain questions in
one batched request, judged by the side whose case the trap would prove — the bearish specialists hunt
bull traps and the bullish ones hunt bear traps — out of 100. The Head then makes one categorical call:
engineered trap, authentic break, or unclear. Before anything is declared the affected desk is asked, in
code, whether this is a real higher-timeframe break: **structure in the direction of the move together
with acceptance beyond value** vetoes the declaration and the trap stays a watch. Open interest building
is context only, never a veto — a crowded move is exactly what a trap looks like.

A trap is declared when the sub-agents score 60 or more, the Head calls it engineered, and the desk does
not read an authentic break.

**A trap is a market event, not a desk's opinion of one.** Each timeframe is scanned once, by the first
desk that reads it — 15m/1h/4h by Live Recon, 1d by Intraday, 1w by Weekly, 1M by Monthly — and a trap then
appears on every desk that reads its timeframe. Scanning per desk instead judged the same
shape twice and anchored two rows for one raid. Identity is side, timeframe and level, matched within a
quarter ATR rather than to the cent, because a recomputed value-area edge drifts by dollars between
refreshes.

**Cost:** a full sweep is at most six requests — three desks own timeframes, two requests each. The scan
itself is free arithmetic.

**Anchored until price settles it.** Invalidated when the break proves real, played out when price returns
inside value; settlement happens once, so a refresh cannot double-report, and nothing expires on a clock.
Declared traps warn on every affected desk and append a side note to its anchored summary.

## Active Trade desk (spec sections 3 and 4)

Enter a position and it is evaluated, pinned and tracked until you kill it. Everything the card asserts is
either measured in code or judged by an agent that was shown the evidence; nothing on it is a number a
model was simply asked to produce.

**The deterministic half** (`core/trades.py`) runs first, so a card still carries usable levels when the
model is unreachable:

- **Stop verification.** A stop is judged by what sits between it and price, not by its distance. Resting
  liquidity is swept before a level gives way, so a stop nearer than the pool below a long is one that
  gets hunted on the way to a move that then works. When the given stop is unsafe — hunted, inside a
  single bar's range, or on the wrong side of entry — the engine proposes one beyond the protective
  structure and the cluster of levels around it, and the card shows both.
- **Timed take-profits.** The price comes from the volatility bands, the time from the Fibonacci time
  zones. A band behind the entry is not a target, so it falls back to a multiple of range and says so; a
  Fibonacci window already past is not a date, so it falls back to the k-th candle close. Every target
  carries its reward in R, and a first target nearer than the stop is called out.
- **The pullback guardrail**, measured rather than assumed: the distribution of adverse excursions over
  the lookback, stated in plain English so an ordinary retracement is not mistaken for a broken thesis.
- **The monitoring schedule**: the exact candle closes to look at, in UTC.

**The agents** (`core/agents/trade_desk.py`): five bullish and five bearish sub-agents across the same
five domains. Each domain asks the same question of two opposed directions — "favours upside" and
"favours downside" — the way the war-room rubric mirrors "point UP" and "point DOWN". Because
`judge.score` picks the phrasing by side, that gives the for-and-against symmetry on both sides of the
market: a long's supporting case is the upside one, a short's is the downside one. The score is the
difference between them, so a position whose opposite is equally well supported reads 50 — which is also
the condition a trap is built in, and the card says so. The Head then calls it take, wait or stand aside.

The stop is deliberately absent from the question text, because it is side-specific and would break the
mirror; the judge gets it in the state payload alongside the targets.

**Both handshakes are deterministic.** The four category heads are consulted from the verdicts they have
already published rather than by asking a model again, which would cost more and could contradict what is
on screen; a desk whose anchored candle has closed is silent rather than counted, and a `BULL TRAP RISK`
verdict does not count as support for a long. The TRAP head is consulted against the anchored ledger:
whether a live trap sits on the entry, the stop or any target, within half an ATR.

**The probability is a confluence estimate, clamped to 15–85%, and labelled as such on the card.** Nothing
in this system counts how often a setup like this has worked, so a number at the extremes would be a lie
about what is known.

**Cost:** two batched requests plus one Head call per judgement.

**The card is pinned in the database**, not in session state, so it survives navigation, a refresh and a
redeploy. The plan is written once at open: `Refresh` updates the live block only — current price, PnL in
percent and in R, which targets have been reached — and cannot rewrite the thesis. `Re-judge` runs the
desk again and opens a new card rather than editing the old one. `KILL` unpins it and stops its alerts.
Several positions are tracked at once, each in its own card.

## Alerts

`core/alerts.py` detects what has happened to a pinned trade — a target reached, the stop reached, a trap
developing on its levels, a monitoring checkpoint passing — and pushes it. Every event carries a dedup key
behind a unique index, which is what makes an alert fire once rather than on every 30-second auto-refresh,
and nothing is marked as sent unless a channel confirms delivery, so a refused send is retried rather than
lost.

**Telegram** and **Discord** are implemented and work as soon as `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`
or `DISCORD_WEBHOOK_URL` exist in the secrets. **Email and SMS are not wired up** — they need an SMTP
account with a verified sender, and a paid gateway, neither of which exists here; they report themselves
unconfigured rather than pretending to send.

**Alerting only runs while the page is open.** Streamlit Cloud provides no scheduled worker, so continuous
background alerting needs a cron host. That is a hosting decision, not something the code can supply for
itself, and the tab says so rather than implying the alerts are always on.

## Macro and news engines (spec section 2)

Three keyless feeds, on their own tab because none of them is a read on one timeframe. All three were
chosen by calling them, not by reading a directory's Auth column, and each hid something:

- **Headlines — publisher RSS** (CoinDesk, Cointelegraph) **plus the cryptocurrency.cv aggregator**,
  merged. The aggregator adds twelve more publishers (The Block, Decrypt, CNBC Crypto, CryptoSlate and
  the rest), taking the feed from 55 headlines across 2 publishers to 74 across 14. It is keyless and its
  hosted API is stated to be free to use; its *code* is all rights reserved, so none of it is copied and
  it is not self-hosted. The direct feeds are kept rather than replaced, because measuring the aggregator
  found its `/api/news` serving three items from a near-empty cache and every AI endpoint returning 429
  from an exhausted upstream quota — so `/api/breaking` is the endpoint used, the AI and sentiment
  endpoints are not, and publisher RSS stays as the leg that cannot go down with one operator. Publisher
  feeds merge first, so a story carried by both keeps the direct copy, and each headline is credited to
  its publisher rather than to the relay. Every news API in the public directories needs
  a key; the two that do not are an Indian news aggregator and a host that no longer resolves. RSS needs
  no key, account or quota, and parses with the standard library, so it adds no dependency. *The trap:*
  CoinDesk 308-redirects from the trailing-slash URL and httpx does not follow redirects unless told to,
  which silently cost one publisher until a live call showed it. One publisher down is now a degraded
  feed that names the gap, not a missing one.
- **Gold — `api.goldprice.dev`**. *Two traps:* `symbols=` (plural) is not the parameter and returns XAU
  quoted in **AUD** with HTTP 200 and no warning, so the response's own `symbol` and `quote_currency` are
  checked against what was asked for and a mismatch is treated as no data — a silently wrong gold price
  is worse than a missing one, because a dash cannot be traded on by mistake. And silver and copper are
  plan-gated on the free tier, so only gold is fetched and nothing implies the others are available. The
  feed reports `is_stale` and `computed_at` itself; both are carried through, and a print older than
  half an hour is treated as stale even when the feed calls it fresh.
- **Prediction markets — Polymarket via `voxodds.com`**. Polymarket's own Gamma API is keyless too, but a
  top-volume query returns everything (a Dota 2 match, in testing) and says nothing about whether a quote
  can be filled. VoxOdds filters by category and scores each market's execution quality — `clean`,
  `watch` or `fragile`, with the flags behind it. That distinction matters: on the recorded sample only
  13 of 40 crypto markets carried a quote worth quoting. A 6% probability on a market flagged "extreme
  price" is a printed number, not a forecast, and the panel says so. Attribution ("Data from Polymarket.
  Powered by VoxOdds") is required by the feed and is rendered, not dropped.

- **US rates and the dollar — FRED** (`fredgraph.csv`, keyless): the broad dollar index, the 10-year,
  the 2-year, and the 2s10s spread, each with its own as-of date and a one-week change. *Four traps,
  each handled:* holidays are **empty values**, so the last row is not the last value; the 10-year and
  2-year can publish on different days, so the spread uses the **latest date both share**; the dollar
  index is the Fed's H.10, released **weekly**, so staleness is per series (12 days for it, 5 for the
  daily yields) - one shared threshold would flag it stale every week before each release; and a
  response naming a different series is refused, the same shape of bug as goldprice.dev answering in
  AUD. `cosd=` keeps each response to a few hundred bytes instead of 104 KB of history since 2006. The
  observation dates are shown as dates, not as PKT clock times - they are calendar dates, and a time of
  day beside one would be invented precision. Reached via Firecrawl's Alexandria catalogue, but called
  directly: Alexandria itself needs a key, and this needs none.

- **Who is positioned which way — CFTC Commitments of Traders** (`publicreporting.cftc.gov`, keyless,
  legacy futures-only report, CME Bitcoin contract `133741`): large-speculator, commercial and
  small-trader net positions, the week-on-week change, open interest, and the **COT index** - where the
  speculators' net sits within its own 52-week range (80+ crowded long, 20 or below crowded short; no
  index under 26 weeks of history). It is **weekly** - positions as of Tuesday, released Friday, three to
  ten days old in normal operation - so it is shown on the **Weekly and Monthly tabs only**, never feeds
  the fast desks or the trap detector, and leads with its as-of date. *Traps found by calling it:* a name
  match on "Bitcoin" also returns Bitcoin Cash, so the market is chosen by exact contract code; codes are
  reused across exchanges, so the exchange name is checked too; the CFTC misspells some of its own
  columns, so every field read is checked for presence and a missing one makes the feed unavailable
  rather than zero; and a CME contract is **5 BTC**, parsed from the report's own units string (no BTC
  figure is shown if it cannot be). Older than 10 days means a missed release (as in a US government
  shutdown) and is flagged stale. Commercials here are a handful of traders, so the panel says their net
  is hedging, not a market read.

Headlines are **tagged, not judged**: topic and impact come from keyword matching over the headline text,
which cannot tell a rumour from a confirmation. They are shown as tags so the list can be sorted, and the
card states outright that they are not a read on the market.

**Remote XML is parsed behind a guard.** Measured on this runtime the standard library already refuses
both attacks that matter — an external entity fails with "undefined entity", and expat 2.7.3 refuses an
entity bomb with "limit on input amplification factor breached" — but that second guarantee comes from
expat 2.4.1 or newer and the deploy host's build is not ours to choose. A news feed needs no document
type declaration, so one is refused outright, which removes the entity-expansion class without taking on
a dependency for it. There is a size cap too.

**Fixtures are recorded from the live feeds**, not hand-written, because a hand-made payload only tests
one's idea of the payload. `TI_OFFLINE_FIXTURES=1` serves them and labels every source "fixture".

## Time zones

**Pakistan time on screen, UTC underneath.** The sidebar carries a live clock showing both, and every
time a trader acts on - target due dates, the monitoring schedule, a card's open and close times - reads
`17:00 PKT Thu 01 Oct / 12:00 UTC`. PKT first because it is the zone the trader lives in; UTC kept because
the candle closes those times come from are UTC closes, and dropping it would hide which candle a
checkpoint refers to. When the two fall on different dates, both dates are shown.

**No boundary arithmetic was converted, deliberately.** Exchange candles are UTC-aligned - the 4h opens at
00:00/04:00/08:00 UTC, the daily at 00:00 UTC, the weekly Monday 00:00 UTC. Moving "day" to PKT midnight
would mean our daily window matched no exchange's daily candle, the anchored summary would anchor to
something that is not a candle, and the accuracy ledger - which scores at exact candle closes - would be
comparing against prices that are not closes. So `window_open`, `window_close`, `next_close`, the settle
logic, every stored `*_ms` and everything the agents read all stay UTC.

Pakistan has had no daylight saving since 2009, so the offset is a fixed `+5:00` rather than a `zoneinfo`
lookup: no timezone database to ship, no DST transitions to get wrong, and no undeclared dependency
(`tzdata` is not in requirements). Durations - ages, countdowns - need no conversion and get none.

The clock is a self-contained ticking component rather than a rendered string, because Streamlit only
redraws on a rerun and a server-rendered clock would sit frozen at the page-load time.

## Accuracy report

Every pinned summary is a prediction. When its candle closes it is scored once, against the price at that
exact candle boundary; a window with no completed candle on the boundary waits rather than borrowing a
neighbour's price. Scoring runs on page load for all four categories (`core/live_accuracy.py`).

The spec leaves "optimal" undefined, so the thresholds are explicit and tunable:

- a move inside the category's flat band counts as flat, so a `BALANCED` call can be right — 0.25% for 4h,
  0.6% daily, 1.5% weekly, 3% monthly; a `TRAP RISK` call is right when the move it doubted failed;
- each team's 0-100 score is read as its forecast for its own direction and graded with a **Brier score**,
  where 0.25 is what always answering 50% would earn;
- the report stays **collecting** until 10 windows are scored, then flags **calibration needed** below a
  55% direction hit rate or when either team does worse than a coin flip.

When it fires, it grades every rubric item against what actually happened and names the worst in the
spec's own categories — structural misalignment, misread liquidity, false sentiment, volatility misread,
missed traps, false trap alarms — each with a suggested change. **Nothing is changed automatically.**

## Anchored direction & the Director report

Each timeframe's displayed direction is anchored: it holds until a trigger fires (funding flips sign, open
interest moves 5 points, long/short crosses 1.0, squeeze score reaches 60, price closes past the
invalidation level, the Director's trap classification changes, a macro event is within 24h, or the anchor
is stale). When the fresh read disagrees without a trigger, the card shows it as an unconfirmed live read.
Weekly and Monthly raise early-warning banners for traps and squeezes as they form.

`Run Analysis` runs the Director pipeline on demand: ten specialists (Bullish B1-B5, Bearish R1-R5 across
options, leverage, liquidity, flow, sentiment) plus a volatility agent in parallel, each desk synthesises
its briefs, an accuracy/correlation agent cross-checks both, and the Director issues contradictions,
convergence, blind spots, probability-weighted scenarios, a trap classification and a trade plan, plus a
plain-English paragraph per timeframe. One run is 15 LLM calls; results are cached for the session.

Anchor changes log direction calls and Director reports log their classification; calls score once their
horizon elapses (Live 1h, Intraday 24h, Weekly 7d, Monthly 30d) and reports at 24h and 7d. The War Room
tab shows hit rates with sample sizes; under 10 samples is labelled indicative.

## Secrets

`.streamlit/secrets.toml` locally, Streamlit Cloud Secrets in production:

    TYPESAFE_API_KEY = "..."        # war-room rubric and trap audit (Jev); absent = Gemini fallback
    TELEGRAM_BOT_TOKEN = "..."      # optional: trade alerts
    TELEGRAM_CHAT_ID = "..."        # optional: trade alerts
    DISCORD_WEBHOOK_URL = "..."     # optional: trade alerts
    GEMINI_API_KEY = "..."          # Director pipeline, and the rubric fallback
    OPENROUTER_API_KEY = "..."      # optional alternative to Gemini
    # optional overrides
    LLM_PROVIDER = "gemini"         # or "openrouter"
    SPECIALIST_MODEL = "gemini-3.5-flash-lite"
    DIRECTOR_MODEL = "gemini-3.8-flash"
    LLM_MAX_CONCURRENCY = "4"

## Storage

SQLite at `TI_DATA_DIR` (default `./data`, gitignored): anchored verdicts and their audit log, daily
decision calls and grades, direction
calls and report scores, per-category war-room anchors (`recon_anchors`), side notes
(`recon_side_notes`), scored windows (`recon_scores`), anchored traps (`traps`), pinned positions
(`trades`) and what happened to them (`trade_events`), squeeze signals and futures samples. `STORE_VERSION` in `app.py` is passed to the cached `_store()` call, not defaulted:
Streamlit hashes the arguments a call actually makes, so a version left as a default never reaches the
cache key and a bump does nothing.

**On Streamlit Cloud this file resets on reboot or redeploy**, so the accuracy report rarely passes
"collecting" there. Point `TI_DATA_DIR` at a mounted volume, or move to a hosted database.

## Deploying

Streamlit Cloud re-runs a freshly pulled `app.py` inside the process that loaded the previous revision, so
`core.*` and `ui.*` can stay in memory at their old versions and a newly added name fails to import until
someone reboots. `app.py` fingerprints the project sources on each run and drops those modules, plus the
caches built from them, when they have changed. `STORE_VERSION` in `app.py` should still be bumped
whenever `core/store.py` gains tables or methods.

## Mobile

Verified at 390px: the sidebar opens collapsed on phones and the reopen control stays visible (hiding
Streamlit's header removes the only way back to it), tables and the tab strip scroll inside themselves
rather than pushing the page sideways, nothing is set below 12px, buttons meet a 44px tap target, a
vertical swipe over a chart scrolls the page, and price-line titles drop on narrow screens so the axis
stops eating the candles. Dollar amounts in Markdown are escaped, because Streamlit reads `$…$` as LaTeX.

## Layout

`core/data` providers → `core/indicators` pure functions (including `smc`, `liquidity`, `fib_time`) →
`core/traps` and `core/trades` (deterministic trap and trade arithmetic) →
`core/agents` (rubric, judge, war room, profiles, trap desk, trade desk, LLM client, prompts, context,
runner, report) → `core/store`, `core/anchors`, `core/accuracy`, `core/live_anchor`,
`core/live_accuracy`, `core/alerts` (persistence, anchoring, scoring, notification) → `ui/` renderers
→ `app.py` shell.

Screens, from the rail on the left: four desks (Live Recon, Intraday, Weekly, Monthly), each with its
chart timeframe and current read, then four engines (TRAP Intelligence, Active Trade, Director report,
Macro & News). Only the open screen renders. On a phone the rail folds away and the same screens sit
in a strip under the header. The look is the Industry design system from Hammad's Claude Design
project: steel on a light technical ground, Barlow, square hairline cards with registration marks.
Up and down are monochrome by default (hollow steel up, solid ink down); "Signal colours" in the
sidebar switches to green and red.

Each desk opens with its hero and candle countdown, the chart beside the anchored call, then the
cards, the protocols behind a Volatility / Structure / Liquidity / Quant-matrix switch, and the war room:
the pinned summary with both teams' bars, each team's five domain agents, the trap audit, the side notes
and the accuracy report - all rebuilt from the pinned anchor, so they stay on screen for the whole candle.
Anchored traps store their domain points, Head confidence and desk read (`traps.detail`), so the TRAP
card can show them for as long as the trap stands. KILL on an Active Trade card asks before it closes.
Design spec and implementation plans live under `docs/superpowers/`.
