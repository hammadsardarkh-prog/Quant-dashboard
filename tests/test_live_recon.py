import asyncio
import json
from datetime import datetime, timezone

import httpx
import pandas as pd
import pytest

from core.agents import live_recon as lr
from core.agents.judge import ChoiceResult, Judge, JudgeResult
from core.agents.rubric import ALL_ITEMS, BEARISH, BULLISH, DOMAINS
from core.agents.settings import LLMSettings
from core.config import CATEGORIES
from core.data.offline import fixture_market
from core.indicators.category import analyze_category

SETTINGS = LLMSettings(provider="gemini", api_key="k", specialist_model="spec", director_model="dir")


@pytest.fixture(scope="module")
def market_and_analyses():
    m = fixture_market()
    analyses = {k: a for k, c in CATEGORIES.items() if (a := analyze_category(c, m.spot.frames, m.futures)) is not None}
    return m, analyses


def team(side, probs, **kw):
    return lr.score_team(side, JudgeResult(probabilities=probs, provider="typesafe", **kw))


def flat(side, p):
    return team(side, {i.id: p for i in ALL_ITEMS})


# ---- state ----
def test_state_carries_the_three_live_recon_timeframes_and_is_json_safe(market_and_analyses):
    m, analyses = market_and_analyses
    state = lr.build_state(m, analyses)
    json.dumps(state)
    # 1h is the Live chart; no desk charts 15m or 4h (Intraday moved to 12h, 25 Nov), so their briefs are
    # built for the war room
    assert set(state["categories"]) == {"15m", "live", "4h"}
    assert state["timeframes_read"] == {"15m": "15m", "live": "1h", "4h": "4h"}
    assert state["categories"]["15m"]["chart_tf"] == "15m" and state["categories"]["15m"]["direction"]
    assert state["spot"]["price"] and "macro_calendar" in state
    # his Section 5.3: the judges always get the anomaly-trap read by name, or the reason there is none
    assert "name" in state["anomaly_trap"] and (state["anomaly_trap"]["name"] or state["anomaly_trap"]["note"])
    # his weekend modifier: the judges always know which session they are reading and the playbook for it
    assert state["session"]["weekend"] in (True, False) and "playbook" in state["session"]
    # election-day fix 3: the judges always know whether a major print's window is open
    assert state["event_regime"]["active"] in (True, False)


# ---- scoring ----
def test_team_score_breaks_down_into_the_five_domain_agents():
    t = flat(BULLISH, 1.0)
    assert t.points == 100.0 and t.verdict == "high confluence"
    assert [d.agent_no for d in t.domains] == [1, 2, 3, 4, 5]
    assert all(d.points == d.max_points == 20 for d in t.domains)
    assert sum(w for d in t.domains for _, w, _ in d.items) == 100
    half = flat(BEARISH, 0.5)
    assert half.points == 50.0 and half.verdict == "moderate" and half.domains[0].pct == 50.0


def test_a_failed_judgment_scores_zero_and_says_so_rather_than_reading_zero():
    t = team(BULLISH, {}, error="502 upstream")
    assert t.points == 0.0 and not t.ok and t.missing == ()
    _, _, _, _, _, notes = lr.resolve(t, flat(BEARISH, 0.5), ChoiceResult(choice="NO_TRAP"))
    assert any("failure, not a reading" in n for n in notes)


def test_missing_checklist_answers_are_named_in_the_notes():
    probs = {i.id: 0.5 for i in ALL_ITEMS}
    probs.pop("derivs_funding")
    t = team(BULLISH, probs)
    assert t.missing == ("derivs_funding",)
    _, _, _, _, _, notes = lr.resolve(t, flat(BEARISH, 0.5), ChoiceResult(choice="NO_TRAP"))
    assert any("missing 1 checklist answers" in n and "On-Chain" in n for n in notes)


# ---- bias and consult policy ----
def test_bias_needs_a_ten_point_margin():
    assert lr.bias_for(75.0, 40.0) == ("BULL", 35.0)
    assert lr.bias_for(40.0, 75.0) == ("BEAR", -35.0)
    assert lr.bias_for(62.0, 55.0)[0] == "BALANCED"
    assert lr.bias_for(50.0, 40.0)[0] == "BULL"   # exactly ten points is decisive


def test_head_consults_the_trap_agent_on_conflict_or_indecision():
    assert lr.needs_consult(80.0, 70.0) is True      # both teams strong
    assert lr.needs_consult(55.0, 52.0) is True      # no decisive margin
    assert lr.needs_consult(75.0, 30.0) is False     # one-sided and decisive


def test_trap_probability_overrides_a_direction():
    bull, bear = flat(BULLISH, 0.8), flat(BEARISH, 0.3)
    trap = ChoiceResult(choice="BULL_TRAP", probabilities={"BULL_TRAP": 0.72, "GENUINE_MOVE": 0.2})
    bias, margin, conf, consulted, override, notes = lr.resolve(bull, bear, trap)
    assert bias == "BULL TRAP RISK" and "72%" in override
    assert margin == pytest.approx(50.0) and conf > 0
    # below the threshold the direction stands
    weak = ChoiceResult(choice="BULL_TRAP", probabilities={"BULL_TRAP": 0.45})
    assert lr.resolve(bull, bear, weak)[0] == "BULL"
    # a bull trap does not touch a bearish read
    assert lr.resolve(flat(BULLISH, 0.3), flat(BEARISH, 0.8), trap)[0] == "BEAR"


def test_balanced_scores_give_no_direction_and_zero_confidence():
    bias, margin, conf, consulted, override, notes = lr.resolve(
        flat(BULLISH, 0.65), flat(BEARISH, 0.65), ChoiceResult(choice="BULL_TRAP", probabilities={"BULL_TRAP": 0.8}))
    assert bias == "BALANCED" and conf == 0.0 and override is None and consulted
    assert any("Both teams score above 60" in n for n in notes)
    assert any("under the 10-point threshold" in n for n in notes)
    assert any("bull trap" in n for n in notes)


def test_a_silent_trap_agent_is_reported_and_changes_nothing():
    bias, _, _, _, override, notes = lr.resolve(flat(BULLISH, 0.9), flat(BEARISH, 0.2),
                                                ChoiceResult(error="timeout"))
    assert bias == "BULL" and override is None
    assert any("trap agent did not answer" in n for n in notes)


# ---- end to end, no network ----
def test_run_live_recon_makes_three_calls_on_one_shared_state(market_and_analyses, tmp_path, monkeypatch):
    m, analyses = market_and_analyses
    monkeypatch.setenv("TI_DATA_DIR", str(tmp_path))
    seen = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        if "trap" in body["questions"]:
            return httpx.Response(200, json={"model": "jev-latest", "answers": {"trap": {
                "type": "choice", "choice": "BULL_TRAP", "confidence": 0.78, "probabilities": {
                    "BULL_TRAP": 0.7, "BEAR_TRAP": 0.1, "GENUINE_MOVE": 0.15, "NO_TRAP": 0.05}}}})
        side = body["questions"]["ict_structure"]["instructions"]
        p = 0.9 if "bullish" in side else 0.2
        return httpx.Response(200, json={"model": "jev-latest",
                                         "answers": {q: {"type": "noul", "noul": p} for q in body["questions"]},
                                         "usage": {"input_tokens": 1000, "output_tokens": 50}})

    j = Judge(SETTINGS, typesafe_key="ts", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    res = asyncio.run(lr.run_live_recon(j, m, analyses))

    assert len(seen) == 3
    states = [json.dumps(b["state"], sort_keys=True) for b in seen]
    assert len(set(states)) == 1, "all eleven agents must judge the same state"
    assert res.bull.points == pytest.approx(90.0) and res.bear.points == pytest.approx(20.0)
    assert res.bias == "BULL TRAP RISK" and res.consulted is False and res.override
    assert res.trap.choice == "BULL_TRAP" and res.trap.confidence == 0.78 and res.leader is res.bull
    assert res.prompt_tokens == 2000 and res.completion_tokens == 100
    assert not res.degraded and res.generated_at.tzinfo is not None
    memory_records = [json.loads(line) for line in (tmp_path / "recon_memory.jsonl").read_text().splitlines()]
    assert len(memory_records) == 1 and memory_records[0]["category"] == "live"


def test_run_live_recon_survives_a_dead_provider(market_and_analyses):
    m, analyses = market_and_analyses
    j = Judge(SETTINGS, typesafe_key="ts",
              client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    res = asyncio.run(lr.run_live_recon(j, m, analyses))
    assert res.bias == "BALANCED" and res.confidence == 0.0 and res.degraded
    assert res.bull.error and res.bear.error and not res.trap.ok
    assert sum("failure, not a reading" in n for n in res.notes) == 2


def test_the_rubric_covers_every_domain_exactly_once():
    assert len(DOMAINS) == 5 and sum(d.max_points for d in DOMAINS) == 100


# ---- the SMC and liquidity evidence the rubric asks about ----
def test_state_carries_smc_and_liquidity_per_timeframe(market_and_analyses):
    m, analyses = market_and_analyses
    state = lr.build_state(m, analyses)
    json.dumps(state)

    for tf in ("15m", "1h", "4h"):
        smc = state["smc"][tf]
        assert set(smc) >= {"structure", "fair_value_gaps", "order_blocks", "premium_discount"}
        assert smc["structure"]["available"] is True
        assert smc["premium_discount"]["zone"] in ("premium", "discount", "equilibrium")

        liq = state["liquidity"][tf]
        assert liq["cumulative_delta"]["available"] is True
        assert "proxy" in liq["cumulative_delta"]["method"]
        assert set(liq["open_interest"]) == {"15m", "1h", "4h"}
        assert set(liq) >= {"pools", "volume_profile"}


def test_every_rubric_domain_now_has_evidence_in_the_state(market_and_analyses):
    """The gap that capped both teams: SMC and liquidity questions had nothing to read."""
    m, analyses = market_and_analyses
    blob = json.dumps(lr.build_state(m, analyses))
    for token in ("structure", "order_blocks", "fair_value_gaps", "premium_discount",
                  "pools", "cumulative_delta", "volume_profile", "open_interest",
                  "categories", "macro_calendar"):
        assert token in blob, f"rubric asks about {token} but the state does not carry it"


# ---- every category runs its own war room ----
def test_weekly_state_reads_the_weekly_timeframes(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    st = lr.build_state(m, analyses, profile=PROFILES["weekly"])
    json.dumps(st)
    assert set(st["smc"]) == set(st["liquidity"]) == {"4h", "1d", "1w"}
    assert set(st["liquidity"]["4h"]["open_interest"]) == {"4h", "1d", "1w"}
    assert set(st["categories"]) == {"4h", "weekly", "monthly"}, "the analyses drawn on 1d and 1w, plus a 4h brief"
    assert st["timeframes_read"] == {"4h": "4h", "weekly": "1d", "monthly": "1w"}
    assert st["horizon"] == "seven days"


def test_a_weekly_run_asks_weekly_questions(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    seen = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        if "trap" in body["questions"]:
            return httpx.Response(200, json={"answers": {"trap": {"type": "choice", "choice": "NO_TRAP",
                                                                   "probabilities": {"NO_TRAP": 0.8}}}})
        return httpx.Response(200, json={"answers": {q: {"type": "noul", "noul": 0.5} for q in body["questions"]}})

    j = Judge(SETTINGS, typesafe_key="ts", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    res = asyncio.run(lr.run_live_recon(j, m, analyses, profile=PROFILES["weekly"]))
    assert res.category == "weekly"
    noul = next(b for b in seen if "trap" not in b["questions"])
    q = noul["questions"]["quant_mtf"]["instructions"]
    assert "(4h, 1d, 1w)" in q and "seven days" in q and "15m" not in q
    trap = next(b for b in seen if "trap" in b["questions"])["questions"]["trap"]["instructions"]
    assert "seven days" in trap and "four-hour" not in trap


def test_live_remains_the_default_profile(market_and_analyses):
    m, analyses = market_and_analyses
    st = lr.build_state(m, analyses)
    assert set(st["smc"]) == {"15m", "1h", "4h"} and st["horizon"] == "four hours"


# ---- the volatility matrix the spec injects into every desk ----
def test_state_carries_the_volatility_matrix_per_timeframe(market_and_analyses):
    m, analyses = market_and_analyses
    state = lr.build_state(m, analyses)
    json.dumps(state)
    assert set(state["volatility"]) == {"15m", "1h", "4h"}
    for tf, vm in state["volatility"].items():
        assert vm["available"] is True
        assert vm["realized_vol_pct"] > 0 and vm["hurst"] is not None
        assert vm["memory"] in ("trending", "mean-reverting", "random walk")
        assert vm["bands"]["sigma3_up"] > vm["bands"]["sigma1_up"] > vm["bands"]["mean"]
    assert state["volatility"]["1h"]["implied_vol_pct"] == pytest.approx(m.options.iv_atm)


def test_implied_vol_is_absent_rather_than_invented_when_options_are_down(market_and_analyses):
    from core.data.types import OptionsSnapshot

    m, analyses = market_and_analyses
    blind = m.model_copy(update={"options": OptionsSnapshot.unavailable("deribit", "451")})
    vm = lr.build_state(blind, analyses)["volatility"]["1h"]
    assert vm["implied_vol_pct"] is None and vm["implied_minus_realized_pct"] is None
    assert vm["realized_vol_pct"] > 0, "realized vol is ours to compute and still stands"


# ---- derivatives evidence: the On-Chain & Derivatives sub-agent is worth 20 points ----
def test_state_carries_the_derivatives_evidence_its_domain_is_scored_on(market_and_analyses):
    """Five of the twenty-two items ask about funding, open interest, liquidations, options and the
    long/short ratio. Without them in the state that whole sub-agent scores near zero, which is exactly
    how SMC and liquidity were capped before they were computed."""
    m, analyses = market_and_analyses
    d = lr.build_state(m, analyses)["derivatives"]
    json.dumps(d)
    assert d["futures"]["funding_rate"] is not None
    assert "funding_7d_mean" in d["futures"]
    assert d["futures"]["long_short_ratio"] is not None and d["futures"]["taker_buy_sell_ratio"] is not None
    assert "iv_skew" in d["options"]
    # open interest, liquidations and max pain arrive over the desk's own window, not as 24h blocks
    w = d["matched_window"]
    assert w["window"] == "the next 4 hours" and w["max_pain"]["price"] > 0
    assert w["liquidations"]["over"] == "4h" and w["taker_delta"]["over"] == "4h"
    assert "oi_change_24h_pct" not in d["futures"] and "liquidations" not in d and "max_pain" not in d["options"]
    assert "stablecoins" in d


def test_only_the_24h_desk_keeps_the_24h_snapshot_and_only_monthly_the_quarterly_max_pain(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    for key, over in (("live", "4h"), ("intraday", "24h"), ("weekly", "7d"), ("monthly", "30d")):
        d = lr.build_state(m, analyses, profile=PROFILES[key])["derivatives"]
        assert d["matched_window"]["liquidations"]["over"] == over, key
        assert ("liquidations" in d) == (key == "intraday"), key
        assert ("oi_change_24h_pct" in d["futures"]) == (key == "intraday"), key
        assert ("max_pain" in d["options"]) == (key == "monthly"), key


def test_missing_derivatives_feeds_are_named_rather_than_left_blank(market_and_analyses):
    from core.data.types import FuturesSnapshot, OptionsSnapshot

    m, analyses = market_and_analyses
    blind = m.model_copy(update={"futures": FuturesSnapshot.unavailable("binance,bybit,gate", "451"),
                                 "options": OptionsSnapshot.unavailable("deribit", "timeout")})
    state = lr.build_state(blind, analyses)
    assert "futures" not in state["derivatives"] and "options" not in state["derivatives"]
    assert {"futures", "options"} <= set(state["unavailable"])


def test_every_scored_domain_has_evidence_in_the_state(market_and_analyses):
    """One guard for the whole rubric: each sub-agent's data must reach the judges."""
    m, analyses = market_and_analyses
    state = lr.build_state(m, analyses)
    blob = json.dumps(state)
    for token in ("volatility", "hurst",                        # quant
                  "point_of_control", "value_area_high",        # auction
                  "cumulative_delta", "taker_buy_sell_ratio",   # delta
                  "structure", "order_blocks", "pools",         # ict
                  "funding_rate", "open_interest", "max_pain"):  # derivs
        assert token in blob, f"no evidence in the state for {token}"


def test_auction_agent_can_answer_every_item_it_is_scored_on(market_and_analyses):
    """Rotation and excess carry 9 of agent 2's 20 points; without them in the state they score zero."""
    m, analyses = market_and_analyses
    vp = lr.build_state(m, analyses)["liquidity"]["1h"]["volume_profile"]
    assert vp["rotation"] and vp["excess"] is not None
    assert {"point_of_control", "value_area_high", "value_area_low", "price_position",
            "rotation", "excess"} <= set(vp)


def test_funding_rates_survive_the_trip_to_the_judge(market_and_analyses):
    """Funding lives at 1e-5. Rounded to four places it becomes 0.0 and "overheated" is unjudgeable."""
    m, analyses = market_and_analyses
    fut = lr.build_state(m, analyses)["derivatives"]["futures"]
    assert fut["funding_rate"] == pytest.approx(m.futures.funding_rate, rel=1e-6)
    assert fut["funding_7d_mean"] == pytest.approx(m.futures.funding_7d_mean, rel=1e-6)
    assert fut["funding_7d_mean"] != 0.0


def test_unavailable_lists_every_feed_that_failed_not_just_derivatives(market_and_analyses):
    from core.data.types import SentimentSnapshot

    m, analyses = market_and_analyses
    blind = m.model_copy(update={"sentiment": SentimentSnapshot.unavailable("alternative.me", "timeout")})
    state = lr.build_state(blind, analyses)
    assert "sentiment" in state["unavailable"], "a judge must not read an empty list as all feeds present"


def test_monthly_state_reads_monthly_candles_with_its_own_liquidity_windows(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    st = lr.build_state(m, analyses, profile=PROFILES["monthly"])
    json.dumps(st)
    assert set(st["smc"]) == set(st["liquidity"]) == {"1d", "1w", "1M"}
    assert set(st["liquidity"]["1d"]["open_interest"]) == {"1d", "1w", "1M"}
    assert "1M" in st["categories"] and st["timeframes_read"]["1M"] == "1M"


def test_each_war_room_reads_gamma_from_its_own_expiries(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    assert m.options.gamma_by_desk, "the fixture chain gives every desk a profile"
    for key in PROFILES:
        d = lr.build_state(m, analyses, profile=PROFILES[key])["derivatives"]
        own = dict(m.options.gamma_by_desk[key], source=m.options.source)   # gamma_for names the feed
        assert d["options"]["gamma"] == own, key
        assert d["matched_window"]["gamma"] == own, key


@pytest.mark.parametrize("spot_key, band_key", [("price", "sigma1_dn"), ("last", "sigma1_down")])
def test_head_partner_uses_spot_and_down_sigma_fallbacks(spot_key, band_key):
    spot = 100.0
    bands = {
        band_key: 90.0,
        "sigma2_dn" if band_key == "sigma1_dn" else "sigma2_down": 80.0,
        "sigma1_up": 110.0,
        "sigma2_up": 120.0,
    }
    state = {
        "spot": {spot_key: spot},
        "volatility": {"4h": {"bands": bands, "memory": "trending"}},
        "liquidity": {"1h": {"volume_profile": {
            "value_area_low": 85.0, "value_area_high": 115.0, "point_of_control": 100.0,
        }}},
        "smc": {"1h": {}, "4h": {"premium_discount": {"zone": "discount"}}},
    }
    result = lr.build_head_partner_brief(
        state, flat(BULLISH, 0.8), flat(BEARISH, 0.2),
        ChoiceResult(choice="NO_TRAP"), "BULL", 0.7, lr.LIVE, 1_790_000_000_000,
    )
    assert result.spot_price == spot
    assert result.buy_zone == (80.0, 90.0)
    assert result.target_price == 110.0


def test_memory_grading_handles_second_resolution_and_excludes_the_close_bar():
    open_ms = 1_790_000_000_000
    close_ms = open_ms + 2 * 3_600_000
    index = pd.date_range(
        datetime.fromtimestamp(open_ms / 1000, timezone.utc), periods=3, freq="h"
    ).as_unit("s")
    frame = pd.DataFrame(
        {"high": [105.0, 106.0, 150.0], "low": [98.0, 97.0, 50.0], "close": [100.5, 101.0, 120.0]},
        index=index,
    )
    outcome = lr.ReconMemoryStore._grade_record(
        {"window_open_ms": open_ms, "window_close_ms": close_ms, "spot_price": 100.0,
         "bias": "BULL", "invalidation_level": 90.0},
        frame,
    )
    assert outcome is not None and outcome["status"] == "WIN"
    assert outcome["realized_close"] == 101.0


def test_memory_grading_uses_timestamp_column_for_range_index_frames():
    open_ms = 1_790_000_000_000
    close_ms = open_ms + 2 * 3_600_000
    frame = pd.DataFrame({
        "timestamp": [open_ms, open_ms + 3_600_000, close_ms],
        "high": [105.0, 106.0, 150.0],
        "low": [98.0, 97.0, 50.0],
        "close": [100.5, 101.0, 120.0],
    })

    outcome = lr.ReconMemoryStore._grade_record(
        {"window_open_ms": open_ms, "window_close_ms": close_ms, "spot_price": 100.0,
         "bias": "BULL", "invalidation_level": 90.0},
        frame,
    )

    assert outcome is not None and outcome["status"] == "WIN"
    assert outcome["realized_close"] == 101.0


def test_refresh_grades_closed_jsonl_records_from_timestamp_column(tmp_path):
    import json
    from types import SimpleNamespace

    open_ms = 1_790_000_000_000
    close_ms = open_ms + 2 * 3_600_000
    frame = pd.DataFrame({
        "timestamp": [open_ms, open_ms + 3_600_000, close_ms],
        "high": [105.0, 106.0, 150.0],
        "low": [98.0, 97.0, 50.0],
        "close": [100.5, 101.0, 120.0],
    })
    path = tmp_path / "recon_memory.jsonl"
    path.write_text(json.dumps({
        "category": "weekly", "window_open_ms": open_ms, "window_close_ms": close_ms,
        "spot_price": 100.0, "bias": "BULL", "target_price": 105.0,
        "invalidation_level": 90.0, "status": "OPEN",
    }) + "\n", encoding="utf-8")
    market = SimpleNamespace(spot=SimpleNamespace(frames={"1h": frame}))

    calibration = lr.ReconMemoryStore(path).audit_and_calibrate(
        market, category="weekly", now_ms=close_ms)

    saved = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert saved["status"] == "WIN"
    assert saved["realized_close"] == 101.0
    assert calibration["wins"] == 1


def test_memory_reader_surfaces_corrupt_records(tmp_path):
    path = tmp_path / "recon_memory.jsonl"
    path.write_text('{"category":"live"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"recon_memory\.jsonl:2"):
        lr.ReconMemoryStore(path)._read_records()


@pytest.mark.parametrize("category", ("live", "intraday", "weekly", "monthly"))
def test_memory_records_each_category_once_per_anchored_window(tmp_path, category):
    from core.agents.recon_profiles import PROFILES

    profile = PROFILES[category]
    now_ms = 1_790_000_000_000
    bull, bear = flat(BULLISH, 0.8), flat(BEARISH, 0.2)
    trap = ChoiceResult(choice="NO_TRAP")
    bias, margin, confidence, consulted, override, notes = lr.resolve(bull, bear, trap)
    brief = lr.HeadBrief(
        horizon=profile.horizon,
        window_open_utc="",
        window_close_utc="",
        spot_price=80_000.0,
        stance="LONG BIAS",
        confluence_thesis="",
        buy_zone=None,
        sell_zone=None,
        target_price=82_000.0,
        invalidation_level=78_000.0,
        invalidation_reason="",
        inflection_window="",
    )
    recon = lr.LiveReconResult(
        generated_at=datetime.fromtimestamp(now_ms / 1000, timezone.utc),
        bull=bull,
        bear=bear,
        trap=trap,
        bias=bias,
        margin=margin,
        confidence=confidence,
        consulted=consulted,
        override=override,
        notes=notes,
        category=category,
        head_brief=brief,
    )
    memory = lr.ReconMemoryStore(tmp_path / "recon_memory.jsonl")

    memory.record_prediction(recon, {}, profile, now_ms)
    memory.record_prediction(recon, {}, profile, now_ms)
    records = memory._read_records()

    assert len(records) == 1
    assert records[0]["category"] == category
    assert records[0]["window_open_ms"] == profile.window_open(now_ms)
    assert records[0]["window_close_ms"] == profile.window_close(now_ms)



def test_the_state_carries_the_cascade_reads_as_briefs_beside_the_three_timeframes(market_and_analyses):
    from core.agents.recon_profiles import PROFILES

    m, analyses = market_and_analyses
    st = lr.build_state(m, analyses, profile=PROFILES["weekly"])
    json.dumps(st)
    assert st["cascade_reads"]["order"] == ["4h", "1d", "3d", "0.5w", "1w"]
    assert set(st["cascade_reads"]["briefs"]) == {"3d", "0.5w"}
    for tf, brief in st["cascade_reads"]["briefs"].items():
        assert brief.get("available", True) is not False, f"the fixture carries {tf} candles, so the brief must be real"
    assert set(st["categories"]) == {"4h", "weekly", "monthly"}, "the questions' three timeframes are untouched"
    live = lr.build_state(m, analyses)
    assert live["cascade_reads"] == {"order": ["15m", "1h", "4h"], "briefs": {}}
    # a desk whose derived candles are missing is told so, not left guessing
    bare = m.model_copy(update={"spot": m.spot.model_copy(update={"frames": {k: v for k, v in m.spot.frames.items() if k not in ("3d", "0.5w")}})})
    gap = lr.build_state(bare, analyses, profile=PROFILES["weekly"])["cascade_reads"]["briefs"]
    assert gap["3d"]["available"] is False and "no 3d candles" in gap["3d"]["note"]
