import sqlite3
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from papu.analyst_brain import build_scripts
from papu.audit_bridge import grade_due_calls
from papu.confluence_puzzle import synthesize
from papu.memory import PapuMemory, resolve_turso_settings
from papu.study_gatekeeper import review_card, submit_card


def test_memory_is_namespaced_seeded_and_script_fields_are_immutable(tmp_path):
    path = tmp_path / "papu.sqlite"
    memory = PapuMemory(path=path, secrets={})
    assert {row["playbook_id"] for row in memory.list_playbooks()} == {
        "BULL_TRAP_LIQUIDATION_FLUSH_V_RECOVERY",
        "PRE_EVENT_RANGE_COMPRESSION",
        "FRIDAY_WEEKEND_LIQUIDITY_DRIFT",
        "HIGH_VELOCITY_SIGMA_BREAKOUT",
        "CROWDED_FUNDING_OI_SQUEEZE",
    }
    memory.close()

    memory = PapuMemory(path=path, secrets={})
    assert len(memory.list_playbooks()) == 5
    call = {
        "horizon_mode": "INTRADAY", "window_open_ms": 1000, "window_close_ms": 2000,
        "regime": "NORMAL", "archetype": "TEST", "primary_bias": "BULLISH",
        "script_summary": "Committed bullish.", "phase_1_trap": "Sweep",
        "phase_2_trigger": "Confirm", "phase_3_landing": "Land",
        "upper_bound": 110.0, "lower_bound": 90.0, "invalidation_level": 85.0,
        "confluence": {"origin": 100.0}, "created_ms": 1000,
    }
    call_id = memory.add_call(call)
    assert memory.add_call({**call, "script_summary": "duplicate"}) == call_id
    assert memory.calls()[0]["script_summary"] == "Committed bullish."
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        memory._conn.execute(
            "UPDATE papu_calls SET script_summary=? WHERE id=?", ("changed", call_id))
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        memory._conn.execute("DELETE FROM papu_calls WHERE id=?", (call_id,))
    tables = {row["name"] for row in memory._rows(memory._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"))}
    assert tables == {"papu_playbooks", "papu_calls", "papu_observations",
                      "papu_lessons", "papu_study_cards", "papu_study_grades", "papu_state"}
    memory.close()


def test_papu_credentials_take_precedence_then_shared_secret_fallback(monkeypatch):
    for key in ("PAPU_TURSO_DATABASE_URL", "PAPU_TURSO_AUTH_TOKEN",
                "TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PAPU_TURSO_DATABASE_URL", "libsql://papu")
    monkeypatch.setenv("PAPU_TURSO_AUTH_TOKEN", "papu-token")
    assert resolve_turso_settings({"TURSO_DATABASE_URL": "libsql://shared",
                                  "TURSO_AUTH_TOKEN": "shared-token"}) == (
                                      "libsql://papu", "papu-token")
    monkeypatch.delenv("PAPU_TURSO_DATABASE_URL")
    monkeypatch.delenv("PAPU_TURSO_AUTH_TOKEN")
    assert resolve_turso_settings({"production": {
        "TURSO_DATABASE_URL": "libsql://shared", "TURSO_AUTH_TOKEN": "shared-token"
    }}) == ("libsql://shared", "shared-token")


def test_explicit_memory_path_uses_local_sqlite_even_with_turso_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPU_TURSO_DATABASE_URL", "libsql://papu.invalid")
    monkeypatch.setenv("PAPU_TURSO_AUTH_TOKEN", "configured-token")

    memory = PapuMemory(path=tmp_path / "isolated.sqlite", secrets={})

    assert memory.backend == "sqlite"
    assert memory.path.endswith("isolated.sqlite")
    memory.close()


def test_papu_gemini_key_precedes_legacy_key(monkeypatch):
    import sys

    from papu.analyst_brain import gemini_api_key

    monkeypatch.setenv("PAPU_GEMINI_API_KEY", "papu-key")
    monkeypatch.setenv("GEMINI_API_KEY", "legacy-key")
    assert gemini_api_key() == "papu-key"

    monkeypatch.delenv("PAPU_GEMINI_API_KEY")
    assert gemini_api_key() == "legacy-key"

    monkeypatch.setitem(
        sys.modules, "streamlit",
        NS(secrets={"PAPU_GEMINI_API_KEY": "papu-secret"}),
    )
    assert gemini_api_key() == "papu-secret"


def test_discord_brief_sends_intro_once_and_persists_the_flag(monkeypatch):
    from papu.discord_voice import INTRO_LINE, dispatch_papu_brief, resolve_discord_webhook

    memory = PapuMemory(path=":memory:", secrets={})

    class Response:
        status_code = 204

    class Client:
        def __init__(self):
            self.messages = []

        def post(self, url, json):
            assert url == "https://discord.test/webhook"
            self.messages.append(json["content"])
            return Response()

    client = Client()
    script = {
        "horizon_mode": "SWING_1_2D",
        "primary_bias": "BULLISH",
        "archetype": "TEST",
        "phase_1_trap": "Sweep the lower wall.",
        "phase_2_trigger": "Confirm reclaim.",
        "phase_3_landing": "Target upper range.",
        "upper_bound": 110,
        "lower_bound": 90,
        "invalidation_level": 85,
        "conflict_note": "Flip only below $85.",
        "confluence": {
            "origin": 100,
            "projected_close": {"price": 105},
            "momentum_12h_pct": 0.5,
            "realized_range_24h_pct": 20,
            "puzzle": {"bias": "BULLISH", "pieces": [], "selected_confluences": []},
        },
    }
    weekly_script = {
        **script,
        "horizon_mode": "WEEKLY_1W",
        "script_summary": "Weekly path remains bullish.",
    }

    first = dispatch_papu_brief(
        memory, [weekly_script, script], "new weekly/1–2 day script opened",
        webhook_url="https://discord.test/webhook", client=client, spot_price=100)
    second = dispatch_papu_brief(
        memory, [weekly_script, script], "new weekly/1–2 day script opened",
        webhook_url="https://discord.test/webhook", client=client, spot_price=100)
    rejected = dispatch_papu_brief(
        memory, [script], "new playbook trigger",
        webhook_url="https://discord.test/webhook", client=client)

    assert first == {"sent": True, "intro_included": False}
    assert second == {"sent": False, "reason": "Identical Papu brief was already delivered"}
    assert rejected == {
        "sent": False, "reason": "Discord trigger is not an allowed Papu event",
    }
    assert len(client.messages) == 1
    assert not client.messages[0].startswith(INTRO_LINE)
    brief = client.messages[0]
    assert brief.startswith("Market Update:\n")
    assert "\n\nQuant Forecast Alignment:\n" in brief
    assert "\n\nRaw Confluences:\n" in brief
    assert "\n\nUpside: " in brief
    assert "\n\nDownside: " in brief
    assert "$100.00" in brief
    assert "Legacy" not in brief
    assert "Phase 1" not in client.messages[0]
    assert "Structural read:" not in client.messages[0]
    assert "Weekly_1W" not in client.messages[0]
    assert "Two-Message Conflict:" not in client.messages[0]
    assert memory.get_state("intro_sent") == "1"
    monkeypatch.setenv("PAPU_DISCORD_WEBHOOK_URL", "https://papu.test/webhook")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://shared.test/webhook")
    assert resolve_discord_webhook({"DISCORD_WEBHOOK_URL": "https://secret.test/webhook"}) == "https://papu.test/webhook"
    monkeypatch.delenv("PAPU_DISCORD_WEBHOOK_URL")
    assert resolve_discord_webhook({"DISCORD_WEBHOOK_URL": "https://secret.test/webhook"}) == "https://shared.test/webhook"
    memory.close()


def test_lesson_weights_are_bounded_and_require_five_graded_calls(tmp_path):
    memory = PapuMemory(path=tmp_path / "memory.sqlite", secrets={})
    for index in range(5):
        call = {
            "horizon_mode": "INTRADAY", "window_open_ms": 1000 + index * 100,
            "window_close_ms": 2000 + index * 100, "regime": "RANGE",
            "archetype": "TEST", "primary_bias": "BULLISH",
            "script_summary": "Script", "phase_1_trap": "Sweep",
            "phase_2_trigger": "Confirm", "phase_3_landing": "Land",
            "confluence": {}, "created_ms": 1000 + index * 100,
        }
        call_id = memory.add_call(call)
        assert memory.record_grade(call_id, {"verdict": "MET"}, 3000 + index)
    assert memory.graded_count("RANGE") == 5
    memory.add_lesson("missed-call", "RANGE", "miss", "lesson", 1.8, 4000)
    memory.add_lesson("missed-call-2", "RANGE", "miss", "lesson", 0.1, 4001)
    assert [row["weight_delta"] for row in reversed(memory.lessons())] == [1.5, 0.5]
    memory.close()


def test_study_gatekeeper_approves_complete_reference_and_rejects_bad_youtube_url():
    card = {
        "source_type": "youtube_url", "source_ref": "https://youtu.be/abcdefghijk",
        "title": "Dealer-wall rejection", "regime": "DEALER_GAMMA_WALL",
        "setup_rule": "If price sweeps above the $100 call wall after 2h, wait.",
        "confirmation": "Then the next 1h close should reclaim below the wall.",
        "failure_mode": "Invalidated if a 1h close holds above $100.",
        "confidence": 0.8,
    }
    assert review_card(card)["status"] == "APPROVED"
    card["source_ref"] = "https://example.com/video"
    assert review_card(card)["status"] == "NEEDS_REVIEW"

    memory = PapuMemory(path=":memory:", secrets={})
    card_id, review = submit_card(memory, card, 1234)
    assert review["status"] == "NEEDS_REVIEW"
    assert memory.study_cards()[0]["id"] == card_id
    memory.close()


def test_due_call_grading_uses_realized_candles_and_remains_papu_owned(tmp_path):
    memory = PapuMemory(path=tmp_path / "memory.sqlite", secrets={})
    start = 1_700_000_000_000
    call = {
        "horizon_mode": "INTRADAY", "window_open_ms": start, "window_close_ms": start + 4 * 3_600_000,
        "regime": "NORMAL", "archetype": "TEST", "primary_bias": "BULLISH",
        "script_summary": "Committed bullish.", "phase_1_trap": "Sweep",
        "phase_2_trigger": "Confirm", "phase_3_landing": "Land",
        "upper_bound": 104.0, "lower_bound": 96.0, "invalidation_level": 90.0,
        "confluence": {"origin": 100.0}, "created_ms": start,
    }
    call_id = memory.add_call(call)
    frames = pd.DataFrame({
        "timestamp": [start + index * 3_600_000 for index in range(4)],
        "open": [100.0, 101.0, 102.0, 103.0],
        "high": [102.0, 103.0, 104.0, 105.0],
        "low": [99.0, 98.0, 97.0, 95.0],
        "close": [101.0, 102.0, 103.0, 104.0],
    })
    graded = grade_due_calls(memory, {"1h": frames}, start + 4 * 3_600_000)
    assert graded[0]["id"] == call_id
    assert graded[0]["outcome"]["verdict"] == "MET"
    assert memory.calls()[0]["status"] == "GRADED_MET"
    assert memory.due_calls(start + 5 * 3_600_000) == []
    assert memory.add_lesson(call_id, "NORMAL", "miss", "lesson", 1.8,
                             start + 5 * 3_600_000) is None
    memory.close()


def test_confluence_and_script_keep_quant_levels_exactly(monkeypatch):
    import papu.confluence_puzzle as puzzle_module

    monkeypatch.setattr(puzzle_module, "_stoch_rsi", lambda market: {
        "1h": {"value": 70.0, "previous": 60.0, "rising": True},
    })
    now_ms = 1_700_000_000_000
    m = NS(
        spot=NS(last=100.0),
        options=NS(available=True, gamma_by_desk={
            "weekly": {"available": True, "call_wall": 110.0, "put_wall": 90.0,
                       "zero_gamma_level": 101.0, "regime": "positive"},
            "intraday": {"available": True, "call_wall": 110.0, "put_wall": 90.0,
                         "zero_gamma_level": 101.0, "regime": "positive"},
        }, gamma=None, max_pain=100.0),
        liq_levels=NS(available=True, longs=[NS(price=95.0, notional_usd=1000,
                                               distance_pct=-5, wallets=2)],
                      shorts=[NS(price=105.0, notional_usd=1000, distance_pct=5, wallets=2)]),
        liquidations=NS(available=True, total_usd=1000, long_usd=600, short_usd=400,
                        last_hour_usd=20),
        taker_flow=NS(available=True, frames={"1h": pd.DataFrame({"delta": [1.0] * 8})}),
        futures=NS(available=True, funding_rate=-0.0004, oi_change_24h_pct=2.0,
               long_short_ratio=0.7),
        calendar=NS(available=True, events=[]),
    )
    forecast = {
        "available": True, "horizon": "1d", "origin": 100.0,
        "projected_high": {"price": 110.0, "t_ms": now_ms + 1_000},
        "projected_low": {"price": 90.0, "t_ms": now_ms + 2_000},
        "projected_close": {"price": 105.0, "t_ms": now_ms + 3_000},
        "directional_regime": "bullish", "primary_target_side": "UP",
        "scenario_a": {"direction": "BULLISH", "invalidation_a": {"below": 88.0},
                       "first_target": {"name": "projected_high", "price": 110.0,
                                        "t_ms": now_ms + 1_000, "time_pkt": "12:00 PKT"},
                       "second_target": {"name": "projected_low", "price": 90.0,
                                         "t_ms": now_ms + 2_000, "time_pkt": "13:00 PKT"}},
        "scenario_b_plan": {"direction": "BEARISH"},
        "velocity_ratio": 1.1, "active_sigma_band": "1σ", "step_breakdown": [],
        "volatility_tier": "Moderate", "raw": {"volatility_regime": "balanced"},
        "path_sequence": {
            "first_target": {"name": "projected_high", "price": 110.0,
                             "t_ms": now_ms + 1_000, "time_pkt": "12:00 PKT"},
            "second_target": {"name": "projected_low", "price": 90.0,
                              "t_ms": now_ms + 2_000, "time_pkt": "13:00 PKT"},
        },
    }
    raw_book = {
        "available": True,
        "as_of_ms": now_ms,
        "depth": {"mid": 100.0, "spread_bps": 2.0, "bid_025": 15.0,
                  "ask_025": 8.0, "imbalance_025": 0.30},
        "sweeps": [{"t_ms": now_ms, "side": "asks", "direction": "up",
                    "move_bps": 6.0, "cleared_btc": 7.0}],
    }
    puzzle = synthesize(m, {"1d": forecast, "1w": forecast,
                            "1M": {"directional_regime": "bullish"}}, "SWING", now_ms, raw_book)
    weekly_puzzle = synthesize(m, {"1d": forecast, "1w": forecast}, "WEEKLY", now_ms, raw_book)
    assert len(puzzle["pieces"]) == 7
    assert puzzle["raw_market_confluences"]["order_book"]["imbalance_025"] == 0.30
    assert puzzle["raw_market_confluences"]["options_gamma"]["gamma_flip"] == 101.0
    scripts = build_scripts(
        now_ms, {"1w": forecast, "1d": forecast, "4h": forecast},
        {"WEEKLY_1W": weekly_puzzle, "SWING_1_2D": puzzle, "INTRADAY": puzzle})
    assert [script["horizon_mode"] for script in scripts] == [
        "WEEKLY_1W", "SWING_1_2D", "INTRADAY"]
    assert scripts[1]["upper_bound"] == 110.0
    assert scripts[1]["lower_bound"] == 90.0
    assert scripts[1]["invalidation_level"] == 88.0
    assert "12:00 PKT" in scripts[1]["phase_1_trap"]
    assert "dealer levels" in scripts[0]["structure_summary"]
    assert "$110.00" in scripts[0]["structure_summary"]
    assert len(puzzle["selected_confluences"]) <= 3
    assert len(puzzle["selected_confluences"]) >= 2
    selected_keys = {piece["key"] for piece in puzzle["selected_confluences"]}
    assert "long_short_oi_funding" in selected_keys
    assert "stoch_rsi_htf" in selected_keys
    combined_script = " ".join(
        str(value) for script in scripts
        for key, value in script.items()
        if key in ("script_summary", "structure_summary", "phase_1_trap",
                   "phase_2_trigger", "phase_3_landing")
    )
    for raw_token in (
        "Weekly_1W", "Swing_1_2D", "Phase 1", "Structural read:",
        "projected_high", "projected_low", "selling_fading",
    ):
        assert raw_token not in combined_script


def test_active_market_narrative_is_strict_live_spot_partner_format():
    from papu.analyst_brain import active_market_narrative

    alignment = {
     "1h": {"available": True, "scenario": "Scenario B", "direction": "BEARISH",
         "target": 96.0, "invalidation": {"above": 105.0}},
     "4h": {"available": True, "scenario": "Scenario A", "direction": "BEARISH",
         "target": 95.0, "invalidation": {"above": 112.0}},
     "1d": {"available": True, "scenario": "Scenario A", "direction": "BEARISH",
         "target": 94.0, "invalidation": {"above": 112.0}},
     "1w": {"available": True, "scenario": "Scenario A", "direction": "BEARISH",
         "target": 88.0, "invalidation": {"above": 120.0}},
     "1M": {"available": True, "scenario": "Scenario B", "direction": "BULLISH",
         "target": 120.0, "invalidation": {"below": 90.0}},
    }
    narrative = active_market_narrative([
        {
            "horizon_mode": "SWING_1_2D", "primary_bias": "BEARISH",
            "upper_bound": 110.0, "lower_bound": 90.0, "invalidation_level": 112.0,
            "phase_1_trap": "Phase 1 projected_high selling_fading",
            "phase_2_trigger": "Phase 2 raw_metric=12.4",
            "phase_3_landing": "Phase 3 old saved text",
            "confluence": {
                "origin": 100.0,
                "projected_close": {"price": 94.0},
                "momentum_12h_pct": -0.5,
                "realized_range_24h_pct": 18.0,
                "quant_forecast_alignment": alignment,
                "raw_market_confluences": {
                    "order_book": {"imbalance_025": -0.4, "bid_025": 3.0,
                                   "ask_025": 9.0, "sweeps": [{"direction": "down",
                                   "move_bps": 8.0, "cleared_btc": 6.0}]},
                    "options_gamma": {"call_wall": 110.0, "put_wall": 90.0,
                                      "gamma_flip": 100.0},
                    "liquidation_clusters": {
                        "long_clusters": [{"price": 88.0}],
                        "short_clusters": [{"price": 108.0}],
                    },
                    "oi_funding": {"oi_change_24h_pct": 2.0, "funding_rate": 0.0004,
                                   "long_short_ratio": 1.4},
                },
                "puzzle": {
                    "bias": "BEARISH",
                    "pieces": [
                        {"key": "dealer_walls_gamma", "alignment": "aligned",
                         "evidence": {"call_wall": 110.0, "put_wall": 90.0}},
                        {"key": "liquidation_magnets", "alignment": "aligned",
                         "evidence": {
                             "long_clusters": [{"price": 88.0}],
                             "short_clusters": [{"price": 108.0}],
                         }},
                        {"key": "order_flow_leverage", "alignment": "aligned",
                         "evidence": {"delta_trend": "selling_fading"}},
                    ],
                    "selected_confluences": [
                        {"key": "dealer_walls_gamma", "alignment": "aligned",
                         "evidence": {"call_wall": 110.0, "put_wall": 90.0}},
                        {"key": "liquidation_magnets", "alignment": "aligned",
                         "evidence": {
                             "long_clusters": [{"price": 88.0}],
                             "short_clusters": [{"price": 108.0}],
                         }},
                        {"key": "order_flow_leverage", "alignment": "aligned",
                         "evidence": {"delta_trend": "selling_fading"}},
                    ],
                },
            },
        },
    ], spot_price=98.0)
    sections = narrative.split("\n\n")
    assert [section.splitlines()[0].split(":", 1)[0] + ":" for section in sections] == [
        "Market Update:", "Quant Forecast Alignment:", "Raw Confluences:", "Upside:", "Downside:",
    ]
    assert "BTC $98.00; bearish 24–48h bias, Scenario A active on 1D" in sections[0]
    assert "1H Scenario B BEARISH target $96.00" in sections[1]
    assert "1M Scenario B BULLISH target $120.00" in sections[1]
    assert "25bp imbalance -0.40" in sections[2]
    assert "latest down sweep 8.0 bps, 6.0 BTC cleared" in sections[2]
    assert "Gamma walls/flip: call $110.00, put $90.00, flip $100.00" in sections[2]
    assert "OI/Funding: OI 24h +2.00%; funding +0.0400%; long/short 1.40" in sections[2]
    assert "$110.00" in sections[3] and "$112.00" in sections[3]
    assert "$94.00" in sections[4] and "$88.00" in sections[4]
    for raw_token in ("Phase", "projected_high", "selling_fading", "raw_metric", "self-correction"):
        assert raw_token.lower() not in narrative.lower()


def test_fallback_brief_and_mark_watchdog_dispatch_keep_contract():
    from papu.analyst_brain import active_market_narrative
    from papu.discord_voice import dispatch_papu_brief

    fallback = active_market_narrative([])
    assert [section.splitlines()[0].split(":", 1)[0] + ":"
            for section in fallback.split("\n\n")] == [
                "Market Update:", "Quant Forecast Alignment:", "Raw Confluences:", "Upside:", "Downside:"]

    class Response:
        status_code = 204

    class Client:
        def __init__(self):
            self.messages = []

        def post(self, url, json):
            self.messages.append(json["content"])
            return Response()

    memory = PapuMemory(path=":memory:", secrets={})
    client = Client()
    for trigger in (
        "mark timing checkpoint: 18:30 PKT New York open (13:30 UTC / 18:30 PKT)",
        "sigma band hit",
    ):
        memory.set_state("last_brief_hash", "")
        result = dispatch_papu_brief(
            memory, [], trigger, webhook_url="https://discord.test/webhook", client=client)
        assert result["sent"] is True
    assert len(client.messages) == 2
    assert all(message.startswith("Market Update:\n") for message in client.messages)
    memory.close()


def test_quant_reader_uses_only_readonly_plan_and_audit_interfaces(monkeypatch):
    from core import qf_horizons, qf_selfaudit
    from papu.quant_reader import HORIZONS, read_quant_context

    class ReadOnlyStore:
        readonly = True
        backend = "sqlite"

        def __init__(self):
            self.reads = []

        def qf_horizon_plan(self, horizon, window_open_ms):
            self.reads.append((horizon, window_open_ms))
            raise AssertionError("Papu must not replay a stored horizon plan")

        def book_report(self):
            return {"available": True, "depth": {"imbalance_025": -0.2}, "sweeps": []}

    t_ms = 1_700_000_000_000
    sim = {
        "available": True, "plan_status": "SCENARIO B ACTIVE",
        "window_open_ms": t_ms - 1_000, "window_close_ms": t_ms + 86_400_000,
        "scenario_a": {"direction": "BULLISH", "exact_target_price": 101.0,
            "invalidation_a": {"below": 95.0},
            "first_target": {"price": 101.0, "t_ms": t_ms},
            "second_target": {"price": 99.0}},
        "scenario_b_plan": {"direction": "BEARISH", "target": {"price": 98.0, "t_ms": t_ms},
            "expected_close": 98.0, "invalidation_b": {"above": 103.0}},
        "scenario_b_target": {"price": 98.0, "t_ms": t_ms},
        "scenario_b_close": 98.0,
        "path_sequence": {}, "projected_high": {"price": 101.0, "t_ms": t_ms},
        "projected_low": {"price": 99.0}, "projected_close": {"price": 100.5},
        "velocity_ratio": 1.4, "active_sigma_band": "1σ", "step_breakdown": [],
        "garch": {"alpha": 0.1}, "rv_ann": 0.4, "iv_ann": 0.5, "iv_skew": 2.0,
        "factor_attribution": {"net_score": 0.2}, "origin": 100.0,
    }

    def build_bundle(market, now, existing_horizons=None, store=None):
        assert market is not None and now == t_ms
        assert existing_horizons is None and store is not None
        return {horizon: {**sim, "horizon": horizon} for horizon in HORIZONS}

    def fake_audit(store, horizon, frames):
        assert store is not None and horizon in HORIZONS and isinstance(frames, dict)
        return {"windows": 0, "logbook": []}

    def fake_previous(store, horizon, now):
        assert store is not None and horizon in HORIZONS and now == t_ms
        return None

    monkeypatch.setattr(qf_horizons, "build_horizon_bundle", build_bundle)
    monkeypatch.setattr(qf_selfaudit, "horizon_audit", fake_audit)
    monkeypatch.setattr(qf_selfaudit, "previous_window_verdict", fake_previous)
    store = ReadOnlyStore()
    result = read_quant_context(NS(spot=NS(last=100.0, frames={})), t_ms, qf_store=store)
    assert store.reads == []
    assert result["forecasts"]["4h"]["targets"]["pkt"]["scenario_a_first"] == "2023-11-15 03:13 PKT"
    assert result["forecasts"]["1M"]["factor_attribution"] == {"net_score": 0.2}
    assert result["forecasts"]["4h"]["live_spot"] == 100.0
    assert result["forecasts"]["4h"]["active_scenario"] == "Scenario B"
    assert result["forecasts"]["4h"]["exact_target_price"] == 98.0
    assert result["forecasts"]["4h"]["invalidation"] == {"above": 103.0}
    assert result["raw_order_book"]["depth"]["imbalance_025"] == -0.2


def test_live_market_context_anchors_spot_momentum_and_recent_volatility():
    from papu.quant_reader import _live_market_context

    now_ms = 1_700_000_000_000
    frames = pd.DataFrame({
        "timestamp": [now_ms - 24 * 3_600_000,
                      now_ms - 12 * 3_600_000,
                      now_ms - 3_600_000],
        "high": [100.0, 102.0, 105.0],
        "low": [98.0, 97.0, 95.0],
        "close": [99.0, 95.0, 99.0],
    })
    context = _live_market_context(
        NS(spot=NS(last=100.0, frames={"1h": frames})), now_ms)
    assert context["spot_price"] == 100.0
    assert context["momentum_12h_pct"] == pytest.approx((100 / 95 - 1) * 100)
    assert context["realized_range_24h_pct"] == pytest.approx(10.0)


def test_qf_reader_extracts_sigma_touch_and_projected_leg_duration():
    from papu.quant_reader import _quantitative_shape

    sim = {
        "origin": 100.0,
        "range_68": [90.0, 110.0],
        "range_95": [80.0, 120.0],
        "trajectory": [105.0, 116.0, 112.0],
        "timestamps": [1000, 2000, 3000],
        "velocity_ratio": 1.3,
        "velocity_expansion_factor": 1.2,
        "rv_ann": 0.4,
        "iv_ann": 0.5,
        "garch": {"method": "GARCH(1,1)"},
        "directional_regime": "bullish",
        "projected_candle_ms": 86_400_000,
        "projected_candles": [
            {"open": 100.0, "close": 102.0, "timestamp_ms": 1000},
            {"open": 102.0, "close": 104.0, "timestamp_ms": 2000},
            {"open": 104.0, "close": 103.0, "timestamp_ms": 3000},
        ],
    }
    result = _quantitative_shape(sim, 116.0)
    assert result["sigma_levels"]["+1.5σ"] == 115.0
    assert result["current_sigma_test"]["level"] == "+1.5σ"
    assert result["projected_first_sigma_hit"] == {
        "level": "+1σ", "price": 110.0, "t_ms": 2000,
    }
    assert result["volatility_driver"] == "expansion"
    assert result["dominant_leg_days"] == 2.0
    assert result["duration_bucket"] == "1–2D"
    assert result["garch"]["method"] == "GARCH(1,1)"


def test_headless_runner_completes_cycle_without_streamlit_or_gemini(
        tmp_path, monkeypatch):
    import builtins

    from core import qf_horizons, qf_selfaudit
    from core.data.types import (
        FuturesSnapshot, MarketSnapshot, OptionsSnapshot, SentimentSnapshot, SpotSnapshot,
    )
    from papu.quant_reader import HORIZONS
    from scripts import papu_runner

    for name in ("PAPU_TURSO_DATABASE_URL", "PAPU_TURSO_AUTH_TOKEN",
                 "TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    now_ms = 1_700_000_000_000
    snapshot = MarketSnapshot(
        spot=SpotSnapshot(last=100.0, frames={}),
        futures=FuturesSnapshot.unavailable("test", "not supplied"),
        options=OptionsSnapshot.unavailable("test", "not supplied"),
        sentiment=SentimentSnapshot.unavailable("test", "not supplied"),
    )
    sim = {
        "available": True,
        "horizon": "1d",
        "origin": 100.0,
        "directional_regime": "bullish",
        "primary_target_side": "UP",
        "projected_high": {"price": 110.0, "t_ms": now_ms + 3_600_000},
        "projected_low": {"price": 90.0, "t_ms": now_ms + 7_200_000},
        "projected_close": {"price": 105.0, "t_ms": now_ms + 86_400_000},
        "scenario_a": {
            "direction": "BULLISH",
            "invalidation_a": {"below": 88.0},
            "first_target": {"name": "projected_high", "price": 110.0,
                             "t_ms": now_ms + 3_600_000, "time_pkt": "09:00 PKT"},
            "second_target": {"name": "projected_low", "price": 90.0,
                              "t_ms": now_ms + 7_200_000, "time_pkt": "10:00 PKT"},
        },
        "scenario_b_plan": {
            "direction": "BEARISH",
            "target": {"price": 90.0, "t_ms": now_ms + 7_200_000},
        },
        "path_sequence": {
            "first_target": {"name": "projected_high", "price": 110.0,
                             "t_ms": now_ms + 3_600_000, "time_pkt": "09:00 PKT"},
            "second_target": {"name": "projected_low", "price": 90.0,
                              "t_ms": now_ms + 7_200_000, "time_pkt": "10:00 PKT"},
        },
        "invalidation": {"below": 88.0},
        "volatility_tier": "Moderate",
        "volatility_regime": "balanced",
        "velocity_ratio": 1.0,
        "active_sigma_band": "1σ",
        "step_breakdown": [],
    }

    monkeypatch.setattr(
        qf_horizons, "build_horizon_bundle",
        lambda market, now, existing_horizons=None, store=None: {
            horizon: {**sim, "horizon": horizon} for horizon in HORIZONS
        },
    )
    monkeypatch.setattr(
        qf_selfaudit, "horizon_audit",
        lambda store, horizon, frames: {"windows": 0, "logbook": []},
    )
    monkeypatch.setattr(
        qf_selfaudit, "previous_window_verdict",
        lambda store, horizon, now: None,
    )

    class ReadOnlyStore:
        readonly = True
        backend = "test"

        @staticmethod
        def qf_horizon_plan(horizon, window_open_ms):
            return None

    memory = PapuMemory(path=tmp_path / "runner.sqlite", secrets={})
    memory.add_call({
        "horizon_mode": "SWING_1_2D",
        "window_open_ms": now_ms,
        "window_close_ms": now_ms + 2 * 24 * 3_600_000,
        "regime": "OLD",
        "archetype": "LEGACY",
        "primary_bias": "BEARISH",
        "script_summary": "Legacy saved narrative.",
        "phase_1_trap": "Phase 1 projected_high selling_fading",
        "phase_2_trigger": "Old trigger.",
        "phase_3_landing": "Old landing.",
        "upper_bound": 200.0,
        "lower_bound": 50.0,
        "invalidation_level": 250.0,
        "confluence": {"origin": 100.0},
        "created_ms": now_ms,
    })
    from papu.discord_voice import format_papu_brief
    dispatched = {}

    def capture_brief(_memory, brief_scripts, trigger, spot_price=None):
        dispatched["text"] = format_papu_brief(
            brief_scripts, trigger, spot_price=spot_price)
        dispatched["spot_price"] = spot_price
        dispatched["scripts"] = brief_scripts
        return {"sent": False, "reason": "captured by test"}

    monkeypatch.setattr(papu_runner, "dispatch_papu_brief", capture_brief)
    monkeypatch.setattr(papu_runner, "run_if_due", lambda *args, **kwargs: {"due": False})
    original_import = builtins.__import__

    def reject_streamlit(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise AssertionError("headless runner attempted to import Streamlit")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_streamlit)
    result = papu_runner.run_cycle(
        now_ms=now_ms, market=snapshot, memory=memory, qf_store=ReadOnlyStore())

    assert result["status"] == "ACTIVE_CALL"
    assert len(result["created_call_ids"]) == 2
    assert len(memory.calls(limit=10)) == 3
    assert dispatched["spot_price"] == 100.0
    assert "Legacy saved narrative" not in dispatched["text"]
    assert "projected_high" not in dispatched["text"]
    assert dispatched["text"].startswith("Market Update:\n")
    assert any(script["horizon_mode"] == "SWING_1_2D"
               for script in dispatched["scripts"])
    observations = memory.observations(limit=1)
    assert observations[0]["observation_type"] == "ACTIVE_CALL"
    assert result["qf_audit_advisory"]["status"] == "CLEAR"
    assert result["qf_audit_advisory"]["read_only"] is True
    memory.close()


def test_autonomous_self_trainer_keeps_falsifiable_rules_and_prunes_bad_scores():
    from papu.self_trainer import CURRICULUM, run_self_study

    assert {topic["regime"] for topic in CURRICULUM} == {
        "OPTIONS_PUT_WALL", "BTC_LIQUIDATION_CASCADE", "DEALER_GAMMA_WALL",
        "SIGMA_VOLATILITY_CONE", "LONG_SHORT_CROWDING",
    }

    memory = PapuMemory(path=":memory:", secrets={})
    transcript = (
        "If BTC funding exceeds 0.05% after 1h liquidation value exceeds 2x its "
        "30-day median, the setup is active. "
        "Then BTC price should reclaim the cascade origin within the next 4h. "
        "The setup is invalidated if a 1h close falls below the cascade low."
    )
    videos = [
        {"video_id": "abcdefghijk", "title": "BTC liquidation cascade",
         "url": "https://www.youtube.com/watch?v=abcdefghijk"},
        {"video_id": "bcdefghijkl", "title": "Unmeasurable market opinions",
         "url": "https://www.youtube.com/watch?v=bcdefghijkl"},
    ]
    result = run_self_study(
        memory, now_ms=10_000, topic=CURRICULUM[1],
        search=lambda topic, limit: videos,
        transcript_fetcher=lambda video_id: (
            transcript if video_id == "abcdefghijk"
            else "This presenter shares interesting opinions but gives no measurable setup."
        ),
    )
    assert result["studied"] == 2
    assert len(result["kept"]) == 1
    assert len(result["discarded"]) == 1
    card_id = result["kept"][0]
    assert memory.study_cards()[0]["status"] == "APPROVED"
    for index in range(5):
        grade = memory.record_study_grade(
            card_id, f"closed-window-{index}", index == 0, 20_000 + index)
    assert grade == {
        "recorded": True, "deleted": True, "grades": 5, "score": 0.2,
    }
    assert not any(card["id"] == card_id for card in memory.study_cards())
    memory.close()


def test_dropzone_youtube_fallback_and_audio_missing_key_are_graceful(monkeypatch):
    from papu import analyst_brain, panel, self_trainer

    for key in ("PAPU_GEMINI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(analyst_brain, "gemini_api_key", lambda: None)
    monkeypatch.setattr(self_trainer, "gemini_api_key", lambda: None)
    transcript = (
        "If BTC funding exceeds 0.05% after 1h liquidation value exceeds 2x its "
        "30-day median, the setup is active. "
        "Then BTC price should reclaim the cascade origin within the next 4h. "
        "The setup is invalidated if a 1h close falls below the cascade low."
    )
    monkeypatch.setattr(self_trainer, "fetch_youtube_transcript",
                        lambda video_id: (_ for _ in ()).throw(RuntimeError("transcript unavailable")))
    monkeypatch.setattr(self_trainer, "fetch_youtube_transcript_http",
                        lambda video_id: (_ for _ in ()).throw(RuntimeError("captions unavailable")))
    fallback = {}

    def gemini_video(url, api_key=None):
        fallback.update(url=url, api_key=api_key)
        return transcript

    monkeypatch.setattr(self_trainer, "transcribe_youtube_video", gemini_video)
    monkeypatch.setattr(analyst_brain, "gemini_api_key", lambda: "test-gemini-key")
    messages = {"success": [], "info": [], "error": []}
    for name in messages:
        monkeypatch.setattr(panel.st, name, messages[name].append)
    memory = PapuMemory(path=":memory:", secrets={})
    panel._submit_dropzone(
        memory, 1234, "https://youtu.be/abcdefghijk", None)
    assert len(memory.study_cards()) == 1
    assert messages["success"]
    assert fallback == {
        "url": "https://youtu.be/abcdefghijk", "api_key": "test-gemini-key",
    }

    monkeypatch.setattr(analyst_brain, "gemini_api_key", lambda: None)
    audio = NS(name="lesson.wav", type="audio/wav", getvalue=lambda: b"audio")
    panel._submit_dropzone(memory, 1235, "", audio)
    assert len(memory.study_cards()) == 1
    assert any("PAPU_GEMINI_API_KEY" in message for message in messages["error"])
    memory.close()


def test_mark_timing_and_watchdog_dispatch_rules():
    from datetime import datetime, timezone

    from scripts.papu_runner import mark_timing_checkpoint, watchdog_triggers

    def epoch(hour, minute):
        return int(datetime(2026, 12, 6, hour, minute, tzinfo=timezone.utc).timestamp() * 1000)

    checkpoint = mark_timing_checkpoint(epoch(13, 35))
    assert checkpoint == (
        "2026-12-06T13:30Z",
        "mark timing checkpoint: 18:30 PKT New York open (13:30 UTC / 18:30 PKT)",
    )
    assert mark_timing_checkpoint(epoch(13, 55)) == checkpoint
    assert mark_timing_checkpoint(epoch(14, 31)) is None
    previous = {
        "spot": 100.0, "bias": "BULLISH", "velocity_side": "UP",
        "matched_playbook": None,
        "sigma_tests": {"1d": {"level": "inside ±1σ"}},
    }
    current = {
        "spot": 84.0, "bias": "BEARISH", "velocity_side": "DOWN",
        "matched_playbook": "BULL_TRAP_LIQUIDATION_FLUSH_V_RECOVERY",
        "sigma_tests": {"1d": {"level": "-2σ"}},
    }
    events = watchdog_triggers(previous, current, [{
        "primary_bias": "BULLISH", "invalidation_level": 90.0,
    }])
    assert set(events) == {
        "sigma band hit", "trap sweep", "momentum shift", "invalidation breach",
    }


def test_self_study_runner_observes_eighteen_hour_cadence():
    from papu.self_trainer import run_if_due

    memory = PapuMemory(path=":memory:", secrets={})
    start_ms = 100 * 24 * 3_600_000
    first = run_if_due(
        memory, now_ms=start_ms,
        search=lambda topic, limit: [],
    )
    second = run_if_due(
        memory, now_ms=start_ms + 18 * 3_600_000 - 1,
        search=lambda topic, limit: pytest.fail("self-study ran before its interval"),
    )
    assert first["due"] is True
    assert second["due"] is False
    memory.close()
