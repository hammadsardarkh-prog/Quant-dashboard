"""Streamlit screen for Papu's independent Swing and Intraday desk."""
from __future__ import annotations

import streamlit as st

from papu.audit_bridge import (compact_market_fingerprint, compare_observations,
                               grade_due_calls)
from papu.analyst_brain import build_scripts, gemini_api_key, polish_summary
from papu.confluence_puzzle import synthesize
from papu.memory import PapuMemory
from papu.quant_reader import HORIZONS, read_quant_context
from papu.study_gatekeeper import SOURCE_TYPES, submit_card


@st.cache_resource(show_spinner=False)
def _papu_memory(path: str):
    return PapuMemory(path=path or None)


@st.cache_resource(show_spinner=False)
def _readonly_quant_store(data_dir: str):
    from pathlib import Path
    from core.store import Store
    path = Path(data_dir) / "trap_intel.sqlite" if data_dir else None
    return Store(path=path, readonly=True)


def _make_puzzles(m, forecasts, now_ms: int) -> dict:
    return {
        "SWING_1_2D": synthesize(m, forecasts, "SWING", now_ms),
        "INTRADAY": synthesize(m, forecasts, "INTRADAY", now_ms),
    }


def _render_script(script: dict) -> None:
    st.subheader("Swing (1–2 Day)" if script["horizon_mode"] == "SWING_1_2D" else "Intraday")
    st.markdown(f"**{script['primary_bias']} · {script['archetype']}**")
    st.write(script["script_summary"])
    st.write(script["phase_1_trap"])
    st.write(script["phase_2_trigger"])
    st.write(script["phase_3_landing"])
    st.caption(
        f"Bounds: {_format_price(script['upper_bound'])} upper / "
        f"{_format_price(script['lower_bound'])} lower · "
        f"Hard invalidation: {_format_price(script['invalidation_level'])}")
    if script.get("conflict_note"):
        st.warning(script["conflict_note"])


def _format_price(value) -> str:
    return "—" if value is None else f"${float(value):,.2f}"


def _render_study(memory, now_ms: int) -> None:
    st.subheader("Study gatekeeper")
    with st.form("papu_study_card"):
        title = st.text_input("Study card title")
        source_type = st.selectbox("Source type", SOURCE_TYPES,
                                   format_func=lambda value: value.replace("_", " ").title())
        source_ref = st.text_area("YouTube URL, transcript, or quantitative note")
        regime = st.text_input("Regime", value="UNSPECIFIED")
        setup = st.text_area("Setup rule")
        confirmation = st.text_area("Confirmation")
        failure = st.text_area("Failure mode")
        confidence = st.slider("Confidence", min_value=0.0, max_value=1.0, value=0.7, step=0.05)
        submitted = st.form_submit_button("Save and review study card")
    if submitted:
        _, review = submit_card(memory, {
            "title": title, "source_type": source_type, "source_ref": source_ref,
            "regime": regime, "setup_rule": setup, "confirmation": confirmation,
            "failure_mode": failure, "confidence": confidence,
        }, now_ms)
        if review["status"] == "APPROVED":
            st.success("Study card approved by the completeness gate.")
        else:
            st.warning("Study card saved for review: " + " ".join(review["reasons"]))
    cards = memory.study_cards(limit=20)
    for card in cards:
        with st.expander(f"{card['title']} · {card['status']}"):
            st.write(card["setup_rule"])
            st.write(f"Confirmation: {card['confirmation']}")
            st.write(f"Failure mode: {card['failure_mode']}")
            st.caption(f"{card['source_type']} · confidence {card['confidence']:.2f}")
            if st.button("Delete card", key=f"papu_delete_{card['id']}"):
                memory.delete_study_card(card["id"])
                st.rerun()


def render_papu_screen(m, now_ms: int) -> None:
    st.header("Papu · Chief Quantitative Desk Partner")
    st.caption("Deterministic Quant Forecast path first; four structural confluences; Papu-only memory.")
    import os
    try:
        memory = _papu_memory(os.environ.get("PAPU_MEMORY_PATH", ""))
    except Exception as exc:
        st.error(f"Papu memory unavailable: {type(exc).__name__}: {exc}")
        return
    try:
        qf_store = _readonly_quant_store(os.environ.get("TI_DATA_DIR", ""))
    except Exception as exc:
        st.error(f"Could not open the read-only Quant Forecast store: {type(exc).__name__}: {exc}")
        return
    try:
        qf_store.sync(min_gap_s=120)
        quant = read_quant_context(m, now_ms, qf_store=qf_store)
    except Exception as exc:
        st.error(f"Read-only Quant Forecast context unavailable: {type(exc).__name__}: {exc}")
        return

    graded = grade_due_calls(memory, m.spot.frames, now_ms)
    if graded:
        st.info(f"Independently graded {len(graded)} expired Papu call(s) against realized candles.")
    if quant["drift"]["flags"]:
        st.warning("Quant Forecast audit watch: " + "; ".join(quant["drift"]["flags"]))

    forecasts = quant["forecasts"]
    with st.expander("Quant Forecast path & read-only audits", expanded=False):
        for horizon in HORIZONS:
            forecast = forecasts[horizon]
            st.markdown(f"**{horizon}** · {'available' if forecast['available'] else 'unavailable'}")
            if forecast["available"]:
                st.json({
                    "scenario_a": forecast["scenario_a"],
                    "scenario_b": forecast["scenario_b_plan"],
                    "targets_and_PKT": forecast["targets"],
                    "velocity_ratio": forecast["velocity_ratio"],
                    "active_sigma_band": forecast["active_sigma_band"],
                    "step_breakdown": forecast["step_breakdown"],
                    "garch": forecast["garch"], "rv_ann": forecast["rv_ann"],
                    "iv_ann": forecast["iv_ann"], "iv_skew": forecast["iv_skew"],
                    "factor_attribution": forecast["factor_attribution"],
                })
            st.caption(f"Closed windows graded: {quant['audits'][horizon].get('windows', 0)} · "
                       f"prior verdict: {(quant['previous'][horizon] or {}).get('verdict', 'none')}")

    puzzles = _make_puzzles(m, forecasts, now_ms)
    for mode, title in (("SWING_1_2D", "Swing puzzle"), ("INTRADAY", "Intraday puzzle")):
        puzzle = puzzles[mode]
        with st.expander(f"{title} · {puzzle['aligned_pieces']} aligned / "
                         f"{puzzle['conflicting_pieces']} conflicting", expanded=False):
            for piece in puzzle["pieces"]:
                st.markdown(f"**{piece['label']}** · {piece['alignment']}")
                st.json(piece["evidence"])
            st.caption("Matched playbook: " + (puzzle["matched_playbook"] or "none"))

    scripts = build_scripts(now_ms, forecasts, puzzles)
    if not scripts:
        st.warning("No directional Quant Forecast path is currently available; Papu will not invent levels.")
    else:
        for script in scripts:
            _render_script(script)
        if st.button("Wake Papu · publish current scripts", type="primary"):
            published = []
            for script in scripts:
                polished, warning = polish_summary(script, api_key=gemini_api_key())
                if warning:
                    st.caption(warning)
                call_id = memory.add_call(polished)
                published.append(call_id)
            fingerprint = compact_market_fingerprint(m, forecasts, puzzles["SWING_1_2D"])
            previous = memory.observations(limit=1)
            changes = compare_observations(previous[0] if previous else None, fingerprint)
            memory.add_observation(now_ms, "ACTIVE_CALL",
                                   f"Published {len(published)} desk script(s): " + ", ".join(published),
                                   changes)
            st.success(f"Published {len(published)} immutable Papu call(s).")
            st.rerun()
        if st.button("Log SILENT_HOLD observation"):
            fingerprint = compact_market_fingerprint(m, forecasts, puzzles["SWING_1_2D"])
            previous = memory.observations(limit=1)
            changes = compare_observations(previous[0] if previous else None, fingerprint)
            memory.add_observation(now_ms, "SILENT_HOLD",
                                   "No new call; recorded the market facts that changed since Papu last woke.",
                                   changes)
            st.success("Silent-hold observation saved.")

    calls = memory.calls(limit=12)
    if calls:
        st.subheader("Papu call ledger")
        for call in calls:
            with st.expander(f"{call['horizon_mode']} · {call['primary_bias']} · {call['status']}"):
                st.write(call["script_summary"])
                st.write(call["phase_1_trap"])
                st.write(call["phase_2_trigger"])
                st.write(call["phase_3_landing"])
                st.json(call.get("outcome") or call.get("confluence") or {})
    observations = memory.observations(limit=10)
    if observations:
        with st.expander("Wake-up observations", expanded=False):
            for item in observations:
                st.markdown(f"**{item['observation_type']} · {item['observed_ms']}** — {item['summary']}")
                st.json(item.get("changes") or {})
    lessons = memory.lessons(limit=20)
    if lessons:
        with st.expander("Regime lessons", expanded=False):
            for lesson in lessons:
                st.write(f"{lesson['regime']} · weight {lesson['weight_delta']:.2f} · "
                         f"{lesson['lesson_text']}")
    playbooks = memory.list_playbooks()
    with st.expander(f"Equipped playbooks ({len(playbooks)})", expanded=False):
        for playbook in playbooks:
            st.markdown(f"**{playbook['title']}** · `{playbook['playbook_id']}`")
            st.write(playbook["setup_rule"])
            st.caption(f"Confirm: {playbook['confirmation']} · Fail: {playbook['failure_mode']}")
    _render_study(memory, now_ms)
