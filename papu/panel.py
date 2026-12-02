"""Minimal Streamlit screen for Papu's market path and study drop-zone."""
from __future__ import annotations

import os

import streamlit as st

from papu.analyst_brain import active_market_narrative, build_scripts
from papu.confluence_puzzle import synthesize
from papu.memory import PapuMemory
from papu.quant_reader import read_quant_context
from papu.self_trainer import (
    extract_video_id,
    fetch_youtube_transcript,
    study_user_material,
    transcribe_audio,
)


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
        "WEEKLY_1W": synthesize(m, forecasts, "WEEKLY", now_ms),
        "SWING_1_2D": synthesize(m, forecasts, "SWING", now_ms),
        "INTRADAY": synthesize(m, forecasts, "INTRADAY", now_ms),
    }


def _self_correction(memory) -> str | None:
    for call in memory.calls(limit=20):
        outcome = call.get("outcome") or {}
        if call.get("status") == "GRADED_MISSED" and not outcome.get("invalidation_held", True):
            mode = str(call.get("horizon_mode") or "prior").replace("_", " ").lower()
            level = outcome.get("invalidation_level")
            level_text = f"${float(level):,.2f}" if level is not None else "the hard invalidation"
            lesson = str(outcome.get("lesson") or "the prior read was invalidated.")
            return f"The prior {mode} read failed at {level_text}. {lesson}"
    return None


def _submit_dropzone(memory, now_ms: int, youtube_url: str, audio_file) -> None:
    from papu.analyst_brain import gemini_api_key

    if bool(youtube_url.strip()) == bool(audio_file):
        st.error("Choose one item: enter a YouTube URL or upload an audio file.")
        return
    try:
        if youtube_url.strip():
            video_id = extract_video_id(youtube_url)
            transcript = fetch_youtube_transcript(video_id)
            result = study_user_material(
                memory, transcript, f"YouTube study {video_id}", youtube_url.strip(),
                "youtube_url", now_ms,
            )
        else:
            suffix = str(audio_file.name).rsplit(".", 1)[-1].lower()
            mime_type = audio_file.type or {
                "mp3": "audio/mpeg",
                "wav": "audio/wav",
                "m4a": "audio/mp4",
                "ogg": "audio/ogg",
            }.get(suffix, "application/octet-stream")
            transcript = transcribe_audio(
                audio_file.getvalue(), audio_file.name, mime_type,
                api_key=gemini_api_key(),
            )
            result = study_user_material(
                memory, transcript, audio_file.name, audio_file.name,
                "audio_transcript", now_ms,
            )
    except Exception as exc:
        st.error(f"Papu could not study this item ({type(exc).__name__}): {exc}")
        return
    if result["kept"]:
        st.success("Papu kept one falsifiable quantitative rule.")
    else:
        st.info("No high-signal falsifiable rule found; the material was discarded.")


def render_papu_screen(m, now_ms: int) -> None:
    st.subheader("Papu's Active Market Script — Weekly + 1–2 Day Swing + Intraday Path")
    try:
        memory = _papu_memory(os.environ.get("PAPU_MEMORY_PATH", ""))
    except Exception as exc:
        st.error(f"Papu memory unavailable ({type(exc).__name__}): {exc}")
        memory = None

    scripts = []
    if memory is not None:
        try:
            qf_store = _readonly_quant_store(os.environ.get("TI_DATA_DIR", ""))
            qf_store.sync(min_gap_s=120)
            quant = read_quant_context(m, now_ms, qf_store=qf_store)
            forecasts = quant["forecasts"]
            puzzles = _make_puzzles(m, forecasts, now_ms)
            scripts = build_scripts(now_ms, forecasts, puzzles)
            st.text(active_market_narrative(scripts, _self_correction(memory)))
        except Exception as exc:
            st.error(f"Papu's market path is unavailable ({type(exc).__name__}): {exc}")
    else:
        st.text("Papu's market path is unavailable until memory can be opened.")

    st.subheader("Share a Video or Audio With Papu")
    with st.form("papu_dropzone", clear_on_submit=True):
        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=…",
        )
        audio_file = st.file_uploader(
            "Or upload an audio file",
            type=["mp3", "wav", "m4a", "ogg"],
        )
        submitted = st.form_submit_button("Study with Papu")
    if submitted and memory is not None:
        _submit_dropzone(memory, now_ms, youtube_url, audio_file)
