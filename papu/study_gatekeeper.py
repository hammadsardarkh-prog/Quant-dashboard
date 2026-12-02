"""Curates user-supplied study material without fetching or executing its contents."""
from __future__ import annotations

import re
from urllib.parse import urlparse


SOURCE_TYPES = ("youtube_url", "audio_transcript", "quantitative_note")

_MEASURES = re.compile(
    r"\d|price|close|high|low|volume|volatility|garch|liquidation|funding|"
    r"open interest|\boi\b|gamma|wall|sigma|median|percent|pct|basis points",
    re.IGNORECASE,
)
_CONDITIONS = re.compile(
    r"\b(at least|at most|above|below|over|under|within|exceed|cross|through|"
    r"after|before|reclaim|sweep|hold|close|touch|reject|break|expand|compress|"
    r"increase|decrease|rise|fall|remain|invalidat|fail|breach)\b|>=|<=|[<>]",
    re.IGNORECASE,
)
_OUTCOMES = re.compile(
    r"\b(reclaim|hold|close|rise|fall|break|reject|expand|compress|increase|"
    r"decrease|reach|remain|reverse|continue|squeeze|stabiliz)\w*\b",
    re.IGNORECASE,
)
_INVALIDATIONS = re.compile(
    r"\b(invalidat|fail|break|breach|accept|close|reclaim|exceed|below|above|"
    r"unless|otherwise|not)\w*\b|>=|<=|[<>]",
    re.IGNORECASE,
)


def is_falsifiable(card: dict) -> bool:
    """Require measurable setup, observable expected behavior, and explicit failure."""
    setup = str(card.get("setup_rule") or "")
    expected = str(card.get("confirmation") or "")
    invalidation = str(card.get("failure_mode") or "")
    return bool(
        _MEASURES.search(setup) and _CONDITIONS.search(setup)
        and _OUTCOMES.search(expected) and (_MEASURES.search(expected) or _CONDITIONS.search(expected))
        and _INVALIDATIONS.search(invalidation)
        and (_MEASURES.search(invalidation) or _CONDITIONS.search(invalidation))
    )


def review_card(card: dict) -> dict:
    reasons = []
    source_type = str(card.get("source_type") or "").strip().lower()
    if source_type not in SOURCE_TYPES:
        reasons.append("Source type must be YouTube URL, audio transcript, or quantitative note.")
    if not str(card.get("title") or "").strip():
        reasons.append("A title is required.")
    for key, label in (("setup_rule", "setup rule"), ("confirmation", "confirmation"),
                       ("failure_mode", "failure mode")):
        if not str(card.get(key) or "").strip():
            reasons.append(f"A {label} is required.")
    if not str(card.get("regime") or "").strip() or str(card.get("regime")).upper() == "UNSPECIFIED":
        reasons.append("A specific market regime is required.")
    if all(str(card.get(key) or "").strip()
           for key in ("setup_rule", "confirmation", "failure_mode")) and not is_falsifiable(card):
        reasons.append("The rule must use measurable setup, observable expected behavior, and explicit invalidation conditions.")
    try:
        confidence = float(card.get("confidence"))
    except (TypeError, ValueError):
        confidence = -1
    if not 0 <= confidence <= 1:
        reasons.append("Confidence must be between 0 and 1.")
    elif confidence < 0.55:
        reasons.append("Confidence below 0.55 requires more review.")
    source_ref = str(card.get("source_ref") or "").strip()
    if not source_ref:
        reasons.append("A source reference or transcript/note is required.")
    elif source_type == "youtube_url":
        parsed = urlparse(source_ref)
        if parsed.scheme != "https" or parsed.hostname not in (
                "youtube.com", "www.youtube.com", "youtu.be", "m.youtube.com"):
            reasons.append("YouTube references must be HTTPS links to a YouTube host.")
    status = "APPROVED" if not reasons else "NEEDS_REVIEW"
    return {"status": status, "reasons": reasons}


def submit_card(memory, card: dict, now_ms: int) -> tuple[str, dict]:
    prepared = {**card, "status": "PENDING", "created_ms": int(now_ms)}
    card_id = memory.add_study_card(prepared)
    review = review_card(prepared)
    memory.update_study_card(card_id, status=review["status"])
    return card_id, review


def submit_high_signal_card(memory, card: dict, now_ms: int) -> dict:
    """Keep approved study rules only; discard incomplete or non-falsifiable material."""
    card_id, review = submit_card(memory, card, now_ms)
    if review["status"] != "APPROVED":
        memory.delete_study_card(card_id)
        return {"kept": False, "id": None, **review}
    return {"kept": True, "id": card_id, **review}


def revise_card(memory, card_id: str, **fields) -> dict:
    changed = memory.update_study_card(card_id, **fields)
    if not changed:
        return {"updated": False, "status": None, "reasons": ["Study card was not found."]}
    card = next((item for item in memory.study_cards(limit=500) if item["id"] == card_id), None)
    review = review_card(card or {})
    memory.update_study_card(card_id, status=review["status"])
    return {"updated": True, **review}
