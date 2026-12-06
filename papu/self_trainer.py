"""Curated autonomous YouTube study and high-signal rule extraction for Papu."""
from __future__ import annotations

import html
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import httpx

from papu.analyst_brain import gemini_api_key
from papu.study_gatekeeper import submit_high_signal_card

LOGGER = logging.getLogger("papu.self_trainer")
HOUR_MS = 3_600_000
SELF_STUDY_INTERVAL_MS = 18 * HOUR_MS
MAX_RSS_BYTES = 1_000_000
MAX_SEARCH_PAGE_BYTES = 8_000_000
CURRICULUM = (
    {
        "topic": "Options put walls",
        "query": "Bitcoin options put wall dealer positioning quantitative analysis",
        "regime": "OPTIONS_PUT_WALL",
    },
    {
        "topic": "BTC liquidation cascades",
        "query": "Bitcoin liquidation cascade quantitative analysis open interest",
        "regime": "BTC_LIQUIDATION_CASCADE",
    },
    {
        "topic": "Dealer gamma walls",
        "query": "dealer gamma walls options quantitative trading",
        "regime": "DEALER_GAMMA_WALL",
    },
    {
        "topic": "Sigma volatility cones",
        "query": "Bitcoin sigma volatility cone quantitative forecasting",
        "regime": "SIGMA_VOLATILITY_CONE",
    },
    {
        "topic": "Long/Short crowding",
        "query": "Bitcoin long short ratio open interest funding crowding quantitative study",
        "regime": "LONG_SHORT_CROWDING",
    },
)
_VIDEO_RENDERER = re.compile(
    r'"videoRenderer":\{.*?"videoId":"([\w-]{11})".*?'
    r'"title":\{"runs":\[\{"text":"((?:\\.|[^"\\])*)"',
    re.DOTALL,
)


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=15.0,
        headers={"User-Agent": "PapuQuantResearch/1.0 (+https://www.youtube.com)"},
        follow_redirects=True,
    )


def search_youtube_videos(topic: dict, client: httpx.Client | None = None,
                          limit: int = 3) -> list[dict]:
    """Search YouTube only with a query selected from the fixed curriculum."""
    owned_client = client is None
    http = client or _client()
    query = str(topic["query"])
    try:
        videos = []
        try:
            rss = http.get(
                "https://www.youtube.com/feeds/videos.xml?search_query=" + quote_plus(query)
            )
            rss.raise_for_status()
            rss_text = rss.text
            if (len(rss.content) > MAX_RSS_BYTES
                    or "<!DOCTYPE" in rss_text.upper()
                    or "<!ENTITY" in rss_text.upper()):
                root = None
            else:
                root = ET.fromstring(rss_text)
        except (httpx.HTTPError, ET.ParseError):
            root = None
        if root is not None:
            ns = {"atom": "http://www.w3.org/2005/Atom",
                  "yt": "http://www.youtube.com/xml/schemas/2015"}
            for entry in root.findall("atom:entry", ns):
                video_id = entry.findtext("yt:videoId", namespaces=ns)
                title = entry.findtext("atom:title", namespaces=ns)
                if video_id and title:
                    videos.append({
                        "video_id": video_id,
                        "title": title,
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                    })
        if videos:
            return videos[:max(1, limit)]

        response = http.get(
            "https://www.youtube.com/results?search_query=" + quote_plus(query)
        )
        response.raise_for_status()
        if len(response.content) > MAX_SEARCH_PAGE_BYTES:
            return []
        found = []
        for match in _VIDEO_RENDERER.finditer(response.text):
            video_id, encoded_title = match.groups()
            try:
                title = json.loads(f'"{encoded_title}"')
            except json.JSONDecodeError:
                title = encoded_title
            found.append({
                "video_id": video_id,
                "title": html.unescape(title),
                "url": f"https://www.youtube.com/watch?v={video_id}",
            })
            if len(found) >= max(1, limit):
                break
        return found
    finally:
        if owned_client:
            http.close()


def extract_video_id(url: str) -> str:
    """Validate a YouTube URL and return its video identifier."""
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(str(url).strip())
    if parsed.scheme != "https" or parsed.hostname not in (
            "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        raise ValueError("Use an HTTPS YouTube watch, short, or youtu.be URL.")
    if parsed.hostname == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    else:
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    if not re.fullmatch(r"[\w-]{11}", video_id):
        raise ValueError("The YouTube URL does not contain a valid video ID.")
    return video_id


def fetch_youtube_transcript(video_id: str) -> str:
    """Fetch captions with youtube-transcript-api, supporting its current and legacy APIs."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError as exc:
        raise RuntimeError(
            "YouTube captions require the optional youtube-transcript-api package."
        ) from exc
    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):
        transcript = api.fetch(video_id)
        segments = getattr(transcript, "snippets", transcript)
        return " ".join(
            str(getattr(segment, "text", segment.get("text", "") if isinstance(segment, dict) else ""))
            for segment in segments
        ).strip()
    return " ".join(
        str(segment.get("text") or "")
        for segment in YouTubeTranscriptApi.get_transcript(video_id)
    ).strip()


def fetch_youtube_transcript_http(video_id: str, client: httpx.Client | None = None) -> str:
    """Use YouTube's public watch-page caption track when the transcript package cannot."""
    owned_client = client is None
    http = client or _client()
    try:
        response = http.get(f"https://www.youtube.com/watch?v={video_id}")
        response.raise_for_status()
        if len(response.content) > MAX_SEARCH_PAGE_BYTES:
            raise RuntimeError("YouTube watch page exceeded the size limit.")
        match = re.search(r'"baseUrl":"((?:\\.|[^"\\])+)"', response.text)
        if not match:
            raise RuntimeError("YouTube did not expose a caption track.")
        caption_url = json.loads(f'"{match.group(1)}"')
        captions = http.get(caption_url)
        captions.raise_for_status()
        if len(captions.content) > MAX_RSS_BYTES:
            raise RuntimeError("YouTube captions exceeded the size limit.")
        root = ET.fromstring(captions.text)
        transcript = " ".join(html.unescape(node.text or "") for node in root.iter("text"))
        if not transcript.strip():
            raise RuntimeError("YouTube returned an empty caption track.")
        return transcript.strip()
    finally:
        if owned_client:
            http.close()


def transcribe_youtube_video(url: str, api_key: str | None = None) -> str:
    """Ask Gemini to study a YouTube video directly when public captions are unavailable."""
    key = api_key or gemini_api_key()
    if not key:
        raise RuntimeError("YouTube video fallback needs PAPU_GEMINI_API_KEY or GEMINI_API_KEY.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("YouTube video fallback requires the optional google-genai package.") from exc
    client = genai.Client(api_key=key)
    prompt = (
        "Study this quantitative trading video and return a faithful transcript of its spoken analysis. "
        "Do not add a summary, infer missing words, or invent a trading rule."
    )
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt, types.Part.from_uri(file_uri=url, mime_type="video/mp4")],
        )
    except Exception:
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=f"{prompt}\nYouTube video: {url}"
        )
    transcript = str(getattr(response, "text", "") or "").strip()
    if not transcript:
        raise RuntimeError("Gemini returned an empty YouTube video transcript.")
    return transcript


def fetch_youtube_study_transcript(video_id: str, url: str | None = None,
                                   api_key: str | None = None) -> str:
    """Try captions first, then HTTP caption metadata, then Gemini's direct video input."""
    video_url = url or f"https://www.youtube.com/watch?v={video_id}"
    failures = []
    for fetch in (lambda: fetch_youtube_transcript(video_id),
                  lambda: fetch_youtube_transcript_http(video_id)):
        try:
            transcript = fetch()
            if transcript:
                return transcript
        except Exception as exc:
            failures.append(type(exc).__name__)
    try:
        return transcribe_youtube_video(video_url, api_key=api_key)
    except Exception as exc:
        details = ", ".join(failures) or "no captions"
        raise RuntimeError(f"YouTube captions failed ({details}) and Gemini fallback failed: {exc}") from exc


def _sentences(transcript: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", transcript)
            if len(part.strip()) >= 20]


def _fallback_rule(transcript: str, topic: dict, title: str, source_ref: str) -> dict | None:
    """Extract only explicit if/then/failure statements when no model key is configured."""
    sentences = _sentences(transcript[:30_000])
    setup = next((sentence for sentence in sentences
                  if re.search(r"\b(if|when|after|once)\b", sentence, re.I)
                  and re.search(r"\d|above|below|within|at least|exceed|cross", sentence, re.I)),
                 None)
    expected = next((sentence for sentence in sentences
                     if re.search(r"\b(then|will|should|expect)\b", sentence, re.I)
                     and re.search(r"\b(reclaim|hold|close|rise|fall|break|reject|expand|"
                                   r"compress|increase|decrease|reverse|continue)\w*\b",
                                   sentence, re.I)),
                    None)
    invalidation = next((sentence for sentence in sentences
                         if re.search(r"\b(invalidat|fail|unless|breach|otherwise)\w*\b",
                                      sentence, re.I)
                         and re.search(r"\d|price|close|above|below|wall", sentence, re.I)),
                        None)
    if not all((setup, expected, invalidation)):
        return None
    return {
        "source_type": "youtube_url" if "youtube.com/" in source_ref or "youtu.be/" in source_ref
                       else "audio_transcript",
        "source_ref": source_ref,
        "title": title or topic["topic"],
        "regime": topic["regime"],
        "setup_rule": setup,
        "confirmation": expected,
        "failure_mode": invalidation,
        "confidence": 0.7,
    }


def _parse_model_json(text: str) -> dict | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, dict) else None


def distill_transcript(transcript: str, topic: dict, title: str, source_ref: str,
                       api_key: str | None = None) -> dict | None:
    """Distill one falsifiable rule; use literal transcript conditions without Gemini."""
    key = api_key or gemini_api_key()
    if not key:
        return _fallback_rule(transcript, topic, title, source_ref)
    try:
        from google import genai
        client = genai.Client(api_key=key)
        prompt = (
            "Extract at most ONE falsifiable quantitative trading rule from this transcript. "
            "Only use these fields: title, regime, setup_rule, confirmation, failure_mode, confidence. "
            "setup_rule must be the measurable Setup, confirmation the observable Expected Behavior, "
            "failure_mode the explicit Invalidation, regime must match the supplied curriculum regime. "
            "Include concrete thresholds/timing when the transcript supplies them; do not invent facts. "
            "Return JSON only. If the transcript has no measurable setup, expected outcome, and "
            "invalidation, return {\"discard\": true}.\n"
            f"Curriculum topic: {topic['topic']}\nRegime: {topic['regime']}\n"
            f"Title: {title}\nTranscript:\n{transcript[:30_000]}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        result = _parse_model_json(str(getattr(response, "text", "") or ""))
        if not result or result.get("discard"):
            return None
        return {
            "source_type": "youtube_url" if "youtube.com/" in source_ref or "youtu.be/" in source_ref
                           else "audio_transcript",
            "source_ref": source_ref,
            "title": str(result.get("title") or title or topic["topic"]),
            "regime": topic["regime"],
            "setup_rule": str(result.get("setup_rule") or ""),
            "confirmation": str(result.get("confirmation") or ""),
            "failure_mode": str(result.get("failure_mode") or ""),
            "confidence": float(result.get("confidence", 0.7)),
        }
    except (ImportError, ValueError, TypeError, json.JSONDecodeError) as exc:
        LOGGER.warning("Gemini study distillation failed (%s); trying literal transcript rules.",
                       type(exc).__name__)
    except Exception as exc:
        LOGGER.warning("Gemini study distillation failed (%s); trying literal transcript rules.",
                       type(exc).__name__)
    return _fallback_rule(transcript, topic, title, source_ref)


def transcribe_audio(audio: bytes, filename: str, mime_type: str,
                     api_key: str | None = None) -> str:
    """Transcribe and extract the audible words from one user-provided audio file."""
    key = api_key or gemini_api_key()
    if not key:
        raise RuntimeError("Audio transcription needs PAPU_GEMINI_API_KEY or GEMINI_API_KEY.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("Audio transcription requires the optional google-genai package.") from exc
    client = genai.Client(api_key=key)
    prompt = (
        f"Transcribe this trading-study audio file ({filename}) accurately. Return only the "
        "spoken transcript; do not infer missing words, add analysis, or create a trading rule."
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[prompt, types.Part.from_bytes(data=audio, mime_type=mime_type)],
    )
    transcript = str(getattr(response, "text", "") or "").strip()
    if not transcript:
        raise RuntimeError("Gemini returned an empty audio transcript.")
    return transcript


def _curriculum_topic(memory, requested_topic: dict | None = None) -> dict:
    if requested_topic is not None:
        if requested_topic not in CURRICULUM:
            raise ValueError("Study topics must come from Papu's curated curriculum.")
        return requested_topic
    index = int(memory.get_state("self_study_topic_index", "0") or "0") % len(CURRICULUM)
    memory.set_state("self_study_topic_index", str((index + 1) % len(CURRICULUM)))
    return CURRICULUM[index]


def run_self_study(memory, now_ms: int | None = None, topic: dict | None = None,
                   search=None, transcript_fetcher=None, distiller=None,
                   max_videos: int = 2) -> dict:
    """Search one curriculum topic, study new captions, and retain approved rules only."""
    current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    selected = _curriculum_topic(memory, topic)
    search = search or search_youtube_videos
    transcript_fetcher = transcript_fetcher or fetch_youtube_study_transcript
    distiller = distiller or distill_transcript
    result = {"topic": selected["topic"], "studied": 0, "kept": [], "discarded": [],
              "errors": []}
    try:
        videos = search(selected, limit=max(1, min(int(max_videos), 5)))
    except Exception as exc:
        LOGGER.warning("YouTube search failed for %s (%s).", selected["topic"], type(exc).__name__)
        result["errors"].append(f"YouTube search failed: {type(exc).__name__}")
        return result
    for video in videos:
        video_id = str(video.get("video_id") or "")
        if not re.fullmatch(r"[\w-]{11}", video_id):
            continue
        state_key = f"studied_video:{video_id}"
        if memory.get_state(state_key):
            continue
        source_ref = str(video.get("url") or f"https://www.youtube.com/watch?v={video_id}")
        try:
            transcript = transcript_fetcher(video_id)
            if not transcript:
                raise ValueError("No transcript was available.")
            rule = distiller(transcript, selected, str(video.get("title") or ""),
                             source_ref)
            result["studied"] += 1
            memory.set_state(state_key, str(current_ms))
            if rule is None:
                result["discarded"].append(source_ref)
                continue
            rule["source_type"] = "youtube_url"
            rule["source_ref"] = source_ref
            rule["regime"] = selected["regime"]
            outcome = submit_high_signal_card(memory, rule, current_ms)
            if outcome["kept"]:
                result["kept"].append(outcome["id"])
            else:
                result["discarded"].append(source_ref)
        except Exception as exc:
            LOGGER.warning("Could not study %s (%s).", source_ref, type(exc).__name__)
            result["errors"].append(f"{source_ref}: {type(exc).__name__}")
    return result


def run_if_due(memory, now_ms: int | None = None,
               interval_ms: int = SELF_STUDY_INTERVAL_MS, **kwargs) -> dict:
    """Attempt self-study no more often than the configured 12–24 hour cadence."""
    current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    last_ms = int(memory.get_state("last_self_study_ms", "0") or "0")
    if current_ms - last_ms < int(interval_ms):
        return {"due": False, "next_due_ms": last_ms + int(interval_ms)}
    memory.set_state("last_self_study_ms", str(current_ms))
    result = run_self_study(memory, now_ms=current_ms, **kwargs)
    return {"due": True, **result}


def study_user_material(memory, transcript: str, title: str, source_ref: str,
                        source_type: str, now_ms: int,
                        topic: dict | None = None, api_key: str | None = None) -> dict:
    """Gate one uploaded/transcribed item and discard it unless a strong rule survives."""
    selected = topic or next(
        (item for item in CURRICULUM
         if any(term in f"{title} {transcript[:500]}".lower()
                for term in item["topic"].lower().split()[:2])),
        CURRICULUM[0],
    )
    rule = distill_transcript(
        transcript, selected, title, source_ref, api_key=api_key
    )
    if rule is None:
        return {"kept": False, "id": None,
                "reasons": ["No falsifiable quantitative rule was found; material discarded."]}
    rule["source_type"] = source_type
    rule["source_ref"] = source_ref
    rule["regime"] = selected["regime"]
    result = submit_high_signal_card(memory, rule, int(now_ms))
    if not result["kept"]:
        result["reasons"] = ["Rule did not pass the falsifiability gate; material discarded.",
                             *result["reasons"]]
    return result
