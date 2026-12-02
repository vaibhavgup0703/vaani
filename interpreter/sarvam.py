"""The three Sarvam REST calls the interpreter needs.

    stt()       speech -> text        (same language)
    translate() text   -> text        (language A -> language B)
    tts()       text   -> speech      (same language)

Plain HTTP requests: send JSON or a file, get JSON back. Docs (checked 2026-11-22):
    https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api.md
    https://docs.sarvam.ai/api-reference/text/translate-text.md
    https://docs.sarvam.ai/api-reference/text-to-speech/convert.md
"""
from __future__ import annotations

import base64

import httpx
from loguru import logger

from vaani.settings import settings

BASE_URL = "https://api.sarvam.ai"
STT_MODEL = "saaras:v4"
TTS_MODEL = "bulbul:v3"
TTS_SAMPLE_RATE = 24000

_client: httpx.AsyncClient | None = None


def _http() -> httpx.AsyncClient:
    """One shared connection pool for all calls (reusing connections saves ~100 ms each)."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=20.0,
            headers={"api-subscription-key": settings.sarvam_api_key},
        )
    return _client


async def stt(wav: bytes, language: str) -> str:
    """One turn of speech (WAV, max 30 s) -> text in the same language."""
    r = await _http().post(
        "/speech-to-text",
        files={"file": ("turn.wav", wav, "audio/wav")},
        data={"model": STT_MODEL, "mode": "transcribe", "language_code": language},
    )
    r.raise_for_status()
    return (r.json().get("transcript") or "").strip()


async def translate(text: str, source: str, target: str, speaker_gender: str | None = None) -> str:
    """Text from one language to another. Same language -> returned unchanged.

    mayura:v1 first (supports colloquial style, sounds less bookish);
    if it rejects the language pair, fall back to sarvam-translate:v1 (all 22 languages, formal only).
    """
    if source == target:
        return text
    body = {
        "input": text[:1000],
        "source_language_code": source,
        "target_language_code": target,
        "model": "mayura:v1",
        "mode": "modern-colloquial",
        "numerals_format": "international",  # keep "16 mm" as digits, never native numerals
    }
    if speaker_gender:
        body["speaker_gender"] = speaker_gender  # Hindi/Indic grammar changes with the speaker's gender
    r = await _http().post("/translate", json=body)
    if r.status_code in (400, 422):
        logger.warning(f"mayura rejected {source}->{target} ({r.status_code}), retrying with sarvam-translate")
        body.update(model="sarvam-translate:v1", mode="formal", input=text[:2000])
        r = await _http().post("/translate", json=body)
    r.raise_for_status()
    return r.json()["translated_text"]


async def tts(text: str, language: str, speaker: str) -> bytes:
    """Text -> WAV audio bytes in that language."""
    r = await _http().post(
        "/text-to-speech",
        json={
            "text": text[:2500],
            "language_code": language,
            "model": TTS_MODEL,
            "speaker": speaker,
            "speech_sample_rate": TTS_SAMPLE_RATE,
        },
    )
    r.raise_for_status()
    return base64.b64decode(r.json()["audios"][0])
