"""Live captions for the salesman: every finished sentence of the call (customer and
agent), translated into each viewer's own language and pushed over a WebSocket.

    bot.py (CaptionFeed observer) --publish()--> CaptionHub --send_json()--> sales page(s)

Pub/sub: the call does not know who is watching. A room with no viewers costs nothing
(no translation calls). One translation per sentence per distinct viewer language;
a viewer whose language matches the call's gets the original text.

No Pipecat imports here, so the tests can drive it with fakes.
"""
from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from typing import Awaitable, Callable

from loguru import logger

# (text, source, target, speaker_gender=None) -> translated text
Translate = Callable[..., Awaitable[str]]

SENTENCE_END = (".", "?", "!", "।", "॥")


async def _sarvam_translate(text: str, source: str, target: str, speaker_gender: str | None = None) -> str:
    from interpreter.sarvam import translate  # lazy: importing captions never touches the network

    return await translate(text, source, target, speaker_gender=speaker_gender)


class SentenceJoiner:
    """Joins text fragments into whole sentences. Gemini sends the agent's words in
    small pieces; a caption should be a sentence, and so should a translation."""

    def __init__(self) -> None:
        self._buf = ""

    def add(self, fragment: str) -> list[str]:
        """Add a fragment; return the sentences it completed (possibly none)."""
        self._buf += fragment
        done = []
        start = 0
        for i, ch in enumerate(self._buf):
            # A sentence ends at . ? ! । followed by a space or the end of the text,
            # so "2.5 mm" is not cut after "2.".
            if ch in SENTENCE_END and (i + 1 == len(self._buf) or self._buf[i + 1].isspace()):
                done.append(self._buf[start:i + 1].strip())
                start = i + 1
        self._buf = self._buf[start:]
        return [s for s in done if s]

    def flush(self) -> str:
        """Whatever is left (the agent stopped mid-sentence, or without punctuation)."""
        rest, self._buf = self._buf.strip(), ""
        return rest


def sarvam_gender(gender: str | None) -> str | None:
    """Our "male"/"female" -> Sarvam's "Male"/"Female" (Hindi grammar changes with it)."""
    return {"male": "Male", "female": "Female"}.get((gender or "").lower())


class CaptionHub:
    def __init__(self, translate: Translate = _sarvam_translate):
        self._translate = translate
        self._rooms: dict[str, dict[object, str]] = {}   # room -> {viewer websocket: language}
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def join(self, room: str, viewer, language: str) -> None:
        self._rooms.setdefault(room, {})[viewer] = language

    def leave(self, room: str, viewer) -> None:
        viewers = self._rooms.get(room)
        if viewers is not None:
            viewers.pop(viewer, None)
            if not viewers:
                del self._rooms[room]

    def viewers(self, room: str) -> int:
        return len(self._rooms.get(room, {}))

    async def publish(self, room: str, speaker: str, text: str, source_lang: str,
                      gender: str | None = None) -> dict:
        """Send one finished sentence to every viewer of the room, in their language.
        speaker: "customer" or "agent". gender: the speaker's, "Male"/"Female"/None.
        Returns what was shown, per language: {"hi-IN": {"text": ..., "ms": ...}} ({} if
        nobody is watching), so the call record can keep it."""
        text = text.strip()
        shown_by_language: dict = {}
        if not text or not self._rooms.get(room):
            return shown_by_language
        # One sentence at a time per room, so captions arrive in the order they were spoken.
        async with self._locks[room]:
            by_language: dict[str, list] = defaultdict(list)
            for viewer, language in list(self._rooms.get(room, {}).items()):
                by_language[language].append(viewer)
            for language, viewers in by_language.items():
                started = time.time()
                if language == source_lang:
                    shown = text
                else:
                    try:
                        shown = await self._translate(text, source_lang, language, speaker_gender=gender)
                    except Exception as e:  # a failed translation must not lose the caption
                        logger.warning(f"caption translation {source_lang}->{language} failed: {e}")
                        shown = text
                ms = int((time.time() - started) * 1000)
                shown_by_language[language] = {"text": shown, "ms": ms}
                message = {"type": "caption", "speaker": speaker, "text": shown,
                           "original": text, "source_lang": source_lang, "translate_ms": ms}
                for viewer in viewers:
                    try:
                        await viewer.send_json(message)
                    except Exception:  # closed tab, dropped Wi-Fi: forget this viewer only
                        self.leave(room, viewer)
                logger.info(f"caption [{room}] {speaker} {source_lang}->{language}: translate {ms} ms")
        return shown_by_language


hub = CaptionHub()   # one per server process; bot.py publishes, run_webrtc.py adds viewers
