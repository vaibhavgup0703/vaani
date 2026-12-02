"""Engine 2: Gemini Live Translate -- speech in, translated speech out, continuously.

No STT -> translate -> TTS chain and no turn detection: the model listens to a
continuous audio stream and speaks the translation a few seconds behind the
speaker (simultaneous interpretation, like at the UN). It can also return text
transcripts of what it heard and what it said; we use them for captions + log.

One session = ONE direction (one target language), so a call needs two:
    sales mic    -> session(target = customer's language) -> customer
    customer mic -> session(target = sales guy's language) -> sales guy

Docs (checked 2026-11-22): https://ai.google.dev/gemini-api/docs/live-api/live-translate
    input : raw 16-bit PCM, 16 kHz, mono, ~100 ms chunks
    output: raw 16-bit PCM, 24 kHz, mono
FREE TIER: Google may use the audio to improve its products -> test data only.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
from typing import Awaitable, Callable

from loguru import logger

import vaani.settings  # noqa: F401  -- importing it loads .env into os.environ

MODEL = "gemini-3.5-live-translate-preview"
INPUT_MIME = "audio/pcm;rate=16000"
OUTPUT_RATE = 24000

TextCallback = Callable[[str], Awaitable[None]]
AudioCallback = Callable[[bytes], Awaitable[None]]

_client = None


def _genai_client():
    """One shared client, created on first use (like the httpx client in sarvam.py)."""
    global _client
    if _client is None:
        from google import genai

        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        # Live Translate is a preview model served on v1beta (docs + ephemeral tokens require it).
        _client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    return _client


def base_code(language: str) -> str:
    """Our codes are 'ta-IN'; Gemini wants the plain language code 'ta'."""
    return language.split("-")[0]


class LiveTranslator:
    """One open Gemini session: audio chunks go in, callbacks fire as results stream back."""

    def __init__(self, target: str, on_input_text: TextCallback,
                 on_output_text: TextCallback, on_audio: AudioCallback):
        self.target = target
        self._on_input_text = on_input_text
        self._on_output_text = on_output_text
        self._on_audio = on_audio
        self._cm = None          # the "async with" context manager, kept open by hand
        self._session = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        from google.genai import types

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            input_audio_transcription=types.AudioTranscriptionConfig(),    # text of what it heard
            output_audio_transcription=types.AudioTranscriptionConfig(),   # text of what it said
            translation_config=types.TranslationConfig(
                target_language_code=base_code(self.target),
                # True: speech already in the target language is passed through, not silenced
                # (e.g. the customer says an English sentence to an English-hearing sales guy).
                echo_target_language=True,
            ),
        )
        # Same as `async with client.aio.live.connect(...) as session:`, but split in two
        # so the session stays open across many calls to send() until close().
        self._cm = _genai_client().aio.live.connect(model=MODEL, config=config)
        self._session = await self._cm.__aenter__()
        self._task = asyncio.create_task(self._receive_loop())

    async def send(self, pcm16k: bytes) -> None:
        """One ~100 ms chunk of microphone audio."""
        from google.genai import types

        await self._session.send_realtime_input(audio=types.Blob(data=pcm16k, mime_type=INPUT_MIME))

    async def _receive_loop(self) -> None:
        """Runs in the background for the whole session, handing results to the callbacks."""
        try:
            while True:
                got_any = False
                async for response in self._session.receive():   # ends at each turn_complete
                    got_any = True
                    sc = response.server_content
                    if not sc:
                        continue
                    if sc.input_transcription and sc.input_transcription.text:
                        await self._on_input_text(sc.input_transcription.text)
                    if sc.output_transcription and sc.output_transcription.text:
                        await self._on_output_text(sc.output_transcription.text)
                    if sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                await self._on_audio(part.inline_data.data)
                if not got_any:      # nothing at all: the connection has closed
                    break
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"gemini receive loop ended: {type(e).__name__}: {e}")

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        if self._cm:
            with contextlib.suppress(Exception):
                await self._cm.__aexit__(None, None, None)
        self._task = self._cm = self._session = None
