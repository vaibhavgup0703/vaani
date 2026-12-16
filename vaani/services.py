"""STT / TTS / LLM / VAD factory -- the only file (besides bot.py and the
transport entrypoints) that imports Pipecat service classes, so a version
bump only ever means editing here.

Verified 2026-10-08 against the actually-installed pipecat-ai==1.10.0 in this
project's venv (D:\\Projects\\dynamic-outbound-voice-agent\\venv), by reading
the installed package source directly -- not guessed from older docs. Two
things changed from earlier Pipecat versions that matter here:

1. Sarvam's bulbul:v2 TTS model is deprecated and the API now rejects it.
   bulbul:v3 is the live model, with a different (larger) speaker list and
   no pitch/loudness control (temperature instead).
2. VAD is no longer attached to the transport. It's attached to the LLM
   *user context aggregator* via LLMUserAggregatorParams(vad_analyzer=...).
   See bot.py.
"""
from __future__ import annotations

from vaani.settings import settings
from vaani.tenant import Tenant


class ProviderError(RuntimeError):
    pass


def build_stt(tenant: Tenant):
    """Speech-to-text. Sarvam is the default; Deepgram is the fallback for A/B testing."""
    if settings.stt_provider == "sarvam":
        from pipecat.services.sarvam.stt import SarvamSTTService
        from pipecat.transcriptions.language import Language

        # Fixed to Hindi: auto-detect kept producing Marathi/Gujarati script.
        # Hindi mode still transcribes the English words dealers mix in.
        return SarvamSTTService(
            api_key=settings.sarvam_api_key,
            settings=SarvamSTTService.Settings(model=settings.sarvam_stt_model, language=Language.HI_IN),
        )
    elif settings.stt_provider == "deepgram":
        from pipecat.services.deepgram.stt import DeepgramSTTService
        from pipecat.transcriptions.language import Language

        keyterms = tenant.speech.get("stt_keyterms") or []
        return DeepgramSTTService(
            api_key=settings.deepgram_api_key,
            model="nova-3",
            settings=DeepgramSTTService.Settings(
                language=Language.MULTI,
                keyterms=keyterms or None,
            ),
        )
    raise ProviderError(f"unknown STT_PROVIDER: {settings.stt_provider!r}")


def build_tts(tenant: Tenant, provider: str | None = None):
    """Text-to-speech. Sarvam bulbul:v3 is the default; Cartesia is the quality benchmark."""
    provider = provider or settings.tts_provider
    if provider == "sarvam":
        from pipecat.services.sarvam.tts import SarvamTTSService
        from pipecat.transcriptions.language import Language

        voice = tenant.speech.get("tts_voice_sarvam") or "rahul"
        return SarvamTTSService(
            api_key=settings.sarvam_api_key,
            settings=SarvamTTSService.Settings(
                voice=voice,
                model=settings.sarvam_tts_model,
                language=Language.HI,
            ),
        )
    elif provider == "cartesia":
        from pipecat.services.cartesia.tts import CartesiaTTSService

        voice_id = tenant.speech.get("tts_voice_cartesia")
        if not voice_id:
            raise ProviderError(
                f"tenant {tenant.tenant_id!r} has no tts_voice_cartesia set in config.json"
            )
        from pipecat.transcriptions.language import Language

        return CartesiaTTSService(
            api_key=settings.cartesia_api_key,
            settings=CartesiaTTSService.Settings(
                voice=voice_id,
                model=settings.cartesia_tts_model,
                language=Language.HI,  # default is EN, which reads Hindi with an English accent
            ),
        )
    raise ProviderError(f"unknown TTS_PROVIDER: {provider!r}")


def _gemini_key() -> str:
    if not settings.gemini_api_key:
        raise ProviderError("GEMINI_API_KEY is not set in .env")
    return settings.gemini_api_key


def build_llm(model: str | None = None):
    """Text LLM for the cascade. 'gemini-*' models go to Google, everything else to OpenAI."""
    model = model or settings.llm_model
    if model.startswith("gemini-"):
        from pipecat.services.google.llm import GoogleLLMService

        return GoogleLLMService(
            api_key=_gemini_key(),
            settings=GoogleLLMService.Settings(
                model=model,
                temperature=0.4,
                # Room for short spoken replies plus a little thinking.
                max_tokens=400,
                # Thinking adds delay before the first word; keep it low for voice.
                thinking=GoogleLLMService.ThinkingConfig(thinking_level="low"),
            ),
        )

    from pipecat.services.openai.llm import OpenAILLMService

    from vaani.settings import LLM_KEY, OPENAI_MODEL_EXTRA

    kwargs = {"base_url": settings.llm_base_url} if settings.llm_base_url else {}
    return OpenAILLMService(
        api_key=LLM_KEY,
        **kwargs,
        settings=OpenAILLMService.Settings(
            model=model,
            temperature=0.4,
            max_completion_tokens=120,
            extra=dict(OPENAI_MODEL_EXTRA.get(model, {})),
        ),
    )


def build_gemini_live(model: str, voice: str, turns: str, language: str = "hi-IN"):
    """Gemini Live: one speech-to-speech model replaces STT + LLM + TTS.

    turns="local":  server-side VAD disabled -- our Silero VAD + Smart Turn decide
                    when the caller has finished and tell Gemini (activity_start/end).
    turns="gemini": Gemini's own VAD decides; Pipecat then gets no user-turn events.
    language: the caller's language (settings.LANGUAGES), e.g. "ta-IN". Gemini speaks it,
              and transcribes the caller with it as a hint.
    """
    from google.genai.types import AudioTranscriptionConfig
    from pipecat.services.google.gemini_live.llm import (
        ContextWindowCompressionParams,
        GeminiLiveLLMService,
        GeminiVADParams,
    )
    from pipecat.transcriptions.language import Language

    class GeminiLiveWithLanguageHint(GeminiLiveLLMService):
        """Pipecat 1.10 builds the transcription config with no language hint and does
        not let us pass one. Without it Gemini wrote Hindi as Spanish (25 Nov calls) and
        Tamil in Latin letters (test, 2 Dec). This overrides a PRIVATE Pipecat method:
        re-check it whenever pipecat-ai is upgraded."""

        async def _connection_task_handler(self, config):
            config.input_audio_transcription = AudioTranscriptionConfig(language_codes=[language])
            try:
                return await super()._connection_task_handler(config)
            except Exception as e:
                # Refused while connecting (quota used up, bad key). Pipecat 1.10 only logs this, and
                # the caller then hears silence until the time limit (213 s in a test, 16 Dec).
                if not self._disconnecting:
                    await self.push_error(error_msg=f"Gemini refused the connection: {e}", exception=e)

        # Has a Gemini session been opened with our prompt and tools yet?
        _prompt_session_opened = False

        async def _connect(self, session_resumption_handle=None):
            """Pipecat 1.10 connects once BEFORE our prompt and tools exist, then reconnects
            to send them. If that first, empty session has already handed out a resumption
            handle, the reconnect RESUMES it and Gemini keeps the empty setup: no prompt, no
            tools. First replies then saw 133-542 prompt tokens instead of ~2,200 (calls
            3be5ce632ba6 'invoice 86', 9e95e01ae076, 36e9de264d6c gemini-4: no end_call or
            mark_dnc). So never resume a session that was opened without our prompt;
            reconnects later in the call still resume. Overrides a PRIVATE Pipecat method:
            re-check it whenever pipecat-ai is upgraded."""
            if not self._prompt_session_opened:
                session_resumption_handle = self._session_resumption_handle = None
            if self._context:  # Pipecat's own test: the config gets the context's prompt + tools
                self._prompt_session_opened = True
            return await super()._connect(session_resumption_handle)

        @property
        def _is_gemini_3(self) -> bool:
            """Pipecat 1.10 predates Gemini 4: it looks for "gemini-3" in the model name and
            gives every other model its Gemini 2.5 code path, which never sends the nudge a
            3.x-style model needs before it speaks. Gemini 4 Live then stayed silent at the
            start of the call (11 Dec: first audio after 42 s, only once the caller spoke).
            Treat gemini-4 like 3.x. PRIVATE Pipecat property: re-check it on upgrade."""
            return super()._is_gemini_3 or "gemini-4" in str(self._settings.model)

    return GeminiLiveWithLanguageHint(
        api_key=_gemini_key(),
        # google-genai defaults to API "v1", which has no Live endpoint (HTTP 404).
        http_options={"api_version": "v1beta"},
        settings=GeminiLiveLLMService.Settings(
            model=f"models/{model}",
            voice=voice,
            language=Language(language),
            temperature=0.4,
            vad=GeminiVADParams(disabled=True) if turns == "local" else None,
            # Without compression an audio session ends at 15 minutes.
            context_window_compression=ContextWindowCompressionParams(enabled=True),
        ),
    )


def build_vad():
    """Silero VAD engine. Plug the result into LLMUserAggregatorParams(vad_analyzer=...)
    in bot.py -- NOT into the transport's TransportParams (that field doesn't
    exist in 1.10.0)."""
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams

    return SileroVADAnalyzer(params=VADParams(stop_secs=settings.vad_stop_secs))
