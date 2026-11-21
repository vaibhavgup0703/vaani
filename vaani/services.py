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


def build_llm(model: str | None = None):
    from pipecat.services.openai.llm import OpenAILLMService

    from vaani.settings import LLM_KEY

    kwargs = {"base_url": settings.llm_base_url} if settings.llm_base_url else {}
    return OpenAILLMService(
        api_key=LLM_KEY,
        **kwargs,
        settings=OpenAILLMService.Settings(
            model=model or settings.llm_model,
            temperature=0.4,
            max_completion_tokens=120,
        ),
    )


def build_vad():
    """Silero VAD engine. Plug the result into LLMUserAggregatorParams(vad_analyzer=...)
    in bot.py -- NOT into the transport's TransportParams (that field doesn't
    exist in 1.10.0)."""
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams

    return SileroVADAnalyzer(params=VADParams(stop_secs=settings.vad_stop_secs))
