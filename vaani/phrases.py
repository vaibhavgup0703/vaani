"""Fixed lines (opening, goodbyes, silence checks) in the caller's language.

The tenant writes them once, in Hindi (tenants/<id>/config.json "phrases"). For a
caller in another language they are translated ONCE at call start, so Gemini Live can
say them word for word instead of translating on the fly. (2 Dec: in an English call
Gemini said the Hindi goodbye in Hindi.)

Goodbyes and silence checks do not depend on the lead, so they are cached per
tenant + language; the opening contains the shop name, so it is translated per call.
If translation fails, the Hindi lines are returned and Gemini is asked to say them in
the caller's language (the behaviour before this module).
"""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from loguru import logger

# (text, source, target, speaker_gender=None) -> translated text
Translate = Callable[..., Awaitable[str]]

SOURCE = "hi-IN"   # the language the tenant's phrases are written in
CLOSINGS = ("closing_success", "closing_generic", "closing_dnc", "closing_timeout")
_cache: dict[tuple[str, str], dict] = {}


async def _sarvam_translate(text: str, source: str, target: str, speaker_gender: str | None = None) -> str:
    from interpreter.sarvam import translate  # lazy: importing this module never touches the network

    return await translate(text, source, target, speaker_gender=speaker_gender)


async def localize(tenant_id: str, phrases: dict, opening: str, language: str,
                   gender: str | None = "Male", translate: Translate = _sarvam_translate
                   ) -> tuple[dict, str, bool]:
    """Return (phrases, opening, translated).

    translated=True: every fixed line is in `language` and can be said word for word.
    translated=False: Hindi caller (nothing to do) or translation failed (lines unchanged).
    gender: the agent's, for Indic grammar ("Male"/"Female").
    """
    if language == SOURCE:
        return phrases, opening, False
    key = (tenant_id, language)
    cached = _cache.get(key)
    closing_keys = [k for k in CLOSINGS if phrases.get(k)]
    idle = list(phrases.get("idle_check") or [])
    jobs = [translate(opening, SOURCE, language, speaker_gender=gender)]
    if cached is None:
        jobs += [translate(phrases[k], SOURCE, language, speaker_gender=gender) for k in closing_keys]
        jobs += [translate(line, SOURCE, language, speaker_gender=gender) for line in idle]
    try:
        results = await asyncio.gather(*jobs)   # all at once: ~1 s, not one second per line
    except Exception as e:  # network/API trouble must not stop the call
        logger.warning(f"fixed lines not translated to {language}: {e}")
        return phrases, opening, False
    if cached is None:
        cached = dict(zip(closing_keys, results[1:1 + len(closing_keys)]))
        cached["idle_check"] = list(results[1 + len(closing_keys):])
        _cache[key] = cached
    return {**phrases, **cached}, results[0], True
