"""The pipeline: one call = one run. Transport-agnostic -- the same run_call()
drives run_local.py (mic), run_webrtc.py (browser) and server.py (real phone).

Two pipeline shapes, chosen per call (see settings.PIPELINE_CHOICES):

    cascade:     mic -> VAD/Smart Turn -> Sarvam STT -> LLM -> TTS -> speaker
    gemini_live: mic -> [VAD/Smart Turn] -> Gemini Live (hears, thinks, speaks) -> speaker

Both share the same prompt, tools, silence check, goodbye grace, transcript and
post-call summary. What differs is HOW a fixed line is spoken (say() below):
    cascade     -> TTSSpeakFrame: the exact text goes straight to TTS.
    gemini_live -> there is no TTS; Gemini is told to say the line. It may
                   reword it slightly -- that is a known trade-off of this mode.

Verified against the installed pipecat-ai==1.10.0 source:
- VAD lives on LLMUserAggregatorParams(vad_analyzer=...), not on the transport.
- Gemini Live with turns="gemini" emits no user-turn events, so the silence
  check and the goodbye grace cannot run in that mode (they need those events).
"""
from __future__ import annotations

import asyncio
import time

from loguru import logger

from vaani import postcall, services, store
from vaani.prompt import compile_system_prompt, opening_line
from vaani.settings import LIVE_MODEL_CHOICES, LIVE_VOICE_CHOICES, settings
from vaani.tenant import CallState, Lead, Tenant
from vaani.tools import build_tools

# Marks our own instructions to Gemini so they never show up as "the caller said".
CONTROL = "[CALL CONTROL - not the customer]"


def say_exactly(text: str) -> str:
    """The instruction Gemini Live gets for a fixed line."""
    return f"{CONTROL} Say exactly this line, word for word, nothing before or after: {text}"


async def run_call(
    transport,
    tenant: Tenant,
    state: CallState,
    sample_rate: int,
    telephony: bool = False,
    has_client_handshake: bool = True,
    handle_sigint: bool | None = None,
    llm_model: str | None = None,
    tts_provider: str | None = None,
    pipeline: str = "cascade",
    live_model: str | None = None,
    live_voice: str | None = None,
    turns: str = "local",
) -> CallState:
    """
    has_client_handshake: True for transports that fire on_client_connected
        (WebRTC, the Plivo websocket) -- the opening line waits for that
        event so it isn't spoken into a connection that isn't open yet.
        False for LocalAudioTransport (run_local.py), which has no such
        event -- the opening line is queued immediately instead.
    pipeline: "cascade" or "gemini_live".
    turns (gemini_live only): "local" = our VAD + Smart Turn, "gemini" = Gemini's VAD.
    """
    from pipecat.frames.frames import EndFrame, LLMMessagesAppendFrame, LLMRunFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.workers.runner import WorkerRunner
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )

    lead: Lead = state.lead
    live = pipeline == "gemini_live"
    system_prompt = compile_system_prompt(tenant, lead, realtime=live)
    opening_text = opening_line(tenant, lead)

    if live:
        live_model = live_model or LIVE_MODEL_CHOICES[0]
        live_voice = live_voice or LIVE_VOICE_CHOICES[0]
        llm = services.build_gemini_live(live_model, live_voice, turns)
        stt = tts = None
        # turns="gemini": no local VAD at all, so this is a clean test of Gemini's VAD.
        vad = services.build_vad() if turns == "local" else None
        config = {"pipeline": pipeline, "live_model": live_model, "voice": live_voice, "turns": turns}
    else:
        llm_model = llm_model or settings.llm_model
        tts_provider = tts_provider or settings.tts_provider
        stt = services.build_stt(tenant)
        llm = services.build_llm(llm_model)
        tts = services.build_tts(tenant, tts_provider)
        vad = services.build_vad()
        turns = "local"
        config = {"pipeline": pipeline, "llm_model": llm_model, "tts_provider": tts_provider, "turns": turns}
    turn_events = turns == "local"   # do we get user-turn events (needed by idle check + grace)?

    # Tools need `finish`, which needs `task`, which needs the aggregators,
    # which need the context -- so the context starts tool-less and gets
    # context.set_tools(...) once everything downstream exists.
    # Gemini Live speaks the opening as its first response to this seeded instruction.
    messages = [{"role": "system", "content": system_prompt}]
    if live:
        messages.append({"role": "user", "content": say_exactly(opening_text)})
    context = LLMContext(messages)
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad, user_idle_timeout=5.0),
    )

    if live:
        processors = [transport.input(), user_agg, llm, transport.output(), assistant_agg]
    else:
        processors = [transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]
    task = PipelineWorker(
        Pipeline(processors),
        params=PipelineParams(
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            enable_metrics=True,  # per-stage TTFB/latency in the logs
            enable_usage_metrics=True,  # token + character counts -> cost
        ),
    )

    async def say(text: str) -> None:
        """Speak a fixed line (opening, idle check, closing) in either pipeline."""
        if live:
            # Sent straight to Gemini (not through the context), so it never
            # appears in the transcript as something the caller said.
            await llm.queue_frame(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": say_exactly(text)}])
            )
        else:
            # No add_message: assistant_agg records spoken lines itself.
            await task.queue_frames([TTSSpeakFrame(text)])

    # Ending a call: speak the goodbye, then stay on the line for GRACE_SECONDS.
    # If the caller speaks in that time (or over the goodbye), the ending is
    # cancelled and the conversation continues -- like a person who hears
    # "ek minute, aur ek baat..." before putting the phone down.
    GRACE_SECONDS = 10.0
    _finished = {"done": False}
    _closing = {"pending": False, "spoken": False, "text": "", "cancellable": False,
                "timer": None, "asked_at": 0.0}

    async def _hang_up(after: float) -> None:
        await asyncio.sleep(after)
        if _closing["pending"]:
            _closing["pending"] = False
            state.log("hang_up")
            await task.queue_frames([EndFrame()])

    def _start_hangup_timer(after: float) -> None:
        if _closing["timer"]:
            _closing["timer"].cancel()
        _closing["timer"] = asyncio.create_task(_hang_up(after))

    def _cancel_ending() -> None:
        if _closing["timer"]:
            _closing["timer"].cancel()
        _closing.update(pending=False, timer=None)
        _finished["done"] = False
        state.ended_by = None
        state.end_reason = None
        state.log("end_cancelled")

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_done(aggregator, message):
        # The goodbye finished playing (not cut off): start the grace period.
        if not _closing["pending"] or message.interrupted:
            return
        content = message.content or ""
        if live:
            # Gemini may reword the goodbye, so we can't match the text. Accept the
            # first finished reply that starts at least 1 s after the goodbye was asked for.
            said_goodbye = bool(content.strip()) and time.time() - _closing["asked_at"] > 1.0
        else:
            said_goodbye = _closing["text"][:20] in content
        if said_goodbye:
            _start_hangup_timer(GRACE_SECONDS if turn_events else 3.0)

    async def finish(text: str, ended_by: str, reason: str) -> None:
        if _finished["done"]:
            return
        _finished["done"] = True
        state.ended_by = state.ended_by or ended_by
        state.end_reason = state.end_reason or reason
        # Only an end_call the agent chose can be undone by the caller speaking;
        # a do-not-call request or the time limit always ends the call.
        _closing.update(pending=True, text=text, asked_at=time.time(),
                        cancellable=(ended_by == "agent_end_call" and turn_events))
        if text and not _closing["spoken"]:
            _closing["spoken"] = True
            # Gemini Live: end_call / mark_dnc already handed the line over in the
            # tool result (see tools.py), so only the timeout closing is sent here.
            if not live or ended_by == "timeout":
                await say(text)
            _start_hangup_timer(30.0)  # safety net if the 'goodbye finished' event never fires
        else:
            # Nothing to say, or the goodbye was already said once earlier in the call.
            _start_hangup_timer(GRACE_SECONDS if text else 0.0)

    context.set_tools(build_tools(tenant, state, finish=finish, realtime=live))

    async def watchdog():
        max_s = tenant.agent.get("max_call_seconds", 300)
        await asyncio.sleep(max_s)
        state.log("watchdog_timeout", after_seconds=max_s)
        await finish(tenant.phrases.get("closing_timeout", ""), "timeout", "max_call_seconds")

    watchdog_task = asyncio.create_task(watchdog())

    async def speak_opening():
        if live:
            # Sends the context (prompt + tools + the opening instruction) to Gemini,
            # which answers it by speaking the opening line.
            await task.queue_frames([LLMRunFrame()])
        else:
            await say(opening_text)

    # Silence: if the caller says nothing for 5 s after the agent stops speaking,
    # check the line -- at most once per phrase in a row, reset when they speak.
    # Needs user-turn events, so it is OFF with turns="gemini".
    idle_lines = tenant.phrases.get("idle_check") or ["हेलो सर, क्या आप सुन पा रहे हैं?"]
    _idle = {"count": 0}

    @user_agg.event_handler("on_user_turn_idle")
    async def on_user_idle(aggregator):
        if _finished["done"] or _idle["count"] >= len(idle_lines):
            return
        line = idle_lines[_idle["count"]]
        _idle["count"] += 1
        state.log("idle_check", n=_idle["count"])
        await say(line)

    @user_agg.event_handler("on_user_turn_started")
    async def on_user_started(aggregator, strategy):
        _idle["count"] = 0
        if _closing["pending"] and _closing["cancellable"]:
            _cancel_ending()  # the caller still wants to talk

    if has_client_handshake:

        @transport.event_handler("on_client_connected")
        async def on_connected(transport, client):
            state.log("connected")
            await speak_opening()

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(transport, client):
            state.log("disconnected")
            if not _finished["done"]:
                state.ended_by = state.ended_by or (
                    "caller_hangup" if telephony else "client_disconnected"
                )
                _finished["done"] = True
            await task.cancel()

    state.started_at = state.started_at or time.time()
    state.log("config", **config)
    if live and not turn_events:
        logger.warning("turns=gemini: silence check and goodbye grace are OFF for this call")
    try:
        if not has_client_handshake:
            await speak_opening()
        # Ctrl+C ownership: a standalone script (run_local.py) lets Pipecat catch it.
        # Under a web server (uvicorn) the server must own it, or Pipecat steals
        # the signal and the server never exits.
        sigint = (not telephony) if handle_sigint is None else handle_sigint
        runner = WorkerRunner(handle_sigint=sigint)
        await runner.add_workers(task)
        await runner.run()
    finally:
        watchdog_task.cancel()
        state.ended_at = time.time()
        state.transcript = _transcript(context)
        try:
            state.extraction = await postcall.extract(tenant, state)
        except Exception as e:  # postcall must never break call teardown
            logger.warning(f"postcall extraction failed: {e}")
            state.extraction = None
        store.save_call(state)

    return state


def _transcript(context) -> list[dict]:
    out = []
    for m in context.get_messages():
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "system":
            continue
        content = m.get("content")
        if isinstance(content, str):
            if content.startswith(CONTROL):
                continue  # our own instruction to Gemini, not something the caller said
            if out and out[-1] == {"role": role, "content": content}:
                continue  # same line recorded twice back to back
            out.append({"role": role, "content": content})
    return out
