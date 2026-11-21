"""The pipeline: one call = one run. Transport-agnostic -- the same run_call()
drives run_local.py (mic), run_webrtc.py (browser) and server.py (real phone).

Verified 2026-10-08 against the installed pipecat-ai==1.10.0 source directly
(see services.py's docstring). Two load-bearing facts from that reading:

- VAD lives on LLMUserAggregatorParams(vad_analyzer=...), not on the transport.
- The opening line is spoken directly via TTSSpeakFrame, never routed through
  the LLM -- there's no reason to spend a model call composing a line that's
  already fixed per tenant+lead. Closings work the same way (tools.py).
"""
from __future__ import annotations

import asyncio
import time

from loguru import logger

from vaani import postcall, services, store
from vaani.prompt import compile_system_prompt, opening_line
from vaani.settings import settings
from vaani.tenant import CallState, Lead, Tenant
from vaani.tools import build_tools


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
) -> CallState:
    """
    has_client_handshake: True for transports that fire on_client_connected
        (WebRTC, the Plivo websocket) -- the opening line waits for that
        event so it isn't spoken into a connection that isn't open yet.
        False for LocalAudioTransport (run_local.py), which has no such
        event -- the opening line is queued immediately instead.
    """
    from pipecat.frames.frames import EndFrame, TTSSpeakFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.workers.runner import WorkerRunner
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )

    lead: Lead = state.lead
    llm_model = llm_model or settings.llm_model
    tts_provider = tts_provider or settings.tts_provider
    stt = services.build_stt(tenant)
    llm = services.build_llm(llm_model)
    tts = services.build_tts(tenant, tts_provider)
    vad = services.build_vad()

    system_prompt = compile_system_prompt(tenant, lead)
    opening_text = opening_line(tenant, lead)

    # Tools need `finish`, which needs `task`, which needs the aggregators,
    # which need the context -- so the context starts tool-less and gets
    # context.set_tools(...) once everything downstream exists.
    context = LLMContext([{"role": "system", "content": system_prompt}])
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad, user_idle_timeout=5.0),
    )

    pipeline = Pipeline(
        [transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]
    )
    task = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            enable_metrics=True,  # per-stage TTFB/latency in the logs
            enable_usage_metrics=True,  # token + character counts -> cost
        ),
    )

    # Ending a call: speak the goodbye, then stay on the line for GRACE_SECONDS.
    # If the caller speaks in that time (or over the goodbye), the ending is
    # cancelled and the conversation continues -- like a person who hears
    # "ek minute, aur ek baat..." before putting the phone down.
    GRACE_SECONDS = 10.0
    _finished = {"done": False}
    _closing = {"pending": False, "spoken": False, "text": "", "cancellable": False, "timer": None}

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
        # The goodbye itself finished playing (not the LLM turn that called
        # end_call, and not cut off): start the grace period.
        if (_closing["pending"] and not message.interrupted
                and _closing["text"][:20] in (message.content or "")):
            _start_hangup_timer(GRACE_SECONDS)

    async def finish(text: str, ended_by: str, reason: str) -> None:
        if _finished["done"]:
            return
        _finished["done"] = True
        state.ended_by = state.ended_by or ended_by
        state.end_reason = state.end_reason or reason
        # Only an end_call the agent chose can be undone by the caller speaking;
        # a do-not-call request or the time limit always ends the call.
        _closing.update(pending=True, text=text, cancellable=(ended_by == "agent_end_call"))
        if text and not _closing["spoken"]:
            # No add_message: assistant_agg records the spoken closing itself.
            _closing["spoken"] = True
            await task.queue_frames([TTSSpeakFrame(text)])
            _start_hangup_timer(30.0)  # safety net if the 'goodbye finished' event never fires
        else:
            # Nothing to say, or the goodbye was already said once earlier in the call.
            _start_hangup_timer(GRACE_SECONDS if text else 0.0)

    context.set_tools(build_tools(tenant, state, finish=finish))

    async def watchdog():
        max_s = tenant.agent.get("max_call_seconds", 300)
        await asyncio.sleep(max_s)
        state.log("watchdog_timeout", after_seconds=max_s)
        await finish(tenant.phrases.get("closing_timeout", ""), "timeout", "max_call_seconds")

    watchdog_task = asyncio.create_task(watchdog())

    async def speak_opening():
        # No add_message here: assistant_agg records spoken lines itself
        # (adding it by hand produced the opening twice in saved transcripts).
        await task.queue_frames([TTSSpeakFrame(opening_text)])

    # Silence: if the caller says nothing for 5 s after the agent stops speaking,
    # check the line -- at most once per phrase in a row, reset when they speak.
    idle_lines = tenant.phrases.get("idle_check") or ["हेलो सर, क्या आप सुन पा रहे हैं?"]
    _idle = {"count": 0}

    @user_agg.event_handler("on_user_turn_idle")
    async def on_user_idle(aggregator):
        if _finished["done"] or _idle["count"] >= len(idle_lines):
            return
        line = idle_lines[_idle["count"]]
        _idle["count"] += 1
        state.log("idle_check", n=_idle["count"])
        await task.queue_frames([TTSSpeakFrame(line)])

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
    state.log("config", llm_model=llm_model, tts_provider=tts_provider)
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
            if out and out[-1] == {"role": role, "content": content}:
                continue  # same line recorded twice back to back
            out.append({"role": role, "content": content})
    return out
