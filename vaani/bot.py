"""The pipeline: one call = one run. Transport-agnostic -- the same run_call()
drives run_local.py (mic), run_webrtc.py (browser) and server.py (real phone).

Two pipeline shapes, chosen per call (see settings.PIPELINE_CHOICES):

    cascade:     mic -> VAD/Smart Turn -> Sarvam STT -> LLM -> TTS -> speaker
    gemini_live: mic -> [VAD/Smart Turn] -> Gemini Live (hears, thinks, speaks) -> speaker

Both share the same prompt, tools, silence check, transcript and post-call
summary. What differs is HOW a fixed line is spoken (say() below):
    cascade     -> TTSSpeakFrame: the exact text goes straight to TTS.
    gemini_live -> there is no TTS; Gemini is told to say the line. It may
                   reword it slightly -- that is a known trade-off of this mode.

Verified against the installed pipecat-ai==1.10.0 source:
- VAD lives on LLMUserAggregatorParams(vad_analyzer=...), not on the transport.
- Gemini Live with turns="gemini" emits no user-turn events, so the silence
  check cannot run in that mode (it needs those events).
"""
from __future__ import annotations

import asyncio
import time

from loguru import logger

from vaani import phrases as fixed_lines
from vaani import db, memory, profiles, services, store
from vaani.prompt import opening_line
from vaani.settings import LANGUAGES, LIVE_MODEL_CHOICES, LIVE_VOICE_CHOICES, settings
from vaani.tenant import CallState, Lead, Tenant

# Marks our own instructions to Gemini so they never show up as "the caller said".
CONTROL = "[CALL CONTROL - not the customer]"
# Longest we wait for the customer's earlier calls before starting without them.
MEMORY_WAIT_S = 1.5


def say_exactly(text: str, language: str = "hi-IN") -> str:
    """The instruction Gemini Live gets for a fixed line. The tenant's fixed lines are
    written in Hindi; for any other caller language Gemini says them in that language."""
    if language == "hi-IN":
        return f"{CONTROL} Say exactly this line, word for word, nothing before or after: {text}"
    return (f"{CONTROL} Say this line in {LANGUAGES[language]}, keeping its meaning and tone, "
            f"nothing before or after: {text}")


async def _as_written(phrases: dict, opening: str) -> tuple[dict, str, bool]:
    """fixed_lines.localize()'s answer when the tenant already has the lines in this language."""
    return phrases, opening, True


async def _recall(tenant_id: str, phone: str) -> tuple[int, str | None]:
    """(earlier calls found, note for the prompt). (0, None) for a new customer, or when the
    database is off, slow or broken: the call then simply starts as a first call."""
    if not phone or not db.enabled():   # no phone: a website visitor, we do not know who it is
        return 0, None
    try:
        rows = await asyncio.wait_for(db.customer_history(tenant_id, phone), MEMORY_WAIT_S)
    except asyncio.TimeoutError:
        logger.warning(f"customer memory: no answer from the database in {MEMORY_WAIT_S} s, starting without it")
        return 0, None
    try:
        return len(rows), memory.memory_note(rows)
    except Exception as e:  # odd data in an old record must not stop the call
        logger.warning(f"customer memory: could not build the note: {type(e).__name__}: {e}")
        return len(rows), None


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
    room: str | None = None,
    on_failure=None,
) -> CallState:
    """
    has_client_handshake: True for transports that fire on_client_connected
        (WebRTC, the Plivo websocket) -- the opening line waits for that
        event so it isn't spoken into a connection that isn't open yet.
        False for LocalAudioTransport (run_local.py), which has no such
        event -- the opening line is queued immediately instead.
    pipeline: "cascade" or "gemini_live".
    turns (gemini_live only): "local" = our VAD + Smart Turn, "gemini" = Gemini's VAD.
    room: if set, every finished sentence (customer and agent) is published to the
        caption hub for that room, so a salesman's page can show live captions.
    on_failure: async function(error text), called when a service in the pipeline gives up
        (e.g. the Gemini quota is used up), so the caller is not left in silence.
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
    language = lead.language
    if not live and language != "hi-IN":
        raise ValueError(f"the cascade pipeline speaks Hindi only, not {language}")
    profile = profiles.get(tenant.profile)   # this tenant's prompt, tools and summary
    ready = tenant.phrases_by_language.get(language)   # fixed lines already written in the caller's language
    opening_text = opening_line(tenant, lead, ready)
    # Non-Hindi caller (Gemini Live): translate the tenant's Hindi fixed lines once, so
    # they can be said word for word. exact=False: Hindi, or translation failed.
    # The customer's earlier calls are read at the same time, so memory adds no extra wait.
    (phrases, opening_text, exact), (earlier_calls, note) = await asyncio.gather(
        _as_written(ready, opening_text) if ready else fixed_lines.localize(
            tenant.tenant_id, tenant.phrases, opening_text, language,
            gender="Male" if tenant.agent.get("gender") == "male" else "Female"),
        _recall(tenant.tenant_id, lead.phone))
    system_prompt = profile.compile_system_prompt(tenant, lead, realtime=live, history=note)

    def instruction(text: str) -> str:
        """The Gemini instruction for a fixed line: word for word if it is already in the
        caller's language, else "say this in <language>"."""
        return say_exactly(text) if exact else say_exactly(text, language)

    if live:
        live_model = live_model or LIVE_MODEL_CHOICES[0]
        live_voice = live_voice or LIVE_VOICE_CHOICES[0]
        llm = services.build_gemini_live(live_model, live_voice, turns, language)
        stt = tts = None
        # turns="gemini": no local VAD at all, so this is a clean test of Gemini's VAD.
        vad = services.build_vad() if turns == "local" else None
        config = {"pipeline": pipeline, "live_model": live_model, "voice": live_voice, "turns": turns,
                  "language": language, "fixed_lines_translated": exact}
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
        messages.append({"role": "user", "content": instruction(opening_text)})
    context = LLMContext(messages)
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad, user_idle_timeout=5.0),
    )

    if live:
        processors = [transport.input(), user_agg, llm, transport.output(), assistant_agg]
    else:
        processors = [transport.input(), stt, user_agg, llm, tts, transport.output(), assistant_agg]
    observers = [_caption_feed(room, language, state, customer_from=(stt, llm), agent_from=(tts, llm),
                               agent_gender=tenant.agent.get("gender"))] if room else []
    task = PipelineWorker(
        Pipeline(processors),
        observers=observers,
        enable_rtvi=False,  # else Pipecat sends its internal messages (metrics, model text) to the browser
        params=PipelineParams(
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            enable_metrics=True,  # per-stage TTFB/latency in the logs
            enable_usage_metrics=True,  # token + character counts -> cost
        ),
    )

    @task.event_handler("on_pipeline_error")
    async def on_pipeline_error(worker, frame):
        error = str(frame.error)[:300]
        state.log("pipeline_error", error=error)
        if on_failure:
            await on_failure(error)

    async def say(text: str) -> None:
        """Speak a fixed line (opening, idle check, closing) in either pipeline."""
        if live:
            # Sent straight to Gemini (not through the context), so it never
            # appears in the transcript as something the caller said.
            await llm.queue_frame(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": instruction(text)}])
            )
        else:
            # No add_message: assistant_agg records spoken lines itself.
            await task.queue_frames([TTSSpeakFrame(text)])

    # Ending a call: speak the goodbye, then hang up as soon as it has finished playing.
    # Once the goodbye starts the call is over: the caller speaking does not undo it.
    _finished = {"done": False}
    _closing = {"pending": False, "spoken": False, "text": "", "timer": None, "goodbye_started": False}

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

    @assistant_agg.event_handler("on_assistant_turn_started")
    async def on_assistant_started(aggregator):
        # A reply that STARTS after end_call is the goodbye. The reply that was already
        # playing when the agent called end_call is not (12:11 call: it was taken for
        # the goodbye, and we hung up before the real goodbye was spoken).
        if _closing["pending"]:
            _closing["goodbye_started"] = True

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def on_assistant_done(aggregator, message):
        # The goodbye finished playing (not cut off): hang up.
        if not _closing["pending"] or message.interrupted:
            return
        content = message.content or ""
        if live:
            # Gemini may reword the goodbye, so we can't match the text: accept the
            # first finished reply that started after end_call.
            said_goodbye = bool(content.strip()) and _closing["goodbye_started"]
        else:
            said_goodbye = _closing["text"][:20] in content
        if said_goodbye:
            _start_hangup_timer(0.5)   # goodbye finished playing: hang up now

    async def finish(text: str, ended_by: str, reason: str) -> None:
        if _finished["done"]:
            return
        _finished["done"] = True
        state.ended_by = state.ended_by or ended_by
        state.end_reason = state.end_reason or reason
        _closing.update(pending=True, text=text, goodbye_started=False)
        _cancel_no_reply()
        if text and not _closing["spoken"]:
            _closing["spoken"] = True
            # Gemini Live: end_call / mark_dnc already handed the line over in the
            # tool result (see tools.py), so only the timeout closing is sent here.
            if not live or ended_by == "timeout":
                await say(text)
            _start_hangup_timer(30.0)  # safety net if the 'goodbye finished' event never fires
        else:
            # Nothing to say, or the goodbye was already said once earlier in the call.
            _start_hangup_timer(0.0)

    context.set_tools(profile.build_tools(tenant, state, finish=finish, realtime=live, phrases=phrases))

    async def watchdog():
        max_s = tenant.agent.get("max_call_seconds", 300)
        await asyncio.sleep(max_s)
        state.log("watchdog_timeout", after_seconds=max_s)
        await finish(phrases.get("closing_timeout", ""), "timeout", "max_call_seconds")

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
    # Mid-call only: never once the goodbye has started. OFF with turns="gemini", which
    # has no user-turn events (there "idle" fired while the caller was talking).
    idle_lines = phrases.get("idle_check") or ["हेलो सर, क्या आप सुन पा रहे हैं?"]
    _idle = {"count": 0}

    @user_agg.event_handler("on_user_turn_idle")
    async def on_user_idle(aggregator):
        if not turn_events or _finished["done"] or _closing["pending"] or _idle["count"] >= len(idle_lines):
            return
        line = idle_lines[_idle["count"]]
        _idle["count"] += 1
        state.log("idle_check", n=_idle["count"])
        await say(line)

    @user_agg.event_handler("on_user_turn_started")
    async def on_user_started(aggregator, strategy):
        _idle["count"] = 0
        _cancel_no_reply()

    # No reply: if the agent has not started answering NO_REPLY_SECS after the caller
    # finished, nudge Gemini once. (11:55 call, 2 Dec: Gemini heard every word but never
    # replied, and each "hello" cancelled the pending reply.) If the session itself is
    # stuck the nudge will not be answered either -- the "no_reply_nudge" event in the
    # call record then tells us which case it was. Gemini Live + turns=local only.
    NO_REPLY_SECS = 5.0
    _no_reply = {"timer": None}

    def _cancel_no_reply() -> None:
        if _no_reply["timer"]:
            _no_reply["timer"].cancel()
            _no_reply["timer"] = None

    async def _nudge_after_silence() -> None:
        await asyncio.sleep(NO_REPLY_SECS)
        _no_reply["timer"] = None
        if _finished["done"] or _closing["pending"]:
            return
        state.log("no_reply_nudge", after_seconds=NO_REPLY_SECS)
        logger.warning(f"no reply {NO_REPLY_SECS:.0f} s after the caller finished: nudging Gemini")
        await llm.queue_frame(LLMMessagesAppendFrame(messages=[{"role": "user", "content":
            f"{CONTROL} The customer is waiting for your answer. Reply to their last message now, briefly."}]))

    if live and turn_events:

        @user_agg.event_handler("on_user_turn_stopped")
        async def on_user_stopped(aggregator, strategy, message):
            _cancel_no_reply()
            _no_reply["timer"] = asyncio.create_task(_nudge_after_silence())

        @assistant_agg.event_handler("on_assistant_turn_started")
        async def on_reply_started(aggregator):
            _cancel_no_reply()

        @llm.event_handler("on_function_calls_started")
        async def on_tool_started(service, function_calls):
            _cancel_no_reply()   # a tool (e.g. a 3 s knowledge lookup) is not "no reply"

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
    state.log("memory", calls=earlier_calls, note=note)   # exactly what the agent was told
    if live and not turn_events:
        logger.warning("turns=gemini: the silence check is OFF for this call")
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
        _cancel_no_reply()
        state.ended_at = time.time()
        state.transcript = _transcript(context)
        try:
            state.extraction = await profile.extract(tenant, state)
        except Exception as e:  # postcall must never break call teardown
            logger.warning(f"postcall extraction failed: {e}")
            state.extraction = None
        # Postgres first (if DATABASE_URL is set), then the JSON file, which is the fallback copy
        # and records whether the database save worked. db.save_call never raises.
        # A website visitor has no phone number, so no customer row: JSON only, in its own folder.
        if lead.phone and db.enabled():
            state.log("db_saved", ok=await db.save_call(tenant, state))
        store.save_call(state, None if lead.phone else settings.demo_calls_dir)

    return state


def _caption_feed(room: str, language: str, state: CallState, customer_from: tuple, agent_from: tuple,
                  agent_gender: str | None = None):
    """An observer (it watches frames, it never changes them) that publishes each finished
    sentence to the caption hub.

    customer_from: processors that transcribe the caller (cascade: STT; Gemini Live: the LLM,
        which pushes the caller's sentences UPSTREAM as TranscriptionFrames).
    agent_from: processors that produce the agent's spoken words (cascade: TTS; Gemini
        Live: the LLM, in small TTSTextFrame fragments that SentenceJoiner reassembles).
    Checking the frame's source matters: an observer sees a frame at every hop, and we
    want each sentence once. Every caption is also saved in the call record ("caption"
    events: speaker, original text, what each viewer language was shown, translate ms).
    """
    from pipecat.frames.frames import (
        LLMFullResponseEndFrame,
        TranscriptionFrame,
        TTSStoppedFrame,
        TTSTextFrame,
    )
    from pipecat.observers.base_observer import BaseObserver

    from vaani.captions import SentenceJoiner, hub, sarvam_gender

    genders = {"agent": sarvam_gender(agent_gender), "customer": sarvam_gender(state.lead.gender)}

    def made_by(source, processors) -> bool:
        return any(source is p for p in processors if p is not None)

    class CaptionFeed(BaseObserver):
        def __init__(self):
            super().__init__()
            self._agent = SentenceJoiner()
            self._tasks: set = set()   # keep references so pending publishes are not garbage-collected

        async def _publish_and_save(self, speaker: str, text: str) -> None:
            shown = await hub.publish(room, speaker, text, language, gender=genders[speaker])
            state.log("caption", speaker=speaker, text=text.strip(), shown=shown)

        def _publish(self, speaker: str, text: str) -> None:
            # Translation takes ~1 s: never make the call wait for a caption.
            t = asyncio.create_task(self._publish_and_save(speaker, text))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

        async def on_push_frame(self, data):
            frame, source = data.frame, data.source
            if isinstance(frame, TranscriptionFrame) and made_by(source, customer_from):
                self._publish("customer", frame.text)
            elif isinstance(frame, TTSTextFrame) and made_by(source, agent_from):
                text = frame.text if frame.includes_inter_frame_spaces else frame.text + " "
                for sentence in self._agent.add(text):
                    self._publish("agent", sentence)
            elif isinstance(frame, (TTSStoppedFrame, LLMFullResponseEndFrame)) and made_by(source, agent_from):
                rest = self._agent.flush()   # the agent finished (or was cut off) mid-sentence
                if rest:
                    self._publish("agent", rest)

    return CaptionFeed()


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
