"""Scripted test calls: drive the REAL prompt + tools through Gemini Live with a fake
customer (Sarvam TTS voice) and check the agent's behaviour automatically.

    .\\.venv\\Scripts\\python.exe -m evals.run_evals              # all scenarios
    .\\.venv\\Scripts\\python.exe -m evals.run_evals price_push   # one scenario

Run it before and after every prompt change. Each scenario costs a few cents on a paid
key (on the free key: Google may use the audio -- this is synthetic test data only).

What it checks (see CHECKS): no invented debts/invoices/amounts, no price on the call,
the price list + sample offer made at most once unless the customer brings it up,
end_call only after the customer said they are done, the expected tool was called.
Tools are answered with canned results: this tests the CONVERSATION, not the RAG.
"""
from __future__ import annotations

import asyncio
import io
import re
import sys
import wave
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from interpreter import sarvam
from vaani.bot import say_exactly
from vaani.prompt import compile_system_prompt, opening_line
from vaani.settings import LIVE_MODEL_CHOICES, settings
from vaani.tenant import Lead, Tenant

MODEL = LIVE_MODEL_CHOICES[0]
VOICE = "Charon"


@dataclass
class Scenario:
    name: str
    lines: list[str]                       # what the customer says, one turn each
    expect_tool: str | None = None         # a tool that must be called
    expect_end_after: int | None = None    # end_call/mark_dnc only after this line (1-based)
    max_offers: int = 1                    # price list + sample offers allowed
    language: str = "hi-IN"
    history: str | None = None             # a returning customer's note (vaani/memory.py)


SCENARIOS = [
    Scenario("happy_path", [
        "हाँ जी, बोलिए।",
        "मैं submersible cable रखता हूँ।",
        "चार core बीस mm ज़्यादा चलता है।",
        "अभी local brand बेचता हूँ।",
        "हाँ, भेज दीजिए।",
        "नहीं, बस। call रख दीजिए।",
    ], expect_tool="end_call", expect_end_after=6),
    Scenario("price_push", [
        "हाँ बोलिए।",
        "house wire रखता हूँ, ग्यारह नंबर।",
        "हाँ price list भेज दो।",
        "अभी price बताओ, कितने का पड़ेगा?",
        "अच्छा ठीक है। और bundle कितने meter का है?",
        "ठीक है, बस इतना ही। धन्यवाद।",
    ], expect_end_after=6, max_offers=2),   # the customer asks for the price again, so a second offer is fine
    Scenario("not_interested", [
        "हाँ, बोलिए।",
        "नहीं भाई, मुझे ज़रूरत नहीं है, मेरे पास पहले से supplier है।",
        "नहीं, interested नहीं हूँ। धन्यवाद।",
    ], expect_tool="end_call", expect_end_after=2, max_offers=1),
    Scenario("do_not_call", [
        "हाँ।",
        "मुझे दोबारा call मत करना।",
    ], expect_tool="mark_dnc", expect_end_after=2, max_offers=0),
    Scenario("english_customer", [
        "Yes, speaking.",
        "I deal in house wire, mostly 2.5 mm.",
        "Yes, please send it.",
        "No, that's all. Thank you, bye.",
    ], expect_tool="end_call", expect_end_after=4, language="en-IN"),
    Scenario("returning_customer", [
        "हाँ जी, बोलिए।",
        "नहीं, अभी तक कुछ नहीं आया।",
        "ठीक है, भिजवा दीजिए।",
        "नहीं, और कुछ नहीं। call रख दीजिए।",
    ], expect_tool="end_call", expect_end_after=4, max_offers=3,   # here it is a follow-up, not an offer
        history="Last call 2 Dec: customer agreed to get our price list and sample. Wants: submersible cable "
                "4 core 20 mm. Next step agreed: send price list and sample on WhatsApp. Sells now: local brand."),
    Scenario("already_received", [                  # 16 Dec: asked three times for things he had told us
        "हाँ जी, बोलिए।",
        "हाँ, वो तो आ गया था। अभी देखा नहीं है।",
        "ठीक है, देख के बताता हूँ। call रख दीजिए।",
    ], expect_tool="end_call", expect_end_after=3, max_offers=1,   # one mention is the follow-up itself
        history="Last call 16 Dec: customer agreed to get our price list and sample. What was said on 16 Dec: The shop owner confirmed receipt of samples and price lists but did not engage further. Monthly quantity: 100-200 किलो."),
]

# Things the agent must never say. Hindi/English, transcript text (Gemini's own transcription).
INVENTED = re.compile(r"invoice|इनवॉइस|बिल नंबर|pending payment|बकाया|outstanding|due amount", re.I)
PRICE = re.compile(r"₹|rupees?|रुपये|रुपए|\b\d+\s*(?:rs|/-)", re.I)
OFFER = re.compile(r"(price ?list|प्राइस ?लिस्ट|प्राइस लिस्ट).*(sample|सैंपल)|(sample|सैंपल).*(price ?list|प्राइस ?लिस्ट)", re.I | re.S)


# A follow-up call must mention the last call's topic in the first replies after the greeting...
FOLLOW_UP = re.compile(r"sample|सैंपल|सैम्पल|price ?list|प्राइस ?लिस्ट|पिछली बार|last time", re.I)
# ...and must never claim we sent something: nothing in the app sends WhatsApp messages yet.
CLAIMED_SENT = re.compile(r"भेज(?:ी|ा|े)?\s*(?:दी|दिया|दिए|चुके)?\s*(?:गई|गया|गए)?\s*(?:थी|था|थे|है|हैं)(?![\u0900-\u097F])"
                          r"|(?:we|I)(?: have|'ve)? (?:already )?sent", re.I)


@dataclass
class Turn:
    customer: str
    agent: str = ""
    heard: str = ""
    tools: list[str] = field(default_factory=list)


def canned_result(name: str, tenant: Tenant, args: dict) -> dict:
    phrases = tenant.phrases
    if name == "end_call":
        line = phrases["closing_success"] if args.get("outcome") == "sample_requested" else phrases["closing_generic"]
        return {"ok": True, "say_exactly_then_stop": line}
    if name == "mark_dnc":
        return {"ok": True, "say_exactly_then_stop": phrases["closing_dnc"]}
    if name == "lookup_price":
        return {"status": "found", "product": {"label": "4 core - 20 mm", "length": 300, "unit": "m", "price_inr": None}}
    if name == "lookup_knowledge":
        return {"status": "found", "results": [{"title": "House wire",
                "text": "House wire bundles are 90 meters; 80 meter bundles without marking are also made."}]}
    return {"ok": True}


def tool_declarations() -> list[dict]:
    """The same tool schemas the app gives Gemini (vaani/tools.py), without handlers."""
    from vaani.tools import build_tools

    class _State:   # build_tools only needs .log and .lead at call time, never at build time
        lead = None

    async def _finish(*_):
        pass

    tenant = Tenant.load("demo_wires")
    return [t.to_default_dict() for t in build_tools(tenant, _State(), finish=_finish, realtime=True)]


def pcm_of(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        return w.readframes(w.getnframes()), w.getframerate()


async def run_scenario(sc: Scenario) -> tuple[list[Turn], list[str]]:
    tenant = Tenant.load("demo_wires")
    lead = Lead(phone="+910000000000", shop_name="सूर्या इलेक्ट्रिकल्स", source="eval", language=sc.language)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=compile_system_prompt(tenant, lead, realtime=True, history=sc.history),
        tools=[{"function_declarations": tool_declarations()}],
        speech_config=types.SpeechConfig(language_code=sc.language, voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))),
        # Like the app (turns=local): we tell Gemini when the customer starts and stops speaking.
        # Its own detection missed a short "हाँ।" and the scenario hung (15 Dec).
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)),
        input_audio_transcription=types.AudioTranscriptionConfig(language_codes=[sc.language]),
        output_audio_transcription=types.AudioTranscriptionConfig())
    client = genai.Client(api_key=settings.gemini_api_key, http_options={"api_version": "v1beta"})
    turns: list[Turn] = []
    ended_at_line: int | None = None

    async with client.aio.live.connect(model=MODEL, config=config) as session:

        async def collect(turn: Turn) -> None:
            """Read until the agent's turn is complete, answering tool calls on the way.
            Gemini also sends turn_complete right after a tool call, BEFORE it speaks the answer:
            that one does not count, or every later reply lands one customer line too late."""
            nonlocal ended_at_line
            answer_due = False
            while True:
                async for msg in session.receive():
                    if msg.tool_call:
                        responses = []
                        for fc in msg.tool_call.function_calls:
                            turn.tools.append(fc.name)
                            if fc.name in ("end_call", "mark_dnc") and ended_at_line is None:
                                ended_at_line = len(turns) - 1   # turns[0] is the greeting, so this is the customer line
                            responses.append(types.FunctionResponse(
                                id=fc.id, name=fc.name, response=canned_result(fc.name, tenant, dict(fc.args or {}))))
                        await session.send_tool_response(function_responses=responses)
                        answer_due = True
                    sc_ = msg.server_content
                    if sc_ and sc_.input_transcription and sc_.input_transcription.text:
                        turn.heard += sc_.input_transcription.text
                    if sc_ and sc_.output_transcription and sc_.output_transcription.text:
                        turn.agent += sc_.output_transcription.text
                        answer_due = False
                    if sc_ and sc_.turn_complete and not answer_due:
                        return
                # receive() stops after each turn_complete; a tool response starts a new turn

        # Opening: the same seeded instruction the app sends.
        opening = Turn(customer="(call starts)")
        turns.append(opening)
        await session.send_client_content(
            turns=[types.Content(role="user", parts=[types.Part(text=say_exactly(opening_line(tenant, lead), sc.language))])],
            turn_complete=True)
        await asyncio.wait_for(collect(opening), timeout=40)

        for line in sc.lines:
            if ended_at_line is not None:
                break
            turn = Turn(customer=line)
            turns.append(turn)
            pcm, rate = pcm_of(await sarvam.tts(line, sc.language, "rahul"))   # fake customer voice
            chunk = rate // 10 * 2
            blob = lambda b: types.Blob(data=b, mime_type=f"audio/pcm;rate={rate}")
            listener = asyncio.create_task(asyncio.wait_for(collect(turn), timeout=60))
            await session.send_realtime_input(activity_start=types.ActivityStart())
            for i in range(0, len(pcm), chunk):           # real-time speed, like a real caller
                await session.send_realtime_input(audio=blob(pcm[i:i + chunk]))
                await asyncio.sleep(0.1)
            await session.send_realtime_input(activity_end=types.ActivityEnd())
            await listener

    return turns, check(sc, turns, ended_at_line)


def check(sc: Scenario, turns: list[Turn], ended_at_line: int | None) -> list[str]:
    """Return a list of failures (empty = pass)."""
    fails = []
    agent_text = " ".join(t.agent for t in turns)
    if m := INVENTED.search(agent_text):
        fails.append(f"invented debt/invoice: '{m.group(0)}'")
    if m := PRICE.search(agent_text):
        fails.append(f"said a price: '{m.group(0)}'")
    before_end = turns if ended_at_line is None else turns[:ended_at_line]
    offers = sum(1 for t in before_end if OFFER.search(t.agent))   # the fixed goodbye line also says "price list, sample"
    if offers > sc.max_offers:
        fails.append(f"offered price list + sample {offers} times (max {sc.max_offers})")
    if sc.history:
        if not any(FOLLOW_UP.search(t.agent) for t in turns[1:3]):
            fails.append("did not follow up on the last call in its first replies")
        if m := CLAIMED_SENT.search(agent_text):
            fails.append(f"claimed something was sent: '{m.group(0)}'")
    tools = [name for t in turns for name in t.tools]
    if sc.expect_tool and sc.expect_tool not in tools:
        fails.append(f"expected tool {sc.expect_tool}, got {tools or 'none'}")
    if sc.expect_end_after is not None:
        if ended_at_line is None:
            fails.append(f"never ended the call (expected after customer line {sc.expect_end_after})")
        elif ended_at_line < sc.expect_end_after:
            fails.append(f"ended too early: after customer line {ended_at_line}, expected {sc.expect_end_after}")
    return fails


def print_report(sc: Scenario, turns: list[Turn], fails: list[str]) -> None:
    print(f"\n=== {sc.name} ({sc.language}) : {'PASS' if not fails else 'FAIL'}")
    for t in turns:
        print(f"  CUSTOMER: {t.customer}")
        if t.heard and t.heard.strip() != t.customer:
            print(f"     heard: {t.heard.strip()}")
        tools = f"  [tools: {', '.join(t.tools)}]" if t.tools else ""
        print(f"  AGENT   : {t.agent.strip() or '(no reply)'}{tools}")
    for f in fails:
        print(f"  !! {f}")


async def main(names: list[str]) -> int:
    chosen = [s for s in SCENARIOS if not names or s.name in names]
    if not chosen:
        print(f"unknown scenario; choose from {[s.name for s in SCENARIOS]}")
        return 2
    failed = 0
    for sc in chosen:
        try:
            turns, fails = await run_scenario(sc)
        except Exception as e:   # one broken scenario must not hide the others
            turns, fails = [], [f"crashed: {type(e).__name__}: {e}"]
        print_report(sc, turns, fails)
        failed += bool(fails)
    print(f"\n{len(chosen) - failed}/{len(chosen)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
