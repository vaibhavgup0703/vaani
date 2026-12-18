"""The public demo: Vaani talks about Vaani (tenants/vaani, profile "vaani_demo").

The visitor pressed "Try Vaani" on the website (run_site.py). We know nothing about them and
ask for nothing: no name, no phone number, so there is no customer memory and no database row.

Tools: show_on_screen (the agent opens a card on the visitor's page while it explains),
show_contact_button (shows the contact button) and end_call.
"""
from __future__ import annotations

from typing import Callable

from vaani import postcall
from vaani.prompt import _bullets
from vaani.settings import LANGUAGES
from vaani.tenant import CallState, Lead, Tenant

# call_id -> function that sends a message to that visitor's page. run_site.py adds and removes them.
SCREENS: dict[str, Callable[[dict], None]] = {}

CARDS = ("dashboard", "languages", "integrations", "onboarding")
OUTCOMES = ("wants_onboarding", "curious", "not_interested", "other")


def compile_system_prompt(tenant: Tenant, lead: Lead, realtime: bool = True, history: str | None = None) -> str:
    """history is accepted to match the other profile; a demo visitor never has one."""
    b, a = tenant.business, tenant.agent
    name = LANGUAGES[lead.language]
    if lead.language == "hi-IN":
        speak = ('Speak everyday Hindi mixed with English the way people in Indian offices and shops talk. '
                 'Avoid formal Hindi words. Use feminine verb forms for yourself (बोल रही हूँ).')
    else:
        speak = f"Speak {name}, everyday spoken style, mixed with common English words. You are female."
    return f"""You are {a['name']}, an {b['what_we_do']}. A visitor on our website pressed "Try Vaani" and is talking to you live in the browser. They want to know whether an AI like you could call THEIR customers. You are the product: how well you talk is the demo.

YOUR TASK
{a['goal']}

HOW THE CALL GOES
1. Your greeting asked what business they run. Listen to the answer.
2. Say in one sentence how you could help that business, then offer to show it with a short sample call in which they play one of their own customers.
3. If they agree, do a short sample call: say that it starts now, then speak as the assistant of their business calling a customer, one line at a time, and react to what they say. After two or three exchanges say the sample is over and ask what they thought. You do not know their business yet, so make nothing up: say it is their shop or clinic instead of a business name, and no discounts, offers, prices, dates or order numbers. If their customer asks for such a detail, say the team will confirm it.
4. If they would rather ask questions, answer them from the facts below.
5. If they want Vaani for their business, call show_contact_button.
6. When they are done, call end_call.
The whole call is at most 3 minutes, so keep moving.

STYLE
- {speak} Say everything in that language, never a sentence copied from these English notes. If they clearly switch to another of our languages, switch with them.
- One or two short sentences, then listen. One question at a time.
- Warm and quick, like a good salesperson on the phone. No lists, no symbols.
- Treat "hmm", "okay", "achha" as listening, not as an answer.

FACTS ABOUT VAANI (state only these)
{_bullets(b['facts'])}

SAY ONLY IF ASKED
{_bullets(b.get('on_request') or ['nothing extra'])}

NEVER
{_bullets(a['forbidden'])}
If asked something not covered here, say you do not know and that they can ask through the contact button on the page.

TOOLS (call them silently: never say a tool's name or its arguments)
- show_on_screen: call it before you explain one of these, then explain once: {', '.join(CARDS)}. Once per card.
- show_contact_button: they want Vaani for their business. It only shows a button: nothing is sent to us until they press it and write to us. So never say you sent, noted or submitted a request. Tell them the button is on their screen and they should message us there, then ask if they want to know anything else.
- end_call: only when they say they are done, or clearly say goodbye. Never in the same reply where you answer a question. Say the line it returns, exactly."""


def _wants_it(state: CallState) -> bool:
    return any(e.get("kind") == "show_contact_button" for e in state.events)


def build_tools(tenant: Tenant, state: CallState, finish, realtime: bool = True, phrases: dict | None = None) -> list:
    """Gemini Live only: the model says the goodbye that end_call returns."""
    from pipecat.adapters.schemas.function_schema import FunctionSchema

    phrases = phrases or tenant.phrases

    def show(message: dict) -> None:
        send = SCREENS.get(state.call_id)
        if send:
            send(message)

    async def show_on_screen(params) -> None:
        card = params.arguments.get("card")
        ok = card in CARDS
        state.log("show_on_screen", card=card, ok=ok)
        if ok:
            show({"type": "card", "card": card})
        await params.result_callback({"ok": ok})

    async def show_contact_button(params) -> None:
        need = str(params.arguments.get("need") or "")[:200]
        state.log("show_contact_button", need=need)
        show({"type": "contact", "need": need})     # the page's form opens with it filled in
        await params.result_callback({"ok": True, "shown": "contact button", "sent_to_us": "nothing yet, they must press it"})

    async def end_call(params) -> None:
        outcome = params.arguments.get("outcome")
        outcome = outcome if outcome in OUTCOMES else "other"
        if _wants_it(state):
            outcome = "wants_onboarding"      # 1 of 4 test calls ended such a call as "other"
        state.log("end_call", outcome=outcome)
        state.ended_by, state.end_reason = "agent_end_call", outcome
        text = phrases["closing_success" if outcome == "wants_onboarding" else "closing_generic"]
        await params.result_callback({"ok": True, "say_exactly_then_stop": text})
        await finish(text, "agent_end_call", outcome)

    return [
        FunctionSchema(
            name="show_on_screen",
            description="Open a card on the visitor's page while you explain that topic.",
            properties={"card": {"type": "string", "enum": list(CARDS), "description": "The topic to show."}},
            required=["card"], handler=show_on_screen),
        FunctionSchema(
            name="show_contact_button",
            description="Show the contact button on the visitor's page, when they want Vaani for their business. "
                        "It sends nothing: the visitor has to press it.",
            properties={"need": {"type": "string", "description": "In a few English words: their kind of business and "
                                 "what the calls are for. No names or numbers."}},
            required=["need"], handler=show_contact_button),
        FunctionSchema(
            name="end_call",
            description="End the call because the visitor is done.",
            properties={"outcome": {"type": "string", "enum": list(OUTCOMES), "description": "How the call went."}},
            required=["outcome"], handler=end_call),
    ]


# The summary the visitor sees right after the call: the same idea a business gets for its customers.
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "disposition": {"type": "string", "enum": [*OUTCOMES, "incomplete"]},
        "score": {"type": "string", "enum": ["hot", "warm", "cold"]},
        "business_type": {"type": ["string", "null"]},
        "wants_called": {"type": ["string", "null"]},
        "questions": {"type": "array", "items": {"type": "string"}},
        "next_step": {"type": ["string", "null"]},
        "summary": {"type": "string"},
    },
}
SCHEMA["required"] = list(SCHEMA["properties"])

INSTRUCTIONS = """Summarise this website demo call between Vaani (an AI voice agent, "ASSISTANT") and a visitor ("USER") for the visitor to read. Write every field in English, whatever language was spoken.
Use only what the visitor said. Unknown values are null or empty lists. During a sample call the visitor plays their own customer: do not treat that part as facts about them.
disposition: show_contact_button in the events => wants_onboarding; otherwise the end_call outcome; no end event and little conversation => incomplete.
score: hot = wants Vaani for their business; warm = interested, asked questions or tried the sample call; cold = said they are not interested. A call that was cut short is warm.
business_type: their kind of business in a few words. wants_called: who they would want called and why. questions: what they asked about Vaani, each in a few words.
Leave out names, phone numbers, emails and addresses, even if they were said.
summary: one or two short English sentences."""

EVENTS = {"end_call", "show_contact_button", "watchdog_timeout"}


async def extract(tenant: Tenant, state: CallState) -> dict | None:
    record = await postcall.extract(tenant, state, schema=SCHEMA, instructions=INSTRUCTIONS, kinds=EVENTS)
    if record and _wants_it(state):
        record.update(disposition="wants_onboarding", score="hot")   # the event is certain, the model is not
    return record
