"""After the call: turn the transcript into a strict JSON record.

Runs on a small model once per call, after hangup, so it adds no latency to
the conversation. Tool events from the call (end_call outcome, DNC, flags) are
passed in too, because they are more reliable than re-reading the transcript.
"""
import json

from loguru import logger

from .settings import settings
from .tenant import CallState, Tenant
from .tools import wants_to_order

NULLABLE_STR = {"type": ["string", "null"]}

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "disposition": {"type": "string", "enum": [
            "order_requested", "sample_requested", "callback", "not_interested", "wrong_person",
            "voicemail", "dnc", "incomplete"]},
        "score": {"type": "string", "enum": ["hot", "warm", "cold"]},
        "business_type": {"type": "string", "enum": ["dealer", "distributor", "retailer", "contractor", "other", "unknown"]},
        "brands_sold": {"type": "array", "items": {"type": "string"}},
        "products_of_interest": {"type": "array", "items": {"type": "string"}},
        "current_supplier": NULLABLE_STR,
        "private_label_interest": {"type": ["boolean", "null"]},
        "private_label_notes": NULLABLE_STR,
        "monthly_volume": NULLABLE_STR,
        "coverage_area": NULLABLE_STR,
        "alt_contact": NULLABLE_STR,
        "objections": {"type": "array", "items": {"type": "string"}},
        "next_step": NULLABLE_STR,
        "said_wants_to_order": {"type": "boolean"},
        "human_followup_needed": {"type": "boolean"},
        "summary": {"type": "string"},
    },
}
SCHEMA["required"] = list(SCHEMA["properties"].keys())  # strict mode needs every key listed

END_EVENTS = {"end_call", "mark_dnc", "flag_human", "watchdog_timeout"}
SUMMARY_EVENTS = END_EVENTS | {"lookup_price"}      # lookup_price: which product, size and gauge they asked about

INSTRUCTIONS = """Extract a sales-call record from this phone transcript between an AI sales assistant and a shop owner in India (Hindi/English).
Use only what the caller actually said. Unknown values are null or empty lists. Never guess volumes or brands.
The call events are authoritative for disposition: mark_dnc => "dnc"; end_call outcome => that disposition (but a caller who wants to order => "order_requested"); no end event and a short call => "incomplete".
products_of_interest: every product, size, gauge and length the caller asked about or agreed to, e.g. "house wire 11 gauge 90 m"; use the lookup_price events for what a short answer refers to.
said_wants_to_order: true if the caller said at any point that they want to place an order, even if the call then ended without details. False only if they never said it or clearly took it back.
score: hot = wants to order, asked for samples or gave volume/timeline; warm = engaged but no commitment; cold = not interested.
summary: one English sentence."""


def format_transcript(entries: list[dict]) -> str:
    """Turn saved transcript entries into plain text for the summariser.

    bot._transcript() stores {"role", "content"}. Only user/assistant turns are
    kept (tool results are noise), and an identical line repeated back to back
    is collapsed to one.
    """
    lines: list[str] = []
    last = None
    for t in entries:
        role = t.get("role")
        text = t.get("content") or t.get("text") or ""
        if role not in ("user", "assistant") or not text.strip():
            continue
        if (role, text) == last:
            continue
        last = (role, text)
        lines.append(f"{role.upper()}: {text}")
    return "\n".join(lines)


def relevant_events(events: list[dict], kinds: set[str] = END_EVENTS) -> list[dict]:
    """Keep only the events that end or flag a call (or other `kinds`), in their original order.

    Returns a new list; the input is not modified. An event without a "kind"
    is dropped instead of raising.
    """
    return [e for e in events if e.get("kind") in kinds]


def apply_events(record: dict, events: list[dict]) -> dict:
    """What the call's own events decide, no model may contradict. Returns a new record.

    - The agent flagged the call for a person: we promised a call, so it is never "not interested".
    - An order is always hot and always needs a person (the agent cannot take orders).
    - Do not call wins over both.
    """
    record = dict(record)
    if record.get("disposition") == "dnc":
        return record
    flags = [e for e in events if e.get("kind") == "flag_human"]
    if flags:
        record["human_followup_needed"] = True
        record["followup_reason"] = "; ".join(dict.fromkeys(e["reason"] for e in flags if e.get("reason")))
        if record.get("disposition") == "not_interested":
            record["disposition"] = "callback"
        if record.get("score") == "cold":
            record["score"] = "warm"
    if wants_to_order(events) or record.get("said_wants_to_order"):     # the agent may forget to flag it
        record["disposition"] = "order_requested"
    if record.get("disposition") == "order_requested":
        record.update(score="hot", human_followup_needed=True)
    return record


async def extract(tenant: Tenant, state: CallState, model: str | None = None, schema: dict = SCHEMA,
                  instructions: str = INSTRUCTIONS, kinds: set[str] = SUMMARY_EVENTS) -> dict | None:
    """model: default settings.postcall_model; evals/compare_postcall.py passes others.
    schema, instructions, kinds (events the summary may see): another profile's own, see vaani/demo.py."""
    if not state.transcript:
        return {"disposition": "incomplete", "summary": "No conversation captured."}
    decided = any(e.get("kind") in ("end_call", "mark_dnc") for e in state.events)
    if not decided and not any(t.get("role") == "user" for t in state.transcript):
        return {"disposition": "incomplete", "summary": "The customer never spoke."}   # nothing to judge
    from vaani.settings import LLM_KEY, OPENAI_MODEL_EXTRA

    model = model or settings.postcall_model

    if not LLM_KEY:
        logger.warning("No LLM key set; skipping post-call extraction")
        return None

    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=LLM_KEY, base_url=settings.llm_base_url or None)
    transcript = format_transcript(state.transcript)
    events = json.dumps(relevant_events(state.events, kinds), ensure_ascii=False)
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            **OPENAI_MODEL_EXTRA.get(model, {}),
            response_format={"type": "json_schema",
                             "json_schema": {"name": "call_record", "strict": True, "schema": schema}},
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": f"Business: {tenant.business['name']}\nCall events: {events}\n\nTranscript:\n{transcript}"},
            ],
        )
        return apply_events(json.loads(resp.choices[0].message.content), state.events)
    except Exception as e:  # never lose the call record because extraction failed
        logger.error(f"Post-call extraction failed ({model}): {e}")
        return None
