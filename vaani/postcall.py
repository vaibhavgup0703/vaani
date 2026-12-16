"""After the call: turn the transcript into a strict JSON record.

Runs on a small model once per call, after hangup, so it adds no latency to
the conversation. Tool events from the call (end_call outcome, DNC, flags) are
passed in too, because they are more reliable than re-reading the transcript.
"""
import json

from loguru import logger

from .settings import settings
from .tenant import CallState, Tenant

NULLABLE_STR = {"type": ["string", "null"]}

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "disposition": {"type": "string", "enum": [
            "sample_requested", "callback", "not_interested", "wrong_person",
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
        "human_followup_needed": {"type": "boolean"},
        "summary": {"type": "string"},
    },
}
SCHEMA["required"] = list(SCHEMA["properties"].keys())  # strict mode needs every key listed

END_EVENTS = {"end_call", "mark_dnc", "flag_human", "watchdog_timeout"}

INSTRUCTIONS = """Extract a sales-call record from this phone transcript between an AI sales assistant and a shop owner in India (Hindi/English).
Use only what the caller actually said. Unknown values are null or empty lists. Never guess volumes or brands.
The call events are authoritative for disposition: mark_dnc => "dnc"; end_call outcome => that disposition; no end event and a short call => "incomplete".
score: hot = asked for samples or gave volume/timeline; warm = engaged but no commitment; cold = not interested.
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


def relevant_events(events: list[dict]) -> list[dict]:
    """Keep only the events that end or flag a call, in their original order.

    Returns a new list; the input is not modified. An event without a "kind"
    is dropped instead of raising.
    """
    return [e for e in events if e.get("kind") in END_EVENTS]


async def extract(tenant: Tenant, state: CallState, model: str | None = None) -> dict | None:
    """model: default settings.postcall_model; evals/compare_postcall.py passes others."""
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
    events = json.dumps(relevant_events(state.events), ensure_ascii=False)
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            **OPENAI_MODEL_EXTRA.get(model, {}),
            response_format={"type": "json_schema",
                             "json_schema": {"name": "call_record", "strict": True, "schema": SCHEMA}},
            messages=[
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": f"Business: {tenant.business['name']}\nCall events: {events}\n\nTranscript:\n{transcript}"},
            ],
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:  # never lose the call record because extraction failed
        logger.error(f"Post-call extraction failed ({model}): {e}")
        return None
