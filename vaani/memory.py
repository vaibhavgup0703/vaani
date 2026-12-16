"""What we remember about a returning customer, built from their earlier calls.

Pure functions: no database, no network, no LLM. The input is db.customer_history():
the post-call records (postcall.SCHEMA) of this customer's latest calls, newest first.

The memory is worked out when a call starts, never stored, so it cannot go stale.
Everything here came out of the customer's mouth, so it is treated as DATA: only
extracted fields (never the raw transcript), cleaned, cut short, and capped.
"""
from __future__ import annotations

import re

from vaani.compliance import IST

NOTE_LIMIT = 360     # characters; this text is sent to the model with every turn
FIELD_LIMIT = 80     # one item (a product, a next step)
SUMMARY_LIMIT = 120  # the one-sentence summary of the latest call
MAX_ITEMS = 4        # products / brands kept after merging

OUTCOMES = {
    "order_requested": "wanted to place an order",
    "sample_requested": "agreed to get our price list and sample",
    "callback": "asked us to call back",
    "not_interested": "was not interested",
    "dnc": "asked us not to call again",
    "incomplete": "the call was cut short",
}
DETAILS = ("products_of_interest", "brands_sold", "current_supplier", "monthly_volume", "next_step", "objections")


def _clean(value, limit: int = FIELD_LIMIT) -> str:
    """One plain line: no newlines, quotes or brackets (so it cannot look like an
    instruction block), at most `limit` characters. '' if there is nothing in it."""
    text = re.sub(r"[\"'`“”‘’\[\]{}<>|\s]+", " ", str(value or "")).strip(" .,;")
    if text.lower() in ("", "null", "none", "unknown", "n/a"):
        return ""
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0]


def _merge(records: list[dict], key: str) -> list[str]:
    """The list field `key` from every call, newest first, without repeats."""
    seen: dict[str, str] = {}
    for record in records:
        for item in record.get(key) or []:
            if text := _clean(item):
                seen.setdefault(text.lower(), text)
    return list(seen.values())[:MAX_ITEMS]


def _latest(records: list[dict], key: str) -> str:
    return next((text for r in records if (text := _clean(r.get(key)))), "")


def _worth_remembering(record: dict | None) -> bool:
    """False if we never really spoke to the customer: nobody, the wrong person, or a
    call that was cut before they told us anything."""
    if not record or record.get("disposition") not in OUTCOMES:
        return False
    return record["disposition"] != "incomplete" or any(record.get(k) for k in DETAILS)


def _day(row: dict) -> str:
    when = row["started_at"].astimezone(IST)
    return f"{when.day} {when:%b}"


def memory_note(rows: list[dict]) -> str | None:
    """rows: [{"started_at": datetime, "extraction": dict | None}], newest first.
    One English note of at most NOTE_LIMIT characters, or None for a first-time customer."""
    useful = [r for r in rows if _worth_remembering(r.get("extraction"))]
    if not useful:
        return None
    records = [r["extraction"] for r in useful]
    # The newest call where the customer spoke, even one that was cut short: it may say that the
    # price list has arrived. (A record without a score was written by us, not by the model:
    # nobody spoke on that call.)
    latest = next((r for r in rows if (r.get("extraction") or {}).get("disposition") in OUTCOMES
                   and r["extraction"].get("score")), useful[0])
    earlier = len(useful) - 1
    note = f"Last call {_day(useful[0])}: customer {OUTCOMES[records[0]['disposition']]}"
    note += f" ({earlier} earlier call{'s' if earlier > 1 else ''})." if earlier else "."

    # Most useful first: whatever no longer fits is left out whole.
    for label, text in (
        (f"What was said on {_day(latest)}", _clean(latest["extraction"].get("summary"), SUMMARY_LIMIT)),
        ("Wants", ", ".join(_merge(records, "products_of_interest"))),
        ("Next step agreed", _clean(latest["extraction"].get("next_step"))),   # an older next step is out of date
        ("Sells now", ", ".join(_merge(records, "brands_sold"))),
        ("Monthly quantity", _latest(records, "monthly_volume")),
        ("Buys from", _latest(records, "current_supplier")),
        ("Concern", ", ".join(_merge(records[:1], "objections"))),
    ):
        if text and len(note) + len(label) + len(text) + 4 <= NOTE_LIMIT:
            note += f" {label}: {text}."
    return note
