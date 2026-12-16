"""Postgres access for Vaani. The ONLY file in the project that contains SQL.

Tables: db/migrations/001_init.sql   (tenants -> customers -> calls)

Two rules:
1. The database is OPTIONAL. If DATABASE_URL is not set, every function does
   nothing and returns None/False; the JSON files in data/calls/ still save calls.
2. The database must never break a live call. Public functions catch their own
   errors, log a warning and return None/False. Only the dashboard reads raise:
   that page must say "database down" instead of showing an empty list.

Why blocking psycopg on a worker thread, not psycopg's async mode:
psycopg's async mode cannot run on Windows' default event loop (ProactorEventLoop).
asyncio.to_thread() runs the blocking call on a worker thread, so the audio
pipeline keeps running while the database works.

Check the setup:   python -m vaani.db
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from vaani.settings import settings
from vaani.tenant import CallState, Lead, Tenant

CONNECT_TIMEOUT_S = 3                                  # a dead database must not stall a call for long
DIRECTIONS = ("outbound", "inbound", "webrtc_test")    # must match the CHECK in 001_init.sql


def enabled() -> bool:
    return bool(settings.database_url)


def _connect():
    import psycopg  # lazy import: the project still runs without psycopg installed

    return psycopg.connect(settings.database_url, connect_timeout=CONNECT_TIMEOUT_S)


def _ts(epoch: float | None) -> datetime | None:
    """CallState keeps Unix seconds; Postgres timestamptz wants a timezone-aware datetime."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch else None


def call_config(state: CallState) -> dict:
    """The 'config' event bot.py logs at call start (pipeline, model, voice, ...)."""
    for event in state.events:
        if event.get("kind") == "config":
            return {k: v for k, v in event.items() if k not in ("t", "kind")}
    return {}


# ---------------------------------------------------------------- SQL (blocking)

def _upsert_tenant(cur, tenant: Tenant) -> None:
    # The tenant's details live in tenants/<id>/config.json; the row only has to exist
    # for the foreign keys. DO NOTHING keeps whatever was entered by hand in DBeaver.
    cur.execute(
        """INSERT INTO tenants (id, name, city)
           VALUES (%s, %s, %s)
           ON CONFLICT (id) DO NOTHING""",
        (tenant.tenant_id, tenant.business.get("name") or tenant.tenant_id, tenant.business.get("location")),
    )


def _upsert_customer(cur, tenant_id: str, lead: Lead) -> str:
    """Insert the customer, or update the existing row with the same phone. Returns its id."""
    from psycopg.types.json import Jsonb

    cur.execute(
        """INSERT INTO customers (tenant_id, shop_name, contact_name, phone_e164,
                                  city, language, gender, form_answers)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (tenant_id, phone_e164) DO UPDATE SET
               shop_name    = EXCLUDED.shop_name,
               contact_name = COALESCE(EXCLUDED.contact_name, customers.contact_name),
               city         = COALESCE(EXCLUDED.city, customers.city),
               language     = EXCLUDED.language,
               gender       = COALESCE(EXCLUDED.gender, customers.gender),
               form_answers = customers.form_answers || EXCLUDED.form_answers
           RETURNING id""",
        (
            tenant_id,
            lead.shop_name or lead.phone,      # shop_name is NOT NULL
            lead.contact_name or None,         # '' -> NULL, so COALESCE keeps a known name
            lead.phone,
            lead.city or None,
            lead.language,
            lead.gender,
            Jsonb(lead.form_answers or {}),
        ),
    )
    return cur.fetchone()[0]


def _customer_with_newer_call(cur, state: CallState) -> str | None:
    """The customer's id if the database already has a later call of theirs, else None."""
    cur.execute(
        """SELECT cu.id FROM customers cu JOIN calls c ON c.customer_id = cu.id
           WHERE cu.tenant_id = %s AND cu.phone_e164 = %s AND c.started_at > %s
           LIMIT 1""",
        (state.tenant_id, state.lead.phone, _ts(state.started_at)),
    )
    row = cur.fetchone()
    return row[0] if row else None


def _insert_call(cur, state: CallState, customer_id: str) -> None:
    from psycopg.types.json import Jsonb

    cur.execute(
        """INSERT INTO calls (id, tenant_id, customer_id, direction, started_at, ended_at,
                              ended_by, end_reason, config, transcript, extraction, events)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (id) DO NOTHING""",
        (
            state.call_id,
            state.tenant_id,
            customer_id,
            state.direction,
            _ts(state.started_at),
            _ts(state.ended_at),
            state.ended_by,
            state.end_reason,
            Jsonb(call_config(state)),
            Jsonb(state.transcript),
            Jsonb(state.extraction) if state.extraction is not None else None,
            Jsonb(state.events),
        ),
    )


def _save_call_sync(tenant: Tenant, state: CallState) -> str:
    # One transaction: tenant, customer and call are saved together, or not at all.
    # psycopg: leaving `with conn` commits; an exception inside it rolls back.
    with _connect() as conn, conn.cursor() as cur:
        _upsert_tenant(cur, tenant)
        # An older call saved late (save_missed_calls) must not undo newer customer details.
        customer_id = _customer_with_newer_call(cur, state) or _upsert_customer(cur, tenant.tenant_id, state.lead)
        _insert_call(cur, state, customer_id)
    return str(customer_id)


def _missed_calls_sync(folder: Path) -> list[CallState]:
    """Calls whose JSON copy says the database save failed and that are still not in the database."""
    missed = []
    for path in sorted(folder.glob("*.json")):              # file names start with the time: oldest first
        text = path.read_text(encoding="utf-8")
        if '"db_saved"' not in text:
            continue
        try:
            data = json.loads(text)
            if any(e.get("kind") == "db_saved" and not e.get("ok") for e in data["events"]):
                missed.append(CallState(**{**data, "lead": Lead(**data["lead"])}))
        except (ValueError, KeyError, TypeError) as e:
            logger.warning(f"db: {path.name} is not a readable call record: {type(e).__name__}")
    if not missed:
        return []
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM calls WHERE id = ANY(%s)", ([s.call_id for s in missed],))
        present = {row[0] for row in cur.fetchall()}
    return [s for s in missed if s.call_id not in present]


def _last_call_summary_sync(tenant_id: str, phone: str) -> dict | None:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT c.extraction->>'summary', c.started_at
               FROM calls c
               JOIN customers cu ON cu.id = c.customer_id
               WHERE cu.tenant_id = %s AND cu.phone_e164 = %s
                 AND c.extraction->>'summary' IS NOT NULL
               ORDER BY c.started_at DESC
               LIMIT 1""",
            (tenant_id, phone),
        )
        row = cur.fetchone()
    return {"summary": row[0], "started_at": row[1]} if row else None


def _customer_history_sync(tenant_id: str, phone: str, limit: int) -> list[dict]:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT c.started_at, c.extraction
               FROM calls c
               JOIN customers cu ON cu.id = c.customer_id
               WHERE cu.tenant_id = %s AND cu.phone_e164 = %s
                 AND c.extraction IS NOT NULL
               ORDER BY c.started_at DESC
               LIMIT %s""",
            (tenant_id, phone, limit),
        )
        return [{"started_at": started_at, "extraction": extraction} for started_at, extraction in cur.fetchall()]


# ---------------------------------------------------------------- public (async, never raise)

async def save_call(tenant: Tenant, state: CallState) -> bool:
    """Save a finished call (and its tenant/customer). True if saved."""
    if not enabled():
        return False
    if state.direction not in DIRECTIONS:
        logger.warning(f"db: call {state.call_id} not saved: direction {state.direction!r} not in {DIRECTIONS}")
        return False
    try:
        await asyncio.to_thread(_save_call_sync, tenant, state)
        logger.info(f"db: saved call {state.call_id}")
        return True
    except Exception as e:  # never let the database break a call
        logger.warning(f"db: could not save call {state.call_id}: {type(e).__name__}: {e}")
        return False


async def reachable() -> bool:
    """Can we talk to the database right now? (False also when it is switched off.)"""
    def ping():
        with _connect() as conn:
            conn.execute("SELECT 1")

    if not enabled():
        return False
    try:
        await asyncio.to_thread(ping)
        return True
    except Exception:
        return False


async def save_missed_calls(folder: Path | None = None) -> int:
    """Add the calls that happened while the database was down, from their JSON copies.
    Returns how many were added. Safe to run again: a call is never added twice."""
    if not enabled():
        return 0
    try:
        missed = await asyncio.to_thread(_missed_calls_sync, folder or settings.calls_dir)
        return sum([await save_call(Tenant.load(s.tenant_id), s) for s in missed])
    except Exception as e:
        logger.warning(f"db: could not add missed calls: {type(e).__name__}: {e}")
        return 0


async def last_call_summary(tenant_id: str, phone: str) -> dict | None:
    """{'summary': str, 'started_at': datetime} of this customer's latest summarised call, or None."""
    if not enabled():
        return None
    try:
        return await asyncio.to_thread(_last_call_summary_sync, tenant_id, phone)
    except Exception as e:
        logger.warning(f"db: could not read last call for this customer: {type(e).__name__}: {e}")
        return None


async def customer_history(tenant_id: str, phone: str, limit: int = 5) -> list[dict]:
    """This customer's latest calls that have a post-call record, newest first:
    [{"started_at": datetime, "extraction": dict}]. [] for a new customer or on any error."""
    if not enabled():
        return []
    try:
        return await asyncio.to_thread(_customer_history_sync, tenant_id, phone, limit)
    except Exception as e:
        logger.warning(f"db: could not read this customer's history: {type(e).__name__}: {e}")
        return []


# ---------------------------------------------------------------- dashboard reads (async, DO raise)

_CALL_ROW = """SELECT c.id, c.direction, c.started_at, c.ended_at, c.extraction,
                      cu.shop_name, cu.contact_name, cu.phone_e164 AS phone, cu.city"""


def _rows(sql: str, params: tuple) -> list[dict]:
    from psycopg.rows import dict_row

    with _connect() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


async def list_calls(tenant_id: str, limit: int = 200) -> list[dict]:
    """The tenant's latest calls, newest first, without transcripts."""
    return await asyncio.to_thread(_rows, _CALL_ROW + """
        FROM calls c JOIN customers cu ON cu.id = c.customer_id
        WHERE c.tenant_id = %s
        ORDER BY c.started_at DESC
        LIMIT %s""", (tenant_id, limit))


async def get_call(tenant_id: str, call_id: str) -> dict | None:
    """One call with its transcript, config and events; None if this tenant has no such call."""
    rows = await asyncio.to_thread(_rows, _CALL_ROW + """,
               c.ended_by, c.end_reason, c.config, c.transcript, c.events
        FROM calls c JOIN customers cu ON cu.id = c.customer_id
        WHERE c.tenant_id = %s AND c.id = %s""", (tenant_id, call_id))
    return rows[0] if rows else None


async def price_list_due(tenant_id: str) -> list[dict]:
    """Customers who agreed to get the price list/sample and did not say no on a later call.
    One row per customer (the latest call where they agreed), newest first."""
    return await asyncio.to_thread(_rows, _CALL_ROW + """
        FROM calls c JOIN customers cu ON cu.id = c.customer_id
        WHERE c.tenant_id = %s
          AND c.extraction->>'disposition' = 'sample_requested'
          AND NOT EXISTS (
              SELECT 1 FROM calls later
              WHERE later.customer_id = c.customer_id AND later.started_at > c.started_at
                AND later.extraction->>'disposition' IN ('sample_requested', 'not_interested', 'dnc'))
        ORDER BY c.started_at DESC""", (tenant_id,))


# ---------------------------------------------------------------- setup check

def check() -> str:
    """One line describing the connection and the row counts. Never prints the URL."""
    if not enabled():
        return "DATABASE_URL is not set: the database is OFF (calls are saved as JSON only)."
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT version()")
        version = cur.fetchone()[0].split(" on ")[0]
        counts = {}
        for table in ("tenants", "customers", "calls"):
            cur.execute(f"SELECT count(*) FROM {table}")  # table names are fixed above, not user input
            counts[table] = cur.fetchone()[0]
    return f"connected: {version} | " + ", ".join(f"{t} {n}" for t, n in counts.items())


if __name__ == "__main__":
    try:
        print(check())
    except Exception as e:
        print(f"NOT connected: {type(e).__name__}: {e}")
