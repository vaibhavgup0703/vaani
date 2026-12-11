"""Postgres access for Vaani. The ONLY file in the project that contains SQL.

Tables: db/migrations/001_init.sql   (tenants -> customers -> calls)

Two rules:
1. The database is OPTIONAL. If DATABASE_URL is not set, every function does
   nothing and returns None/False; the JSON files in data/calls/ still save calls.
2. The database must never break a live call. Public functions catch their own
   errors, log a warning and return None/False.

Why blocking psycopg on a worker thread, not psycopg's async mode:
psycopg's async mode cannot run on Windows' default event loop (ProactorEventLoop).
asyncio.to_thread() runs the blocking call on a worker thread, so the audio
pipeline keeps running while the database works.

Check the setup:   python -m vaani.db
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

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
        customer_id = _upsert_customer(cur, tenant.tenant_id, state.lead)
        _insert_call(cur, state, customer_id)
    return str(customer_id)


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


async def last_call_summary(tenant_id: str, phone: str) -> dict | None:
    """{'summary': str, 'started_at': datetime} of this customer's latest summarised call, or None."""
    if not enabled():
        return None
    try:
        return await asyncio.to_thread(_last_call_summary_sync, tenant_id, phone)
    except Exception as e:
        logger.warning(f"db: could not read last call for this customer: {type(e).__name__}: {e}")
        return None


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
