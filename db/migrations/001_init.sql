-- 001_init: first Vaani tables (tenants -> customers -> calls).
-- Run once on an empty database (DBeaver: open this file, Alt+X).
-- Never edit this file after it has run; put later changes in 002_*.sql, 003_*.sql, ...
-- Test/practice data does NOT belong here.

CREATE TABLE tenants (
    id            text PRIMARY KEY,                            -- 'demo_wires'
    name          text NOT NULL,                               -- 'Demo Wires'
    industry      text,                                        -- 'wire_cable'
    city          text,
    phone_e164    text,                                        -- company office number
    address       text,
    onboarded_on  date NOT NULL DEFAULT CURRENT_DATE
);

-- One row = one shop and its single point of contact (POC) for now.
-- Splitting people into a separate contacts table is a later migration.
CREATE TABLE customers (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id     text NOT NULL REFERENCES tenants(id),
    shop_name     text NOT NULL,
    contact_name  text,
    phone_e164    text NOT NULL,                               -- E.164: '+919876543210'
    city          text,
    language      text NOT NULL DEFAULT 'hi-IN',
    gender        text CHECK (gender IN ('male', 'female')),
    form_answers  jsonb NOT NULL DEFAULT '{}',                 -- answers from lead-ad forms
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, phone_e164)                             -- one number = one customer per tenant
);

CREATE TABLE calls (
    id            text PRIMARY KEY,                            -- CallState.call_id
    tenant_id     text NOT NULL REFERENCES tenants(id),
    customer_id   uuid NOT NULL REFERENCES customers(id),
    direction     text NOT NULL CHECK (direction IN ('outbound', 'inbound', 'webrtc_test')),
    started_at    timestamptz NOT NULL,
    ended_at      timestamptz,
    ended_by      text,                                        -- agent_end_call | dnc | timeout | caller_hangup
    end_reason    text,
    config        jsonb,                                       -- pipeline, model, voice, turns
    transcript    jsonb,                                       -- [{role, content}, ...]
    extraction    jsonb,                                       -- post-call summary (postcall.py)
    events        jsonb                                        -- timestamped log of the call
);

-- "This customer's calls, newest first": used before every call for customer memory.
CREATE INDEX calls_by_customer ON calls (customer_id, started_at DESC);
