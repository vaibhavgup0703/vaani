-- Vaani target schema (Postgres). Milestone 1 writes JSON files instead;
-- this is the shape they migrate into. Direction-neutral by design:
-- inbound callbacks reuse contacts, conversations and calls unchanged.

CREATE TABLE tenants (
    id              text PRIMARY KEY,               -- 'demo_wires'
    name            text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- One tenant can run several agents: outbound_sales now, inbound_support later.
CREATE TABLE agent_profiles (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL REFERENCES tenants(id),
    mode            text NOT NULL CHECK (mode IN ('outbound_sales', 'inbound_callback', 'inbound_support')),
    version         int  NOT NULL,
    config          jsonb NOT NULL,                  -- the tenants/<id>/config.json content
    is_active       boolean NOT NULL DEFAULT false,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, mode, version)
);

-- Numbers are data: which tenant owns a number, and what answers it inbound.
CREATE TABLE phone_numbers (
    e164            text PRIMARY KEY,
    tenant_id       text NOT NULL REFERENCES tenants(id),
    provider        text NOT NULL,                   -- plivo | exotel | vobiz
    series          text,                            -- '140' telemarketing, '160' service, NULL test
    inbound_profile uuid REFERENCES agent_profiles(id)
);

-- "contacts", not "leads": the same person can be a lead, a callback, a customer.
CREATE TABLE contacts (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL REFERENCES tenants(id),
    phone_e164      text NOT NULL,
    shop_name       text,
    contact_name    text,
    city            text,
    source          text NOT NULL,                   -- csv | meta_lead_ad | google_lead_form | manual
    form_answers    jsonb NOT NULL DEFAULT '{}',
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, phone_e164)                   -- caller-ID lookup for inbound callbacks
);

-- Proof of consent to be called: required before any outbound dial.
CREATE TABLE consents (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    contact_id      uuid NOT NULL REFERENCES contacts(id),
    channel         text NOT NULL CHECK (channel IN ('voice', 'whatsapp')),
    wording         text NOT NULL,                   -- exact text the person agreed to
    source_ref      text,                            -- form id / ad id / URL
    granted_at      timestamptz NOT NULL,
    revoked_at      timestamptz
);

CREATE TABLE dnc (
    tenant_id       text NOT NULL REFERENCES tenants(id),
    phone_e164      text NOT NULL,
    reason          text,                            -- caller_request | ndnc_registry | manual
    added_at        timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, phone_e164)
);

-- The dialer's work queue (retries live here; no separate job system needed yet).
CREATE TABLE dial_queue (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL REFERENCES tenants(id),
    contact_id      uuid NOT NULL REFERENCES contacts(id),
    campaign        text NOT NULL,
    attempt         int  NOT NULL DEFAULT 0,
    max_attempts    int  NOT NULL DEFAULT 3,
    due_at          timestamptz NOT NULL,
    status          text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'dialing', 'done', 'gave_up', 'blocked')),
    last_result     text
);
CREATE INDEX dial_queue_due ON dial_queue (status, due_at);

-- One timeline per contact across calls and WhatsApp.
CREATE TABLE conversations (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       text NOT NULL REFERENCES tenants(id),
    contact_id      uuid NOT NULL REFERENCES contacts(id),
    channel         text NOT NULL CHECK (channel IN ('voice', 'whatsapp')),
    direction       text NOT NULL CHECK (direction IN ('outbound', 'inbound')),
    started_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE calls (
    id              text PRIMARY KEY,                -- CallState.call_id
    conversation_id uuid NOT NULL REFERENCES conversations(id),
    agent_profile   uuid REFERENCES agent_profiles(id),
    provider_call_id text,
    started_at      timestamptz,
    ended_at        timestamptz,
    ended_by        text,                            -- agent_end_call | dnc | timeout | caller_hangup
    talk_seconds    int,
    billed_seconds  int,                             -- from the provider: what you actually paid for
    transcript      jsonb,
    extraction      jsonb,                           -- postcall.SCHEMA output
    events          jsonb,
    cost_breakdown  jsonb                            -- stt / tts / llm / telephony, for cost tracking
);

CREATE TABLE whatsapp_messages (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id uuid NOT NULL REFERENCES conversations(id),
    direction       text NOT NULL CHECK (direction IN ('outbound', 'inbound')),
    kind            text NOT NULL,                   -- template | text | image
    template_name   text,
    body            jsonb,
    parsed          jsonb,                           -- e.g. visiting card fields after OCR
    created_at      timestamptz NOT NULL DEFAULT now()
);
