# Vaani

An AI voice sales agent for Indian businesses. It talks to a lead in real time in Hindi/Hinglish
(and 8 more Indian languages), answers from the business's own facts, and writes a structured
summary after the call.

**Live demo: [vaani.ryvo.in](https://vaani.ryvo.in)**. Talk to it in your browser, no sign-up.

## What it does

- **Real-time speech-to-speech** with Gemini Live over WebRTC: one model listens and speaks, with no separate speech-to-text → LLM → text-to-speech chain.
- **9 languages:** Hindi, English, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Bengali.
- **Multi-tenant:** each business is one config file (`tenants/<id>/config.json`): its facts, agent persona, goal, forbidden topics, fixed lines and voice. Customers, call history and knowledge are kept per tenant.
- **Tools during the call:** `lookup_knowledge` (RAG over the business's documents), `lookup_price`, `end_call`, `mark_dnc` (do-not-call), `flag_human` (hand-off).
- **After the call:** the transcript becomes a strict JSON record (summary, products, next step). It's saved as a JSON file, and in PostgreSQL when a database is configured. With the database, a returning customer's history goes into the agent's prompt on the next call.
- **Safety:** a dial gate (test-number allowlist, do-not-call list, calling hours), and the public demo has limits on calls at once, calls per visitor and calls per day.
- **Dashboard:** a password-protected list of calls with their summaries.

## How a call flows

```mermaid
flowchart LR
    B[Browser mic<br/>WebRTC] <--> S[FastAPI server<br/>run_site.py / run_webrtc.py]
    S <--> P[Pipecat pipeline<br/>vaani/bot.py]
    P <--> G[Gemini Live<br/>speech in, speech out]
    T[tenants/ID/config.json] --> PR[vaani/prompt.py<br/>system prompt] --> P
    G -- tool calls --> TL[vaani/tools.py]
    TL --> K[RAG index and price list<br/>data/ID/]
    P -- call ends --> PC[vaani/postcall.py<br/>JSON summary]
    PC --> DB[(PostgreSQL<br/>+ JSON file)]
    DB --> D[Dashboard]
    DB -- returning customer --> P
```

## Tech

Python 3.14 · FastAPI · [Pipecat](https://github.com/pipecat-ai/pipecat) 1.10 · Gemini Live (google-genai) · WebRTC ·
OpenAI (post-call summary, embeddings) · Sarvam (Indian speech models, cascade mode) · PostgreSQL (psycopg 3) ·
Caddy · systemd · Oracle Cloud (ARM, Ubuntu 24.04)

## Run it

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then add your own API keys to .env

python run_webrtc.py            # test page:   http://localhost:7860
python run_site.py              # public site: http://localhost:7870
```

The included tenant `demo_wires` is a made-up wire and cable maker. Real clients go in `tenants/<id>/` and
`data/<id>/`, which Git ignores. Set `DEFAULT_TENANT=<id>` in `.env` to use one.

## Tests

```powershell
python -m unittest discover -s tests
```

204 tests: prompt building, tools, post-call extraction, memory, RAG, dashboard and the public site's limits.
Tests that need a database or private data skip themselves when those are missing.
`tests/test_privacy.py` fails if any tracked file names a private client.

## Layout

```
run_site.py              public website (tenant "vaani"): limits per visitor, per day, calls at once
run_webrtc.py            test page for any tenant (never put this on the internet)
server.py                phone calls via Plivo (written, not live yet)
vaani/
  bot.py                 the call pipeline: one call = one run
  prompt.py              tenant + lead -> system prompt
  tools.py               functions the agent can call
  rag.py, knowledge.py   knowledge base and price lookups
  postcall.py            transcript -> JSON record
  db.py, memory.py       PostgreSQL storage, returning-customer history
  compliance.py          dial gate: allowlist, do-not-call, calling hours
  dashboard.py           password-protected call list
tenants/                 one folder per business (vaani = the demo, demo_wires = sample)
site/                    the public website
deploy/                  server setup: Caddy, systemd, firewall
db/migrations/           PostgreSQL schema
evals/                   scripted test calls against the real model
tests/                   unit tests
```

## Status

The browser demo is live. Phone calls (Plivo) are written but not live: real outbound calls in India need
DLT registration first. The free Gemini tier allows about 5 calls at the same time. The dashboard has one
login and shows one tenant; it needs per-tenant logins before a second client. Details: [STATUS.md](STATUS.md).
Older setup notes: [docs/dev-notes.md](docs/dev-notes.md). Deploying: [deploy/README.md](deploy/README.md).

## License

© 2026 Vaibhav Gupta. All rights reserved. The source is public so it can be read and reviewed;
it is not licensed for reuse.
