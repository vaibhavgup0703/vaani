# Vaani: project status and handoff

_Last updated: 2026-12-11. Keep this file current; it is the handoff for any assistant (Claude, Claude Code)._

## Goal
Outbound sales calling for **our first client** (a wire & cable maker; its config stays on this PC) and later other tenants.
Two products on one platform:

| Product | What it does | Status |
|---|---|---|
| **A. Vaani AI agent** | AI calls dealers in the dealer's language (Hindi default; English, Tamil and 6 more via Gemini Live), pitches, offers price list + free sample; the salesman watches live captions in his own language | Working in browser (WebRTC, also phone over Wi-Fi with `--https`); telephony not yet connected |
| **B. Live interpreter** | Human sales guy (Hindi) ↔ customer (Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Bengali); translation **switchable ON/OFF** per call | Prototypes working; ON/OFF switch not built yet. Plan B idea (2 Dec): salesman's Hindi voiced to the client, client's speech shown to the salesman as Hindi text only |

## Projects on disk (Windows, `D:\Projects\`)
| Folder | Contents | Git |
|---|---|---|
| `dynamic-outbound-voice-agent` | Vaani agent (`vaani/`, `run_webrtc.py`), Sarvam interpreter (`interpreter/`) | Committed (latest `60aba3d`, 2 Dec); this file not yet |
| `gemini-live-translator` | Standalone interpreter on **Gemini Live Translate**; HTTPS for phones, reconnect across Google's 10-min limit, glossary, cost tracking, practice sales bot | **No commits yet** |

## Architecture
**A. Vaani agent (Pipecat 1.10), two pipelines, chosen per call on the test page:**
- `cascade`: `mic → Silero VAD + Smart Turn v3 → Sarvam STT saaras:v4 (hi-IN) → LLM (OpenAI gpt-4o-mini / gpt-4.1-mini or Gemini text) → TTS (Sarvam bulbul:v3 or Cartesia sonic-3.6) → speaker`. Hindi only.
- `gemini_live`: `mic → [Silero VAD + Smart Turn if turns=local] → Gemini Live (gemini-3.8-live, hears + thinks + speaks) → speaker`. Speaks the customer's language (`Lead.language`).
- Tools: end_call, mark_dnc, flag_human, lookup_price (sizes only, **no prices on calls**), lookup_knowledge (RAG: OpenAI text-embedding-3-small, JSON index, per-section chunks)
- Fixed opening/closing/idle lines: cascade speaks them via TTSSpeakFrame; Gemini Live is told to say them (in the caller's language; may be reworded).
- Silence check: 5 s, mid-call only (never after the goodbye; off with turns=gemini). Ending: hang up 0.5 s after the goodbye that **started after** end_call; no grace period. 30 s safety net.
- Captions (`vaani/captions.py`): an observer publishes each finished sentence (customer + agent) to a room; `/sales` page subscribes over a WebSocket and gets Sarvam translations into its own language (agent translated as male).
- Prompt (`vaani/prompt.py`): language-specific STYLE block (tuned Hindi rules for hi-IN, short generic block otherwise); limit 5500 chars (our own test, `PROMPT_LIMIT`); Hindi worst case ~5220. Tenant config `tenants/<client>/config.json`; private data `data/<client>/` (git-ignored).

**B1. Sarvam interpreter** (`interpreter/`, port 7870): turn-based. Browser VAD → one WAV per turn → Sarvam STT → Sarvam Translate (mayura) → Sarvam TTS → other tab. Logs `logs/interpreter/*.jsonl`.

**B2. Gemini interpreter** (`gemini-live-translator`, https port 8443): continuous. Browser mic 16 kHz PCM in 40 ms chunks → one Gemini Live Translate session per direction → 24 kHz audio to the other side. Logs `logs/*.jsonl`.

## How to run the agent
```powershell
.\.venv\Scripts\python.exe run_webrtc.py --https
```
- Customer: `https://<LAN-IP>:7860/` (phone on the same Wi-Fi) or `https://localhost:7860/`. Pipeline `gemini_live`, Turns `local`, Room `demo`, My language.
- Salesman: same address + `/sales`, same room, My language → live captions.
- Each device warns once about the self-signed certificate (`certs/`, git-ignored). Restart the server after every code change.

## Database (Postgres, started 2026-12-07)
- Docker container `vaani-db` (`postgres:17`, user/db `vaani`, port 5432, volume `vaani-pgdata`); browsed with DBeaver Community. After a PC restart, start Docker Desktop and the container first (DBeaver shows a red X otherwise).
- **Slice 1 created** with `db/migrations/001_init.sql`: `tenants` → `customers` (shop + one point of contact for now) → `calls` (config/transcript/extraction/events as jsonb), index `calls_by_customer (customer_id, started_at DESC)`. `db/schema.sql` is the older full target design (reference only, never run).
- Migrations are numbered and append-only: never edit `001`; changes go in `002_*.sql`, ... Run by hand in DBeaver for now. Practice tables were dropped; test rows (the first client, 2 customers, 2 calls) exist only in the local DB.
- **`vaani/db.py` written (11 Dec), not yet wired into calls:** the only file with SQL. `save_call(tenant, state)` (one transaction: upsert tenant → upsert customer by `(tenant_id, phone_e164)` → insert call, idempotent on call id), `last_call_summary(tenant_id, phone)`, `check()` (`python -m vaani.db`). Blocking psycopg 3 on a worker thread (`asyncio.to_thread`) because psycopg's async mode cannot use Windows' ProactorEventLoop. Database optional (`DATABASE_URL` empty = off) and never raises into a call. `settings.database_url`; `.env.example` has the local URL; `requirements.txt` has `psycopg[binary]>=3.2`. Tests: `tests/test_db.py` (4 without DB; 2 against the real DB using a throwaway tenant, cleaned up).
- **DB plan:** C) call `db.save_call` at the end of `run_call` next to the JSON save; D) before a call, `last_call_summary` → one short line in the prompt's LEAD block (prompt budget ~5,220/5,500); E) `/calls` dashboard page. Later: `contacts` (many people per shop, migration 002), recordings (files + path column), connection pool if needed.
- Note: browser test calls all use phone `+910000000000`, so every test call lands on ONE customer row until the test page lets you enter a phone number.

## Measured results
| | Delay | Cost / call-minute | Notes |
|---|---|---|---|
| Vaani cascade (Sarvam + gpt-4.1-mini + Sarvam TTS) | median **1.98 s**, max 3.98 s (from turn end, 25 Nov) | | + the 0.8 s VAD pause before turn end |
| Vaani Gemini Live, turns=local | median **~1.0 s**, max 5.2 s (from turn end, 25 Nov) | **≈ ₹3.5** (84 s call ≈ $0.058, 2 Dec; prices from a summary of Google's page, not verified) | max = one lookup_knowledge call (3.65 s); free-tier key, so actual cost ₹0 |
| Captions (Sarvam translate per sentence) | en→hi 0.7–1.1 s, ta→hi ~1.5 s | not measured | caption appears per sentence, not word by word |
| Sarvam interpreter | **3.9–6.4 s** after speaker stops (VAD 1.4 + STT ~0.8 + translate ~0.8 + TTS 1–2.3) | ~₹3.5 | Too slow; TTS waits for full audio |
| Gemini interpreter | **~1.0–2.5 s** typical from speech start (max 4.4 s) | ~$0.06 ≈ ₹5.3 | Good Hindi↔English quality; preview model |

Plan A test (2 Dec, script, synthetic customer audio): Gemini Live spoke English and Tamil, understood the Tamil, and Hindi captions matched the meaning; reply 1.1–1.6 s after the customer stopped.

## Key facts (verified from docs / installed source)
- **Gemini Live needs API version `v1beta`.** google-genai 3.6.1 defaults to `v1`, which has no Live endpoint → `HTTP 404` at the WebSocket handshake. Fixed in `services.build_gemini_live` (`http_options={"api_version": "v1beta"}`). The key was never the problem.
- `gemini-3.8-live-extended-thinking` needs a thinking level (error 1007 without one); not wired up yet.
- Pipecat 1.10 builds Gemini's transcription config without a language hint; `services.py` overrides the **private** method `_connection_task_handler` to add `language_codes`. Without the hint Hindi was transcribed as Spanish and Tamil in Latin letters. **Re-check on any pipecat-ai upgrade.**
- Gemini Live sends the customer's words as sentences (TranscriptionFrame, upstream) and the agent's words as small fragments (TTSTextFrame); captions join the fragments into sentences.
- Gemini **Live Translate** (`gemini-3.5-live-translate-preview`): continuous, **no system prompt, no tools**, one target language per session, all 8 needed Indian languages. Billed 25 tokens/s of audio: $3.50/M in, $21/M out.
- **Free tier: Google may use the audio to improve products → test data only, never real customer calls.**
- OpenAI gpt-4o-mini and gpt-4.1-mini **shut down 14 Jan 2027** → migrate before then (cascade LLM and post-call summary both use them).
- OpenAI realtime-translate: no Tamil/Kannada/Marathi output → not usable for the first client.
- Telephony: **Voicelink** chosen (TRAI-compliant, SIP + WebSocket, ~₹0.50/min). Waiting for their docs; client account with GST.

## Gemini models for us (verified in AI Studio, 2026-11-25; Live connect test 2026-11-25)
| Use | Model code | Notes |
|---|---|---|
| Live agent (speech-to-speech) | `gemini-3.8-live` | Default; connects on v1beta |
| Live agent | `gemini-3.8-live-extended-thinking` | Needs a thinking level (not set yet) |
| Live agent | `gemini-3.1-flash-live-preview` | Connects on v1beta |
| Live agent | `gemini-2.5-flash-native-audio-preview-12-2025` | Connects on v1beta |
| Interpreter | `gemini-3.5-live-translate-preview` | No prompt, no tools |
| Cascade LLM (text) | `gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-3.8-flash` | Replacement candidates for gpt-4o-mini |
| Not usable live | Gemini TTS models | 10 requests/min limit: too low for a call |

**Google AI Studio keys (one account, three projects):** `vaani-interpreter-free` (Default Gemini Project, **free tier**), `vaani-gemini-api-key` (project Vaani, **Tier 1 paid**), `Gemini API Key` (Gemini Project, Tier 1 paid). This project's `.env` uses the free key.

## Prompt history (what worked, what did not)
- 2 Dec: a full rewrite ("say WHY you are calling", pitch points, product facts moved to RAG) was **reverted**: in one call Gemini invented a payment reminder ("invoice 86, dated 10 Oct"). Lesson: change only the lines that need changing.
- Kept (2 Dec, 3 small edits on the v2 prompt): step 3 pitch ("we make exactly these in our own factory, at very competitive prices"); offer once: "should I share our price list on your WhatsApp, along with a free sample?"; step 4 close: "anything else about us, or shall I end the call?" and end_call only after the customer says they are done, never in the same reply as an answer.
- Verified in the 12:23 call: offer once → "anything else, or shall I end the call?" → ended only on "End the call" → full goodbye spoken → hang-up.

## Known issues
- **Fixed lines (opening, goodbye, idle) are Hindi text**; on non-Hindi calls Gemini is asked to say them in the caller's language and sometimes says them in Hindi (seen once in an English call). Fix idea: translate the tenant's fixed lines once at call start.
- **Captions:** customer's gender unknown → Hindi captions use feminine forms; captions not saved in the call record; agent captions can show words Gemini had not spoken yet when interrupted; short phrases ("That's great.") sometimes left untranslated.
- Mis-heard trade words in transcripts: "11 gauge" → "11th age", "four core" → "four coin" / "चारकोल", "sizes" → "exercises". Gemini answers from audio, so the conversation survives; captions and the saved record do not. Trade-word hints are not supported by Pipecat yet.
- 11:55 call (2 Dec): after the customer said yes to the price list and asked for the price, Gemini heard everything but stopped answering (replies 4–6 s late, each "hello" interrupted them). No quota error in the log. Not seen again after the step-4 prompt change; fallback line (speak a fixed line if no reply in 5 s) not built.
- One call (2 Dec) invented a payment reminder with a prompt that is now reverted. No guard exists against invented facts; needs scripted test calls.
- Pitch sometimes leaves out "competitive prices" (12:23 call).
- Vaani: any 0.2 s of sound interrupts the agent (backchannels like "haan"); consider a min-words start strategy.
- RAG `min_score` 0.3 is a guess; needs an eval set with the first client's real content. A knowledge lookup took 3.65 s in one call.
- `gemini-live-translator/tools/sales_bot.py`: the TTS style instruction is spoken aloud.

## Plan (from 2026-12-02)
| # | What | Exit criteria |
|---|---|---|
| 1 | Commit + this file | Done for code (2 Dec); this file and `gemini-live-translator` pending |
| 2 | Save captions in the call record | Each call JSON has `{speaker, original, translated, ms}` per sentence |
| 3 | Fixed lines in the caller's language (translate once at call start) | English/Tamil call: greeting and goodbye in that language |
| 4 | Customer gender for captions (`Lead.gender`) | Customer captions in the right grammar |
| 5 | 5-second fallback line when Gemini does not reply | The call never goes silent |
| 6 | Scripted test calls (evaluation harness) | Runs before prompt changes; catches invented facts, missed offer, early end_call |
| 7 | Demo video + resume bullet (measured numbers only) | Resume updated (30 Nov target slipped) |
| Later | Plan B (human salesman + translation), Voicelink telephony, gpt-4o-mini replacement (**before 14 Jan 2027**), Postgres | |

## Working rules for any assistant
- Learning-first: explain basics with real-life examples and C++ comparisons; brutally honest.
- **Never change a file or run a command without saying exactly what and getting a yes.**
- **Before applying a change: build it as a copy, run the tests on a trial copy, open `code --diff` for every changed file, apply only after a yes.**
- **Prompt changes: change only the lines asked for; never rewrite sections.**
- **Never open or print `.env`. Never commit secrets. Real company data stays private. No AI attribution in commits.**
- One command at a time; wait for each to finish.
