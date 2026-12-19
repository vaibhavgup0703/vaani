# Developer notes (the original README, moved here on 19 Dec 2026)

Kept for its setup details and Pipecat 1.10 facts. Some parts are dated: the test count, and the Plivo steps (telephony is not live yet). Current state: [STATUS.md](../STATUS.md).


A Hindi/Hinglish sales agent on Pipecat (real clients: `tenants/<id>/`, kept on this PC only). This folder
already has a real venv with `pipecat-ai==1.10.0`, `plivo`, `sarvamai` and
`openai` installed -- so unlike the sandbox build this was first written in,
every Pipecat call below was checked against your actual installed package
source, not guessed from docs.

```
 1. run_local.py     one machine, your own mic           <- do this first
 2. run_webrtc.py     shareable browser link, any device  <- then this
 3. server.py + vaani/telephony/plivo.py   real calls     <- once Plivo signup works
```

`vaani/` (prompt, tools, compliance, post-call, bot pipeline) is transport-
agnostic -- the same `run_call()` drives all three.

## What changed from the two files already here

`bot.py` and `server.py` at the project root were your own earlier spike (a
single-prompt "friend calling a friend" demo wired straight to Plivo) --
useful because it proved the install works, and its exact import paths are
what confirmed the API facts below. The real agent now lives in `vaani/`:
tenant config as data, compliance gate, post-call extraction, cost controls.
Point `server.py` (now rewritten, at the root) at Plivo once you're ready;
nothing in your old `bot.py` is needed anymore.

## Two API facts this rebuild is built on (verified against your venv)

1. **Sarvam TTS: bulbul:v2 is dead.** The API now rejects it. Everything
   here uses bulbul:v3 (`tenants/<client>/config.json`'s voice is now
   `rahul`, a v3 male voice -- the old `abhilash` was v2-only).
2. **VAD moved off the transport.** In 1.10.0 you attach it to the LLM
   context aggregator (`LLMUserAggregatorParams(vad_analyzer=...)`), not to
   `TransportParams` -- that field doesn't exist anymore. `vaani/bot.py`
   does this correctly; if you're reading older Pipecat examples elsewhere,
   expect this to trip you up.

One more thing worth knowing: your venv has `pipecat.flows` installed --
Pipecat's own graph/node workflow system. That's a ready-made version of the
"split the prompt into stages" idea in the TODO bag below; worth reading
before building that by hand.

## Setup

```powershell
cd D:\Projects\dynamic-outbound-voice-agent
.venv\Scripts\Activate.ps1
pip install -r requirements.txt        # adds the webrtc extra to what you have
```

Then open `.env` and add the lines from `.env.example` that aren't already
there (STT_PROVIDER, TTS_PROVIDER, SARVAM_STT_MODEL, SARVAM_TTS_MODEL,
WEBRTC_HOST, WEBRTC_PORT, PUBLIC_HOST, VAD_STOP_SECS, ALLOWED_TEST_NUMBERS).
Your existing PLIVO_*/OPENAI_API_KEY/SARVAM_API_KEY lines are reused as-is.

```powershell
python -m unittest discover -s tests -v   # 11 tests, no keys/Pipecat needed
```

## Step 1: talk to it on your own machine

```powershell
python run_local.py --shop "सूर्या इलेक्ट्रिकल्स"
```

Headphones on (echo cancellation isn't set up). After Ctrl+C or the agent
calling `end_call`, open `data\calls\<id>.json` for the transcript,
extraction and events.

## Step 2: shareable browser link

```powershell
uvicorn run_webrtc:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860`, or `http://<your-LAN-IP>:7860` from your phone.
Click **Start call**, allow the mic. To let someone off your network test
it: `ngrok http 7860`.

## Step 3 (later): real phone calls

Once Plivo signup works:

```powershell
uvicorn server:app --port 8000
ngrok http 8000      # then set PUBLIC_HOST to the ngrok hostname (no https://)
curl -X POST localhost:8000/calls -H "content-type: application/json" `
  -d '{\"tenant_id\":\"demo_wires\",\"phone\":\"+91XXXXXXXXXX\",\"shop_name\":\"सूर्या इलेक्ट्रिकल्स\"}'
```

The compliance gate in `vaani/compliance.py` refuses any number not in
`ALLOWED_TEST_NUMBERS`. Real leads need DLT registration, a 140-series
number and NDNC scrubbing first -- don't remove the allowlist before then.

**What won't carry over from WebRTC testing:** audio is 8kHz mu-law on
Plivo vs. 16kHz on WebRTC (re-check STT accuracy); network jitter differs
(re-tune `VAD_STOP_SECS`); voicemail/AMD and DTMF have no WebRTC equivalent.

## The public website ("Try Vaani")

    python run_site.py        # http://localhost:7870

A separate server for strangers: it runs only the tenant `vaani` (`tenants/vaani`, `vaani/demo.py`), needs no
phone number or login, and limits calls per visitor and per day. Never put `run_webrtc.py` or `server.py` on the
internet: they have no such limits. Putting it online: [deploy/README.md](../deploy/README.md).

## Layout

```
run_local.py                 mic + speakers
run_webrtc.py                 browser link (FastAPI /api/offer + a client page)
server.py                       Plivo phone calls
vaani/
  settings.py                    .env -> Settings
  tenant.py                       tenant config loader, Lead, CallState
  prompt.py                        tenant + lead -> compact system prompt
  services.py                       STT/TTS/LLM/VAD factory (all Pipecat service imports)
  bot.py                              the pipeline: one call = one run
  tools.py                             end_call, mark_dnc, flag_human
  postcall.py                           transcript -> strict JSON record
  compliance.py                          pre-dial gate (allowlist, hours, DNC)
  store.py                                 saves each call to data/calls/<id>.json
  telephony/plivo.py                        dial, answer XML, transport
tenants/demo_wires/config.json       a made-up business, as data (real clients stay on this PC)
db/schema.sql                         target Postgres schema
tests/test_core.py                     11 tests needing no keys/Pipecat
```

## TODO bag (not started)

- Graph/node workflow: look at `pipecat.flows` (already installed) before building this by hand.
- Test Chat mode: text-only harness for fast prompt iteration without STT/TTS cost.
- MCP server over `tenants/*/config.json` for conversational tenant-config editing.

## Other next milestones

1. Pre-rendered audio cache for fixed lines (opening, closings).
2. Postgres: migrate `store.py`/`SESSIONS` to `db/schema.sql`.
3. Voicemail/IVR detection on the first utterance (telephony only).
4. WhatsApp: template to interested leads, visiting-card OCR.
5. Inbound callbacks: caller-ID lookup in `contacts`, same agent with history.
6. LLM escalation: small model by default, stronger model for tricky turns.
