"""Shareable browser link -- test the agent from any device on your network,
no Plivo account needed.

    python run_webrtc.py            # http://localhost:7860 (this PC only: phones block the mic on http)
    python run_webrtc.py --https    # https://<your-LAN-IP>:7860 from a phone on the same Wi-Fi

Two pages, joined by a room name:
    /        the customer: talks to the agent ("My language" = what the agent speaks)
    /sales   the salesman: live captions of both sides in HIS language (no audio)

And /calls: the dashboard with all saved calls (vaani/dashboard.py, needs DASHBOARD_PASSWORD).

Verified 2026-10-08 against the installed pipecat-ai==1.10.0
(SmallWebRTCConnection.initialize/renegotiate/get_answer, SmallWebRTCTransport
positional (connection, TransportParams)) by reading the package source in
this project's own venv -- see vaani/services.py's docstring for what else
that reading changed.
"""
import argparse
import asyncio
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vaani import db
from vaani.bot import run_call
from vaani.captions import hub
from vaani.compliance import normalize_in
from vaani.dashboard import router as dashboard_router
from vaani.tenant import CallState, Lead, Tenant
from vaani.settings import (
    DEFAULT_LANGUAGE,
    LANGUAGE_CHOICES,
    LANGUAGES,
    LIVE_MODEL_CHOICES,
    LIVE_VOICE_CHOICES,
    LLM_CHOICES,
    PIPELINE_CHOICES,
    TTS_CHOICES,
    TURN_CHOICES,
    settings,
)

# --- File logging (added 2026-11-02) --------------------------------------
# logs/debug.log    : everything, same as the terminal
# logs/timeline.log : only key events (who spoke when, latencies), easy to read
# The logs/ folder is git-ignored because it contains call transcripts.
from pathlib import Path

from loguru import logger

_LOG_DIR = Path(__file__).resolve().parent / "logs"
_LOG_DIR.mkdir(exist_ok=True)
logger.add(_LOG_DIR / "debug.log", level="DEBUG", rotation="10 MB", retention=5, encoding="utf-8")

_KEY = (
    "User started speaking",
    "User stopped speaking",
    "Bot started speaking",
    "Bot stopped speaking",
    "broadcasting interruption",
    "TTFB",
    "Generating TTS",
    "prompt tokens",
)


def _timeline(record):
    return any(k in record["message"] for k in _KEY)


logger.add(
    _LOG_DIR / "timeline.log",
    level="DEBUG",
    filter=_timeline,
    format="{time:HH:mm:ss.SSS}  {message}",
    encoding="utf-8",
)
# ---------------------------------------------------------------------------

WEBRTC_SAMPLE_RATE = 16000

DB_DOWN = ("The database is not running: calls have no customer memory and do not appear in /calls. "
           "Start Docker Desktop and the vaani-db container, then restart this server.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """At server start: say loudly if the database is down; if it is up, catch up on missed calls."""
    if db.enabled():
        if await db.reachable():
            if added := await db.save_missed_calls():
                logger.info(f"db: added {added} call(s) that happened while the database was down")
        else:
            logger.error(DB_DOWN)
    yield


app = FastAPI(title="Vaani -- browser test", lifespan=lifespan)
app.include_router(dashboard_router)      # /calls
CONNECTIONS: dict[str, object] = {}
TASKS: set = set()  # keep references so running calls are not garbage-collected


class OfferRequest(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    tenant_id: str = settings.default_tenant
    shop_name: str = ""
    llm_model: str | None = None
    tts_provider: str | None = None
    pipeline: str = "cascade"
    live_model: str | None = None
    live_voice: str | None = None
    turns: str = "local"
    language: str = DEFAULT_LANGUAGE   # the customer's "My language": what the agent speaks
    room: str = "demo"                 # the salesman's caption page joins the same room
    gender: str | None = "male"        # the customer's, for caption grammar: male | female | None
    phone: str = ""                    # the customer's mobile number: one number = one customer in the database


ROOM_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _check(value, choices, name: str) -> None:
    """Reject anything not on the allowed list (the browser is not trusted)."""
    if value is not None and value not in choices:
        raise HTTPException(status_code=400, detail=f"{name} must be one of {choices}")


def _check_room(room: str) -> None:
    if not ROOM_RE.match(room):
        raise HTTPException(status_code=400, detail="room: 1-32 letters, digits, _ or -")


@app.get("/api/status")
async def status():
    """For the test page's warning. ok | down | off (no DATABASE_URL)."""
    if not db.enabled():
        return {"database": "off"}
    return {"database": "ok" if await db.reachable() else "down"}


@app.post("/api/offer")
async def offer(body: OfferRequest):
    _check(body.pipeline, PIPELINE_CHOICES, "pipeline")
    _check(body.llm_model, LLM_CHOICES, "llm_model")
    _check(body.tts_provider, TTS_CHOICES, "tts_provider")
    _check(body.live_model, LIVE_MODEL_CHOICES, "live_model")
    _check(body.live_voice, LIVE_VOICE_CHOICES, "live_voice")
    _check(body.turns, TURN_CHOICES, "turns")
    _check(body.language, LANGUAGE_CHOICES, "language")
    _check(body.gender or None, ("male", "female"), "gender")
    _check_room(body.room)
    try:
        body.phone = normalize_in(body.phone)   # E.164 (+91...), the key for this customer's calls
    except ValueError:
        # Generic message: the number is not echoed back.
        raise HTTPException(status_code=400, detail="phone: a 10-digit Indian mobile number, e.g. 98765 43210")
    if body.pipeline == "cascade" and body.language != DEFAULT_LANGUAGE:
        raise HTTPException(status_code=400, detail="the cascade pipeline speaks Hindi only; use gemini_live")
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    if body.pc_id and body.pc_id in CONNECTIONS:
        connection = CONNECTIONS[body.pc_id]
        await connection.renegotiate(sdp=body.sdp, type=body.type)
    else:
        connection = SmallWebRTCConnection()
        await connection.initialize(sdp=body.sdp, type=body.type)

        @connection.event_handler("closed")
        async def on_closed(conn):
            CONNECTIONS.pop(conn.pc_id, None)

        CONNECTIONS[connection.pc_id] = connection
        # Start the agent NOW, not on the "connected" event. Pipecat withholds
        # that event until the transport has started (it waits for the pipeline
        # to be ready), so waiting for it here would deadlock: no pipeline, no
        # event, silence.
        task = asyncio.create_task(_run_agent(connection, body))
        TASKS.add(task)
        task.add_done_callback(TASKS.discard)

    answer = connection.get_answer()
    return answer


async def _run_agent(connection, body: OfferRequest) -> None:
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    from vaani import services

    tenant = Tenant.load(body.tenant_id)
    lead = Lead(phone=body.phone, shop_name=body.shop_name, source="webrtc_test",
                language=body.language, gender=body.gender or None)
    state = CallState(tenant_id=body.tenant_id, lead=lead, direction="webrtc_test")

    transport = SmallWebRTCTransport(
        connection,
        TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=WEBRTC_SAMPLE_RATE,
            audio_out_sample_rate=WEBRTC_SAMPLE_RATE,
        ),
    )
    await run_call(
        transport,
        tenant,
        state,
        sample_rate=WEBRTC_SAMPLE_RATE,
        telephony=False,
        has_client_handshake=True,
        handle_sigint=False,  # uvicorn owns Ctrl+C here
        llm_model=body.llm_model,
        tts_provider=body.tts_provider,
        pipeline=body.pipeline,
        live_model=body.live_model,
        live_voice=body.live_voice,
        turns=body.turns,
        room=body.room,
    )


@app.websocket("/ws/captions/{room}")
async def captions_ws(ws: WebSocket, room: str, lang: str = DEFAULT_LANGUAGE):
    """The salesman's page: receives {"type": "caption", ...} messages, sends nothing."""
    if not ROOM_RE.match(room) or lang not in LANGUAGE_CHOICES:
        await ws.close(code=1008)   # policy violation: bad room or language
        return
    await ws.accept()
    hub.join(room, ws, lang)
    try:
        while True:
            await ws.receive_text()   # only to notice when the tab closes
    except WebSocketDisconnect:
        pass
    finally:
        hub.leave(room, ws)


CLIENT_HTML = """
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Vaani -- browser test</title></head>
<body style="font-family: sans-serif; max-width: 480px; margin: 40px auto;">
  <h2>Vaani -- talk to the agent</h2>
  <p id="dbWarning" role="alert" hidden style="background:#fdecea; color:#8a1c0d; padding:10px; border-radius:6px;"></p>
  <p>
    Shop name (what the agent should call you):
    <input id="shop" value="सूर्या इलेक्ट्रिकल्स" style="width: 100%; box-sizing: border-box;">
  </p>
  <p>
    Phone: <input id="phone" type="tel" placeholder="98765 43210" size="14" required>
    <small>(the same number = the same customer in the database)</small>
  </p>
  <p>
    I am: <select id="gender"><option value="male">Male</option><option value="female">Female</option>
    <option value="">Not set</option></select>
    <small>(grammar of your captions on the salesman's page)</small>
  </p>
  <p>
    Room: <input id="room" value="demo" size="10">
    <small>the salesman opens <a id="salesLink" href="/sales?room=demo" target="_blank">/sales</a>
    with the same room to see live captions</small>
  </p>
  <p>
    Pipeline: <select id="pipeline">__PIPELINES__</select>
  </p>
  <p id="cascadeOpts">
    LLM: <select id="llm">__LLMS__</select>
    TTS: <select id="tts">__TTS__</select>
  </p>
  <p id="liveOpts" style="display:none">
    My language: <select id="language">__LANGUAGES__</select>
    <small>(the agent speaks this)</small><br>
    Model: <select id="liveModel">__LIVE_MODELS__</select><br>
    Voice: <select id="liveVoice">__LIVE_VOICES__</select>
    Turns: <select id="turns">__TURNS__</select><br>
    <small>Turns = who decides you have finished speaking. "gemini" turns OFF the
    silence check and the goodbye grace.</small>
  </p>
  <button id="start">Start call</button>
  <button id="stop" disabled>End call</button>
  <audio id="remoteAudio" autoplay></audio>
  <pre id="log" style="background:#f4f4f4; padding:8px; height:200px; overflow:auto;"></pre>

<script>
let pc, pcId;
const $ = (id) => document.getElementById(id);
const showOpts = () => {
  const live = $('pipeline').value === 'gemini_live';
  $('liveOpts').style.display = live ? '' : 'none';
  $('cascadeOpts').style.display = live ? 'none' : '';
};
$('pipeline').onchange = showOpts;
const syncSalesLink = () => { $('salesLink').href = '/sales?room=' + encodeURIComponent($('room').value); };
$('room').oninput = syncSalesLink;
// On reload the browser restores the last dropdown/input values without firing
// onchange, so sync the page to whatever is selected when it is shown.
const syncPage = () => { showOpts(); syncSalesLink(); };
syncPage();
window.addEventListener('pageshow', syncPage);   // also after Back/Forward (page cache)
const log = (m) => { document.getElementById('log').textContent += m + "\\n"; };

// Without the database a call still works, but the agent remembers nothing: say so before the call.
const checkDatabase = async () => {
  const s = await fetch('/api/status').then(r => r.json()).catch(() => ({}));
  $('dbWarning').hidden = s.database !== 'down' && s.database !== 'off';
  $('dbWarning').textContent = s.database === 'off'
    ? 'The database is switched off (no DATABASE_URL in .env): no customer memory, no dashboard.' : '__DB_DOWN__';
};
checkDatabase();

document.getElementById('start').onclick = async () => {
  checkDatabase();
  document.getElementById('start').disabled = true;
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  pc = new RTCPeerConnection();
  stream.getTracks().forEach(t => pc.addTrack(t, stream));
  pc.ontrack = (e) => { document.getElementById('remoteAudio').srcObject = e.streams[0]; };
  pc.onconnectionstatechange = () => log("connection: " + pc.connectionState);

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);

  const resp = await fetch('/api/offer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      sdp: offer.sdp, type: offer.type,
      shop_name: document.getElementById('shop').value,
      pipeline: $('pipeline').value,
      llm_model: $('llm').value,
      tts_provider: $('tts').value,
      live_model: $('liveModel').value,
      live_voice: $('liveVoice').value,
      turns: $('turns').value,
      // The cascade speaks Hindi only; the language choice applies to gemini_live.
      language: $('pipeline').value === 'gemini_live' ? $('language').value : 'hi-IN',
      room: $('room').value,
      gender: $('gender').value,
      phone: $('phone').value,   // sent in the body, never in the URL
    }),
  });
  const answer = await resp.json();
  if (!resp.ok) { log("error: " + JSON.stringify(answer)); document.getElementById('start').disabled = false; return; }
  pcId = answer.pc_id;
  await pc.setRemoteDescription(answer);
  document.getElementById('stop').disabled = false;
  log("call started -- say hello");
};

document.getElementById('stop').onclick = () => {
  if (pc) pc.close();
  document.getElementById('start').disabled = false;
  document.getElementById('stop').disabled = true;
  log("call ended");
};
</script>
</body>
</html>
"""


SALES_HTML = """
<!doctype html>
<html>
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vaani -- salesman captions</title></head>
<body style="font-family: sans-serif; max-width: 640px; margin: 24px auto; padding: 0 12px;">
  <h2>Vaani -- live captions</h2>
  <p>
    Room: <input id="room" size="10">
    My language: <select id="lang">__LANGUAGES__</select>
    <button id="join">Watch</button>
    <span id="status" style="color:#666"></span>
  </p>
  <div id="captions"></div>

<script>
const $ = (id) => document.getElementById(id);
$('room').value = new URLSearchParams(location.search).get('room') || 'demo';
let ws;
const status = (m) => { $('status').textContent = m; };

$('join').onclick = () => {
  if (ws) ws.close();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/captions/${encodeURIComponent($('room').value)}?lang=${$('lang').value}`);
  ws.onopen = () => status('watching room "' + $('room').value + '"');
  ws.onclose = () => status('not connected');
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type !== 'caption') return;
    const row = document.createElement('div');
    row.style.cssText = 'margin:8px 0; padding:8px; border-radius:6px; background:' +
                        (m.speaker === 'agent' ? '#eef4ff' : '#f4f4f4');
    const who = document.createElement('b');
    who.textContent = (m.speaker === 'agent' ? 'Agent' : 'Customer') + ': ';
    const text = document.createElement('span');
    text.textContent = m.text;            // textContent, never innerHTML: call text is untrusted
    row.append(who, text);
    if (m.text !== m.original) {
      const orig = document.createElement('div');
      orig.style.cssText = 'color:#888; font-size:0.85em';
      orig.textContent = m.original + '  (' + m.translate_ms + ' ms)';
      row.append(orig);
    }
    $('captions').append(row);
    row.scrollIntoView({ block: 'end' });
  };
};
</script>
</body>
</html>
"""


def _options(choices) -> str:
    return "".join(f"<option>{c}</option>" for c in choices)


def _language_options() -> str:
    return "".join(f'<option value="{code}">{name}</option>' for code, name in LANGUAGES.items())


# The dropdowns are generated from the same lists the server checks against,
# so the page and the server can never disagree.
PAGE_HTML = (
    CLIENT_HTML.replace("__PIPELINES__", _options(PIPELINE_CHOICES))
    .replace("__DB_DOWN__", DB_DOWN)
    .replace("__LLMS__", _options(LLM_CHOICES))
    .replace("__TTS__", _options(TTS_CHOICES))
    .replace("__LIVE_MODELS__", _options(LIVE_MODEL_CHOICES))
    .replace("__LIVE_VOICES__", _options(LIVE_VOICE_CHOICES))
    .replace("__TURNS__", _options(TURN_CHOICES))
    .replace("__LANGUAGES__", _language_options())
)
SALES_PAGE_HTML = SALES_HTML.replace("__LANGUAGES__", _language_options())


@app.get("/", response_class=HTMLResponse)
async def index():
    return PAGE_HTML


@app.get("/sales", response_class=HTMLResponse)
async def sales_page():
    return SALES_PAGE_HTML


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=settings.webrtc_host)
    ap.add_argument("--port", type=int, default=settings.webrtc_port)
    ap.add_argument("--https", action="store_true",
                    help="self-signed HTTPS so phones on the same Wi-Fi can use the mic")
    args = ap.parse_args()
    if args.https:
        from vaani.certs import ensure_cert

        cert, key, ips = ensure_cert(Path(__file__).resolve().parent / "certs")
        print(f"Customer: https://localhost:{args.port}/  or  " +
              "  ".join(f"https://{ip}:{args.port}/" for ip in ips))
        print(f"Salesman: same address + /sales   (each device warns once about the certificate)")
        uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=str(cert), ssl_keyfile=str(key))
    else:
        uvicorn.run(app, host=args.host, port=args.port)
