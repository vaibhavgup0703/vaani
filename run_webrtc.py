"""Shareable browser link -- test the agent from any device on your network,
no Plivo account needed.

    uvicorn run_webrtc:app --host 0.0.0.0 --port 7860

Open http://localhost:7860 yourself, or http://<your-LAN-IP>:7860 from a
phone or a friend's laptop on the same network.

Verified 2026-10-08 against the installed pipecat-ai==1.10.0
(SmallWebRTCConnection.initialize/renegotiate/get_answer, SmallWebRTCTransport
positional (connection, TransportParams)) by reading the package source in
this project's own venv -- see vaani/services.py's docstring for what else
that reading changed.
"""
import argparse
import asyncio

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from vaani.bot import run_call
from vaani.settings import settings
from vaani.tenant import CallState, Lead, Tenant
from fastapi import FastAPI, HTTPException
from vaani.settings import (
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

app = FastAPI(title="Vaani -- browser test")
CONNECTIONS: dict[str, object] = {}
TASKS: set = set()  # keep references so running calls are not garbage-collected


class OfferRequest(BaseModel):
    sdp: str
    type: str
    pc_id: str | None = None
    tenant_id: str = "demo_wires"
    shop_name: str = ""
    llm_model: str | None = None
    tts_provider: str | None = None
    pipeline: str = "cascade"
    live_model: str | None = None
    live_voice: str | None = None
    turns: str = "local"


def _check(value, choices, name: str) -> None:
    """Reject anything not on the allowed list (the browser is not trusted)."""
    if value is not None and value not in choices:
        raise HTTPException(status_code=400, detail=f"{name} must be one of {choices}")


@app.post("/api/offer")
async def offer(body: OfferRequest):
    _check(body.pipeline, PIPELINE_CHOICES, "pipeline")
    _check(body.llm_model, LLM_CHOICES, "llm_model")
    _check(body.tts_provider, TTS_CHOICES, "tts_provider")
    _check(body.live_model, LIVE_MODEL_CHOICES, "live_model")
    _check(body.live_voice, LIVE_VOICE_CHOICES, "live_voice")
    _check(body.turns, TURN_CHOICES, "turns")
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
    lead = Lead(phone="+910000000000", shop_name=body.shop_name, source="webrtc_test")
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
    )


CLIENT_HTML = """
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Vaani -- browser test</title></head>
<body style="font-family: sans-serif; max-width: 480px; margin: 40px auto;">
  <h2>Vaani -- talk to the agent</h2>
  <p>
    Shop name (what the agent should call you):
    <input id="shop" value="सूर्या इलेक्ट्रिकल्स" style="width: 100%; box-sizing: border-box;">
  </p>
  <p>
    Pipeline: <select id="pipeline">__PIPELINES__</select>
  </p>
  <p id="cascadeOpts">
    LLM: <select id="llm">__LLMS__</select>
    TTS: <select id="tts">__TTS__</select>
  </p>
  <p id="liveOpts" style="display:none">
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
const log = (m) => { document.getElementById('log').textContent += m + "\\n"; };

document.getElementById('start').onclick = async () => {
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


def _options(choices) -> str:
    return "".join(f"<option>{c}</option>" for c in choices)


# The dropdowns are generated from the same lists the server checks against,
# so the page and the server can never disagree.
PAGE_HTML = (
    CLIENT_HTML.replace("__PIPELINES__", _options(PIPELINE_CHOICES))
    .replace("__LLMS__", _options(LLM_CHOICES))
    .replace("__TTS__", _options(TTS_CHOICES))
    .replace("__LIVE_MODELS__", _options(LIVE_MODEL_CHOICES))
    .replace("__LIVE_VOICES__", _options(LIVE_VOICE_CHOICES))
    .replace("__TURNS__", _options(TURN_CHOICES))
)


@app.get("/", response_class=HTMLResponse)
async def index():
    return PAGE_HTML


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=settings.webrtc_host)
    ap.add_argument("--port", type=int, default=settings.webrtc_port)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
