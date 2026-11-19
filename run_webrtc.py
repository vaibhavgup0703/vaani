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
from vaani.settings import LLM_CHOICES, TTS_CHOICES, settings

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


@app.post("/api/offer")
async def offer(body: OfferRequest):
    if body.llm_model and body.llm_model not in LLM_CHOICES:
        raise HTTPException(status_code=400, detail=f"llm_model must be one of {LLM_CHOICES}")
    if body.tts_provider and body.tts_provider not in TTS_CHOICES:
        raise HTTPException(status_code=400, detail=f"tts_provider must be one of {TTS_CHOICES}")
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
        task = asyncio.create_task(_run_agent(connection, body.tenant_id, body.shop_name, body.llm_model, body.tts_provider))
        TASKS.add(task)
        task.add_done_callback(TASKS.discard)

    answer = connection.get_answer()
    return answer


async def _run_agent(connection, tenant_id: str, shop_name: str, llm_model: str | None, tts_provider: str | None) -> None:
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    from vaani import services

    tenant = Tenant.load(tenant_id)
    lead = Lead(phone="+910000000000", shop_name=shop_name, source="webrtc_test")
    state = CallState(tenant_id=tenant_id, lead=lead, direction="webrtc_test")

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
        llm_model=llm_model,
        tts_provider=tts_provider,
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
    LLM: <select id="llm"><option>gpt-4o-mini</option><option>gpt-4.1-mini</option></select>
    TTS: <select id="tts"><option>sarvam</option><option>cartesia</option></select>
  </p>
  <button id="start">Start call</button>
  <button id="stop" disabled>End call</button>
  <audio id="remoteAudio" autoplay></audio>
  <pre id="log" style="background:#f4f4f4; padding:8px; height:200px; overflow:auto;"></pre>

<script>
let pc, pcId;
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
      llm_model: document.getElementById('llm').value,
      tts_provider: document.getElementById('tts').value,
    }),
  });
  const answer = await resp.json();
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


@app.get("/", response_class=HTMLResponse)
async def index():
    return CLIENT_HTML


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=settings.webrtc_host)
    ap.add_argument("--port", type=int, default=settings.webrtc_port)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
