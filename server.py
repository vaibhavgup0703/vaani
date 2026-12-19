"""Real phone calls via Plivo. Inert until a Plivo account exists --
use run_webrtc.py until then.

    uvicorn server:app --port 8000
    ngrok http 8000
    curl -X POST localhost:8000/calls -H 'content-type: application/json' \\
      -d '{"tenant_id":"demo_wires","phone":"+91XXXXXXXXXX","shop_name":"सूर्या इलेक्ट्रिकल्स"}'

The compliance gate in vaani/compliance.py refuses any number not in
ALLOWED_TEST_NUMBERS. Don't remove that allowlist until DLT registration,
a 140-series number and NDNC scrubbing are in place.
"""
import uuid

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket
from loguru import logger

from vaani.bot import run_call
from vaani.compliance import check_can_dial, normalize_in
from vaani.settings import settings
from vaani.telephony import plivo as telephony
from vaani.tenant import CallState, Lead, Tenant

PLIVO_SAMPLE_RATE = 8000

app = FastAPI(title="Vaani -- phone calls")
SESSIONS: dict[str, CallState] = {}  # migrates to db/schema.sql's dial_queue/calls


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/calls")
async def create_call(payload: dict):
    tenant_id = payload.get("tenant_id", settings.default_tenant)
    phone = payload.get("phone")
    if not phone:
        raise HTTPException(400, "missing 'phone'")

    gate = check_can_dial(phone, allowlist=settings.allowed_test_numbers)
    if not gate.ok:
        raise HTTPException(403, gate.reason)

    tenant = Tenant.load(tenant_id)  # raises TenantConfigError -> 500 if missing
    lead = Lead(
        phone=normalize_in(phone),
        shop_name=payload.get("shop_name", ""),
        contact_name=payload.get("contact_name", ""),
        city=payload.get("city", ""),
        source=payload.get("source", "manual"),
        form_answers=payload.get("form_answers", {}),
    )
    session_id = uuid.uuid4().hex[:12]
    SESSIONS[session_id] = CallState(tenant_id=tenant_id, lead=lead, direction="outbound")

    request_uuid = telephony.place_call(lead.phone, session_id)
    logger.info(f"Dialing {lead.phone} (session {session_id}): plivo request_uuid={request_uuid}")
    return {"session_id": session_id, "request_uuid": request_uuid}


@app.api_route("/plivo/answer/{session_id}", methods=["GET", "POST"])
async def plivo_answer(session_id: str):
    if session_id not in SESSIONS:
        raise HTTPException(404, "unknown session")
    return Response(content=telephony.answer_xml(session_id), media_type="application/xml")


@app.api_route("/plivo/hangup/{session_id}", methods=["GET", "POST"])
async def plivo_hangup(session_id: str, request: Request):
    state = SESSIONS.get(session_id)
    if state and not state.ended_at:
        form = await request.form()
        state.ended_by = state.ended_by or "caller_hangup"
        state.end_reason = state.end_reason or form.get("HangupCause", "unknown")
    return {"ok": True}


@app.websocket("/ws/{session_id}")
async def media_ws(session_id: str, websocket: WebSocket):
    state = SESSIONS.get(session_id)
    if not state:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    transport, stream_id, call_id = await telephony.build_transport(websocket)
    state.log("plivo_stream_started", stream_id=stream_id, call_id=call_id)

    tenant = Tenant.load(state.tenant_id)
    await run_call(
        transport,
        tenant,
        state,
        sample_rate=PLIVO_SAMPLE_RATE,
        telephony=True,
        has_client_handshake=True,
    )


@app.get("/calls/{session_id}")
async def call_status(session_id: str):
    state = SESSIONS.get(session_id)
    if not state:
        raise HTTPException(404, "unknown session")
    return state.to_dict()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000)
