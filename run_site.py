"""The public website: what Vaani is, and a "Try Vaani" call in the browser.

    python run_site.py            # http://localhost:7870

This is the ONLY server meant for the internet. It is separate from run_webrtc.py on purpose:
no dashboard, no salesman page, no tenant choice. It can only ever run the "vaani" tenant, so a
stranger has no way to reach another company's agent, prices or calls.

    GET  /                  the page (site/index.html)
    GET  /audio/<file>      the recorded sample calls
    POST /api/try           start a call: {sdp, language} -> {sdp, type, call}
    GET  /api/try/{call}    that call's summary once it is over (the id is an unguessable secret)
    POST /api/contact       the "Contact us" form: saved on the server, then sent to our Telegram
    GET  /healthz

Nobody has to say who they are. What protects the Gemini quota instead: a few calls at a time,
a limit per visitor and per day, and 3 minutes per call (tenants/vaani/config.json).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import sys
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import BaseModel, Field

from vaani import contact, demo
from vaani.bot import run_call
from vaani.captions import hub
from vaani.settings import LANGUAGES, LIVE_MODEL_CHOICES, ROOT, settings
from vaani.tenant import CallState, Lead, Tenant

TENANT_ID = "vaani"
LIVE_MODEL = LIVE_MODEL_CHOICES[0]     # gemini-3.8-live
LIVE_VOICE = "Kore"                    # a female voice: Vaani is a woman's name
SAMPLE_RATE = 16000
SITE = ROOT / "site"
HOUR, DAY = 3600, 24 * 3600
KEEP_RESULT_S = 30 * 60                # how long a visitor can still fetch their summary
KEEP_TEXT_DAYS = 30                    # the page promises this
MAX_VISITORS = 10_000                  # addresses remembered for the hourly limit

BUSY = "All demo lines are busy. Please try again in a minute or two."
TOO_MANY = "You have reached the demo limit for now. Please try again in an hour."
CLOSED_TODAY = "Today's demo calls are used up. Please come back tomorrow."

_live: set[str] = set()                                       # calls running now
_results: dict[str, dict] = {}                                # call -> {"status", "summary", "at"}
_by_visitor: dict[str, deque] = defaultdict(deque)            # address -> start times in the last hour
_today: deque = deque()                                       # start times in the last 24 hours
_tasks: set = set()                                           # keep references: running calls


def _forget_old(times: deque, age: float, now: float) -> None:
    while times and now - times[0] > age:
        times.popleft()


def _admit(visitor: str, now: float) -> None:
    """Count this call, or refuse it with a message the page can show."""
    if len(_live) >= settings.site_max_calls:
        raise HTTPException(503, BUSY)
    _forget_old(_today, DAY, now)
    if len(_today) >= settings.site_calls_per_day:
        raise HTTPException(503, CLOSED_TODAY)
    if len(_by_visitor) > MAX_VISITORS:
        for key in [k for k, times in _by_visitor.items() if not times or now - times[-1] > HOUR]:
            del _by_visitor[key]
    mine = _by_visitor[visitor]
    _forget_old(mine, HOUR, now)
    if len(mine) >= settings.site_calls_per_hour:
        raise HTTPException(429, TOO_MANY)
    mine.append(now)
    _today.append(now)


def delete_old_texts(folder: Path, now: float) -> int:
    """Delete visitors' call texts older than the page promises. Returns how many."""
    old = [f for f in folder.glob("*.json") if now - f.stat().st_mtime > KEEP_TEXT_DAYS * DAY]
    for f in old:
        f.unlink(missing_ok=True)
    return len(old)


def with_public_ip(sdp: str, ip: str) -> str:
    """Our answer with the server's public address in place of its private ones.
    The cloud forwards public-ip:port to private-ip:port unchanged, so only the address differs."""
    if not ip:
        return sdp
    return re.sub(r"(?m)^(a=candidate:\S+ \d+ udp \d+ )\d+\.\d+\.\d+\.\d+( \d+ typ host)", rf"\g<1>{ip}\g<2>", sdp)


def warm_up() -> None:
    """Load the voice libraries and models now. Otherwise the first visitor waits 10 s for hello (16 Dec)."""
    started = time.time()
    from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
    from pipecat.processors.aggregators import llm_response_universal  # noqa: F401
    from pipecat.services.google.gemini_live import llm  # noqa: F401
    from pipecat.transports.smallwebrtc import transport  # noqa: F401
    from pipecat.utils.string import match_endofsentence
    from pipecat.workers import runner  # noqa: F401

    from vaani import services

    match_endofsentence("Ready. Go.")   # needs NLTK's punkt_tab data: if it is missing, fail here and not in every call
    services.build_vad()
    LocalSmartTurnAnalyzerV3()
    logger.info(f"voice libraries loaded in {time.time() - started:.1f} s")


async def _housekeeping() -> None:
    while True:
        try:
            if n := delete_old_texts(settings.demo_calls_dir, time.time()):
                logger.info(f"deleted {n} demo call text(s) older than {KEEP_TEXT_DAYS} days")
        except OSError as e:
            logger.warning(f"could not delete old demo calls: {e}")
        try:
            if n := await asyncio.to_thread(contact.forget_old, time.time()):
                logger.info(f"deleted {n} contact message(s) older than {contact.KEEP_DAYS} days")
        except OSError as e:
            logger.warning(f"could not delete old contact messages: {type(e).__name__}")
        await asyncio.sleep(HOUR)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Tenant.load(TENANT_ID)       # fail at start, not on the first visitor's call
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        logger.warning("Telegram is not set up: contact messages are only saved on the server")
    await asyncio.to_thread(warm_up)
    cleaner = asyncio.create_task(_housekeeping())
    yield
    cleaner.cancel()


app = FastAPI(title="Vaani", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class TryRequest(BaseModel):
    sdp: str = Field(max_length=20_000)
    language: str


class _Page:
    """The visitor's page as a caption viewer: what captions.hub sends goes down the call's own
    data channel, so nobody else can read it."""

    def __init__(self, connection):
        self._connection = connection

    async def send_json(self, message: dict) -> None:
        self._connection.send_app_message(message)


@app.post("/api/try")
async def start_call(body: TryRequest, request: Request):
    if body.language not in LANGUAGES:
        raise HTTPException(400, "Unknown language")
    # Behind Caddy the visitor's address comes from X-Forwarded-For (uvicorn proxy_headers, see main).
    _admit(request.client.host if request.client else "", time.time())

    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    call = secrets.token_urlsafe(16)
    _live.add(call)                         # before the first await, so two visitors cannot share a line
    try:
        # No STUN on our side: we are told our public address, and asking would add up to 5 s.
        connection = SmallWebRTCConnection()
        await connection.initialize(sdp=body.sdp, type="offer")
        answer = connection.get_answer()
    except Exception as e:
        _live.discard(call)
        logger.warning(f"bad call offer: {type(e).__name__}: {e}")
        raise HTTPException(400, "Could not start the call")
    _results[call] = {"status": "live", "summary": None, "at": time.time()}
    task = asyncio.create_task(_run(call, connection, body.language))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"sdp": with_public_ip(answer["sdp"], settings.site_public_ip), "type": answer["type"], "call": call}


async def _run(call: str, connection, language: str) -> None:
    from pipecat.transports.base_transport import TransportParams
    from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

    now = time.time()
    for old in [c for c, r in _results.items() if now - r["at"] > KEEP_RESULT_S]:
        del _results[old]
    tenant = Tenant.load(TENANT_ID)
    state = CallState(tenant_id=TENANT_ID, lead=Lead(phone="", source="website", language=language),
                      direction="website_demo")
    page = _Page(connection)
    hub.join(call, page, language)          # same language as the call: captions need no translation
    demo.SCREENS[state.call_id] = connection.send_app_message

    @connection.event_handler("closed")
    async def on_closed(_):
        _live.discard(call)                 # the line is free again while the summary is written

    failed = False

    async def on_failure(error: str) -> None:
        # Mostly the free Gemini quota. Tell the visitor and hang up; never leave them in silence.
        nonlocal failed
        if failed:
            return                          # Pipecat connects twice, so it can fail twice
        failed = True
        logger.error(f"demo call stopped: {error}")
        connection.send_app_message({"type": "unavailable", "message": BUSY})
        await asyncio.sleep(0.5)            # let the message leave before the line closes
        await connection.disconnect()

    try:
        await run_call(
            SmallWebRTCTransport(connection, TransportParams(
                audio_in_enabled=True, audio_out_enabled=True,
                audio_in_sample_rate=SAMPLE_RATE, audio_out_sample_rate=SAMPLE_RATE)),
            tenant, state, sample_rate=SAMPLE_RATE, handle_sigint=False,
            pipeline="gemini_live", live_model=LIVE_MODEL, live_voice=LIVE_VOICE, room=call,
            on_failure=on_failure)
    except Exception as e:
        logger.error(f"demo call failed: {type(e).__name__}: {e}")
    finally:
        hub.leave(call, page)
        demo.SCREENS.pop(state.call_id, None)
        _live.discard(call)
        _results[call] = {"status": "done", "summary": state.extraction, "at": time.time(),
                          "error": BUSY if failed else None}


@app.get("/api/try/{call}")
async def call_result(call: str):
    r = _results.get(call)
    if r is None:
        raise HTTPException(404, "No such call")
    return {"status": r["status"], "summary": r["summary"], "error": r.get("error")}


class ContactRequest(BaseModel):
    # Rough caps only, so a huge body is refused at once; contact.check() holds the real limits.
    business: str = Field("", max_length=1000)
    phone: str = Field("", max_length=1000)
    email: str = Field("", max_length=1000)
    message: str = Field("", max_length=5000)
    website: str = Field("", max_length=1000)   # hidden on the page: only a bot fills it in


@app.post("/api/contact")
async def contact_us(body: ContactRequest, request: Request, background: BackgroundTasks):
    if body.website.strip():
        return {"ok": True}                     # a bot: it is told yes, and nothing is kept or sent
    values, errors = contact.check(body.model_dump())
    if errors:
        return JSONResponse({"ok": False, "errors": errors}, status_code=400)
    if refused := contact.admit(request.client.host if request.client else "", time.time()):
        raise HTTPException(429, refused)
    item = contact.entry(values)
    if not await asyncio.to_thread(contact.save, item):
        raise HTTPException(503, contact.NOT_SAVED)
    background.add_task(contact.notify, item)   # after the answer: Telegram can take seconds
    return {"ok": True}


@app.get("/healthz")
async def healthz():
    return {"ok": True, "live_calls": len(_live)}


@app.get("/", response_class=HTMLResponse)
async def page():
    nonce = secrets.token_urlsafe(16)      # only our own <script>/<style> may run
    config = {"languages": LANGUAGES, "contactEmail": settings.site_contact_email,
              "contactTelegram": settings.site_contact_telegram,
              "stun": settings.stun_url, "maxSeconds": Tenant.load(TENANT_ID).agent["max_call_seconds"]}
    # "<" is escaped so no value can close the <script> tag it is printed in.
    html = (SITE / "index.html").read_text(encoding="utf-8") \
        .replace("__NONCE__", nonce).replace("__CONFIG__", json.dumps(config).replace("<", "\\u003c"))
    return HTMLResponse(html, headers={
        "Cache-Control": "no-cache",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "X-Content-Type-Options": "nosniff",
        "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                   "connect-src 'self'; media-src 'self'; img-src 'self' data:; base-uri 'none'; "
                                   "form-action 'none'; frame-ancestors 'none'",
    })


app.mount("/audio", StaticFiles(directory=SITE / "audio"), name="audio")


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="stays on this PC; on the server Caddy forwards https to it")
    ap.add_argument("--port", type=int, default=7870)
    args = ap.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="INFO")   # DEBUG lines contain what visitors said
    # Trust X-Forwarded-For only from this machine (Caddy), or a visitor could fake their address.
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=True, forwarded_allow_ips="127.0.0.1")
