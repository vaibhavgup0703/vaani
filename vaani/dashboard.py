"""The /calls dashboard: what happened on every call. Read-only.

    GET  /calls                   the page (dashboard.html); shows a login box first
    POST /api/dashboard/login     {"password": ...} -> session cookie
    POST /api/dashboard/logout
    GET  /api/calls               latest calls + who is still waiting for a price list
    GET  /api/calls/{call_id}     one call: summary, transcript, what the agent was told

It shows customers' names and phone numbers, and the test server listens on the whole
Wi-Fi, so:
- no DASHBOARD_PASSWORD in .env (or a short one) = dashboard OFF
- other devices must use https (run_webrtc.py --https); plain http only works on this PC,
  because over http anyone on the Wi-Fi could read the password
- one tenant per server (DASHBOARD_TENANT): the browser cannot ask for another company's calls
"""
from __future__ import annotations

import asyncio
import hmac
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

from vaani import db
from vaani.compliance import _dnc_numbers
from vaani.settings import settings

PAGE = Path(__file__).with_name("dashboard.html")
COOKIE = "vaani_session"
SESSION_S = 12 * 3600
MIN_PASSWORD = 12
MAX_FAILURES = 5              # wrong passwords from one address...
BLOCK_S = 60                  # ...before it has to wait this long
WRONG_PASSWORD_WAIT_S = 1
CALL_LIMIT = 200              # newest calls shown
LOOPBACK = ("127.0.0.1", "::1")

# In memory on purpose: a restart logs everyone out, and nothing secret is stored on disk.
_sessions: dict[str, float] = {}                # token -> expiry (epoch seconds)
_failures: dict[str, tuple[int, float]] = {}    # address -> (wrong passwords, time of the last one)


def _safe_transport(request: Request, response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"     # no customer data in the browser's disk cache
    host = request.client.host if request.client else ""
    if request.url.scheme != "https" and host not in LOOPBACK:
        raise HTTPException(403, "From another device the dashboard needs https: start run_webrtc.py with --https")


def _password() -> str:
    if len(settings.dashboard_password) < MIN_PASSWORD:
        raise HTTPException(503, f"The dashboard is off: set DASHBOARD_PASSWORD in .env (at least {MIN_PASSWORD} "
                                 "characters) and restart")
    return settings.dashboard_password


def _logged_in(request: Request) -> None:
    if _sessions.get(request.cookies.get(COOKIE, ""), 0) < time.time():
        raise HTTPException(401, "Please log in")


router = APIRouter(dependencies=[Depends(_safe_transport)])


class Login(BaseModel):
    password: str = Field(max_length=200)


@router.post("/api/dashboard/login")
async def login(body: Login, request: Request, response: Response):
    expected, now = _password(), time.time()
    host = request.client.host if request.client else ""
    count, last = _failures.get(host, (0, 0.0))
    if now - last > BLOCK_S:
        count = 0
    if count >= MAX_FAILURES:
        raise HTTPException(429, f"Too many wrong passwords. Wait {BLOCK_S} seconds")
    # compare_digest takes the same time however many characters match.
    if not hmac.compare_digest(body.password.encode(), expected.encode()):
        _failures[host] = (count + 1, now)
        await asyncio.sleep(WRONG_PASSWORD_WAIT_S)
        raise HTTPException(401, "Wrong password")
    _failures.pop(host, None)
    for token in [t for t, expiry in _sessions.items() if expiry < now]:
        del _sessions[token]
    token = secrets.token_urlsafe(32)
    _sessions[token] = now + SESSION_S
    # httponly: scripts cannot read it. samesite=strict: other sites cannot use it.
    response.set_cookie(COOKIE, token, max_age=SESSION_S, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return {"ok": True}


@router.post("/api/dashboard/logout")
async def logout(request: Request, response: Response):
    _sessions.pop(request.cookies.get(COOKIE, ""), None)
    response.delete_cookie(COOKIE)
    return {"ok": True}


async def _read(*queries):
    """Run the database reads; any problem becomes a 503, never an empty list."""
    if not db.enabled():
        raise HTTPException(503, "The database is off: DATABASE_URL is not set in .env")
    try:
        return await asyncio.gather(*(q() for q in queries))
    except Exception as e:
        logger.warning(f"dashboard: could not read the database: {type(e).__name__}: {e}")
        raise HTTPException(503, "Cannot reach the database. Is the vaani-db container running?")


@router.get("/api/calls", dependencies=[Depends(_logged_in)])
async def calls():
    tenant = settings.dashboard_tenant
    rows, due = await _read(lambda: db.list_calls(tenant, CALL_LIMIT), lambda: db.price_list_due(tenant))
    dnc = _dnc_numbers()
    return {"tenant": tenant, "limit": CALL_LIMIT, "calls": rows,
            "to_send": [r for r in due if r["phone"] not in dnc]}


@router.get("/api/calls/{call_id}", dependencies=[Depends(_logged_in)])
async def one_call(call_id: str):
    (call,) = await _read(lambda: db.get_call(settings.dashboard_tenant, call_id))
    if call is None:
        raise HTTPException(404, "No such call")
    events = call.pop("events") or []
    call["memory"] = next((e.get("note") for e in events if e.get("kind") == "memory"), None)
    call["transcript"] = [t for t in call["transcript"] or [] if t.get("role") in ("user", "assistant")]
    return call


@router.get("/calls", response_class=HTMLResponse)
async def page():
    nonce = secrets.token_urlsafe(16)      # only our own <script>/<style> may run, nothing injected
    return HTMLResponse(PAGE.read_text(encoding="utf-8").replace("__NONCE__", nonce), headers={
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
                                   "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    })
