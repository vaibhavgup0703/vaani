"""The public site's "Contact us" form: check a message, keep a copy, tell us on Telegram.

    python -m vaani.contact chat-id   # after you sent the bot any message: prints your chat id
    python -m vaani.contact test      # sends one test message to that chat

Everything a visitor types is untrusted. Every limit is checked here again (the page's own limits
are only a convenience), control characters are removed, and the Telegram message is plain text
(no parse_mode), so nothing typed can change how it looks.
The bot token is part of Telegram's address, so it must never be printed: httpx's request log
stays off, and errors are logged by their type only (their text can contain the address).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import httpx
from loguru import logger

from vaani.compliance import normalize_in
from vaani.settings import ROOT, settings

logging.getLogger("httpx").setLevel(logging.WARNING)       # its INFO line prints the address with the token
logging.getLogger("httpcore").setLevel(logging.WARNING)

LIMITS = {"business": 100, "phone": 20, "email": 254, "message": 500}
PER_HOUR = 3                     # per visitor
PER_DAY = 50                     # all visitors together: a flood must not bury your Telegram
HOUR, DAY = 3600, 24 * 3600
MAX_VISITORS = 10_000            # addresses remembered for the hourly limit
KEEP_DAYS = 90                   # the server's copy; the Telegram copy is yours to keep or delete
FILE = ROOT / "data" / "contact" / "messages.jsonl"
API = "https://api.telegram.org/bot{token}/{method}"

TOO_MANY = "You have already sent a few messages. Please try again in an hour, or email us."
CLOSED_TODAY = "We are getting many messages today. Please email us instead."
NOT_SAVED = "Your message could not be sent. Please email us instead."

EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏‪-‮⁦-⁩]")  # also invisible direction marks

_by_visitor: dict[str, deque] = defaultdict(deque)
_today: deque = deque()
_file_lock = threading.Lock()    # saving and cleaning run in worker threads: one at a time


def _one_line(value) -> str:
    return " ".join(CONTROL.sub(" ", str(value or "")).split())


def _lines(value) -> str:
    text = CONTROL.sub(" ", str(value or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", " "))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(" ".join(line.split()) for line in text.split("\n"))).strip()


def check(form: dict) -> tuple[dict, dict]:
    """(cleaned values, errors by field). No errors = it may be saved."""
    values = {"business": _one_line(form.get("business")), "phone": _one_line(form.get("phone")),
              "email": _one_line(form.get("email")), "message": _lines(form.get("message"))}
    errors = {name: f"At most {most} characters." for name, most in LIMITS.items() if len(values[name]) > most}
    if len(values["business"]) < 2:
        errors.setdefault("business", "Tell us what your business does.")
    if "phone" not in errors:
        try:
            values["phone"] = normalize_in(values["phone"])
        except ValueError:
            errors["phone"] = "A 10-digit Indian mobile number, like 98765 43210."
    if values["email"] and "email" not in errors and not EMAIL.fullmatch(values["email"]):
        errors["email"] = "This email address looks incomplete."
    return values, errors


def _forget_old(times: deque, age: float, now: float) -> None:
    while times and now - times[0] > age:
        times.popleft()


def admit(visitor: str, now: float) -> str | None:
    """Count this message, or return why it is refused."""
    _forget_old(_today, DAY, now)
    if len(_today) >= PER_DAY:
        return CLOSED_TODAY
    if len(_by_visitor) > MAX_VISITORS:
        for key in [k for k, times in _by_visitor.items() if not times or now - times[-1] > HOUR]:
            del _by_visitor[key]
    mine = _by_visitor[visitor]
    _forget_old(mine, HOUR, now)
    if len(mine) >= PER_HOUR:
        return TOO_MANY
    mine.append(now)
    _today.append(now)
    return None


def entry(values: dict, now: float | None = None) -> dict:
    at = datetime.fromtimestamp(now or time.time(), timezone.utc).astimezone()
    return {"at": at.isoformat(timespec="seconds"), **values}


def save(item: dict, file: Path | None = None) -> bool:
    """Add one line to the messages file. False if the disk refused: the visitor must then hear so."""
    file = file or FILE
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with _file_lock, file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return True
    except OSError as e:
        logger.error(f"could not save a contact message: {type(e).__name__}: {e}")
        return False


def forget_old(now: float, file: Path | None = None) -> int:
    """Delete saved messages older than KEEP_DAYS. Returns how many.
    A line whose date cannot be read is kept: a message is never lost by mistake."""
    file = file or FILE
    with _file_lock:
        if not file.exists():
            return 0
        keep, gone = [], 0
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                at = datetime.fromisoformat(json.loads(line)["at"]).timestamp()
            except (ValueError, KeyError, TypeError):
                logger.warning("a saved contact message has no readable date: it is kept")
                keep.append(line)
                continue
            if now - at > KEEP_DAYS * DAY:
                gone += 1
            else:
                keep.append(line)
        if gone:                         # write a new file, then swap: a crash midway leaves the old one whole
            new = file.with_suffix(".tmp")
            new.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
            os.replace(new, file)
        return gone


def text(item: dict) -> str:
    lines = ["New message from the Vaani website", f"Business: {item['business']}", f"Phone: {item['phone']}"]
    if item.get("email"):
        lines.append(f"Email: {item['email']}")
    if item.get("message"):
        lines += ["", item["message"]]
    return "\n".join(lines)


async def notify(item: dict) -> bool:
    """Send the message to our Telegram chat. Never raises: the message is saved anyway."""
    token, chat = settings.telegram_bot_token, settings.telegram_chat_id
    if not (token and chat):
        logger.warning("Telegram is not set up: the contact message is only in the file")
        return False
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(API.format(token=token, method="sendMessage"), json={
                "chat_id": chat, "text": text(item), "link_preview_options": {"is_disabled": True}})
        if r.status_code == 200 and r.json().get("ok"):
            return True
        logger.warning(f"Telegram refused the contact message: HTTP {r.status_code}")
    except (httpx.HTTPError, ValueError) as e:
        logger.warning(f"Telegram could not be reached: {type(e).__name__}")
    return False


def _chat_id() -> int:
    """The chat that last wrote to the bot: that is you, right after you sent it a message."""
    answer = httpx.get(API.format(token=settings.telegram_bot_token, method="getUpdates"), timeout=10).json()
    if not answer.get("ok"):
        raise LookupError("Telegram refused the bot token. Check TELEGRAM_BOT_TOKEN.")
    chats = [u["message"]["chat"] for u in answer.get("result", []) if "message" in u]
    if not chats:
        raise LookupError("No message found. In Telegram, send your bot any message first.")
    print(f"found the chat with {chats[-1].get('first_name') or chats[-1].get('title') or 'someone'}", file=sys.stderr)
    return chats[-1]["id"]


def main(argv: list[str]) -> int:
    import asyncio

    if not settings.telegram_bot_token:
        print("TELEGRAM_BOT_TOKEN is not set", file=sys.stderr)
        return 1
    try:
        if argv[:1] == ["chat-id"]:
            print(_chat_id())
            return 0
        if argv[:1] == ["test"]:
            ok = asyncio.run(notify(entry({"business": "Test from the server", "phone": "-", "email": "",
                                           "message": "If you can read this, contact messages will arrive here."})))
            print("sent" if ok else "not sent: see the warning above", file=sys.stderr)
            return 0 if ok else 1
    except (httpx.HTTPError, ValueError, LookupError) as e:
        print(e if isinstance(e, LookupError) else f"Telegram could not be reached: {type(e).__name__}",
              file=sys.stderr)
        return 1
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
