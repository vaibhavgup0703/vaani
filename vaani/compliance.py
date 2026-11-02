"""Pre-dial compliance gate. The dialer must call check_can_dial() and refuse
on any failure; the voice agent never decides this itself.

Learning mode: only numbers in ALLOWED_TEST_NUMBERS can be dialed at all.
This file only matters once telephony is plugged back in (see README) —
WebRTC test calls never touch a real phone number, so this gate is inert
until then. Real campaigns additionally need DLT registration, 140-series
numbers, NDNC scrubbing and stored consent proof.
"""
import re
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

from .settings import ROOT, settings

IST = ZoneInfo("Asia/Kolkata")
CALL_WINDOW = (time(9, 0), time(21, 0))  # conservative inside the usual 8am-9pm limit
DND_FILE = ROOT / "data" / "dnc.txt"


@dataclass
class GateResult:
    ok: bool
    reason: str = ""


def normalize_in(phone: str) -> str:
    """Normalize an Indian number to E.164 (+91XXXXXXXXXX)."""
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 10:
        digits = "91" + digits
    elif len(digits) == 11 and digits.startswith("0"):
        digits = "91" + digits[1:]
    if not (len(digits) == 12 and digits.startswith("91") and digits[2] in "6789"):
        raise ValueError(f"Not a valid Indian mobile number: {phone}")
    return "+" + digits


def _dnc_numbers() -> set[str]:
    if not DND_FILE.exists():
        return set()
    return {line.strip() for line in DND_FILE.read_text().splitlines() if line.strip()}


def add_to_dnc(phone: str) -> None:
    DND_FILE.parent.mkdir(parents=True, exist_ok=True)
    if phone not in _dnc_numbers():
        with DND_FILE.open("a") as f:
            f.write(phone + "\n")


def check_can_dial(phone: str, now: datetime | None = None, allowlist: tuple | None = None) -> GateResult:
    try:
        e164 = normalize_in(phone)
    except ValueError as e:
        return GateResult(False, str(e))

    allow = settings.allowed_test_numbers if allowlist is None else allowlist
    allow = {normalize_in(n) for n in allow}
    if e164 not in allow:
        return GateResult(False, "Not in ALLOWED_TEST_NUMBERS (learning mode dials only your own numbers)")

    if e164 in _dnc_numbers():
        return GateResult(False, "Number is on the internal do-not-call list")

    local = (now or datetime.now(IST)).astimezone(IST).time()
    if not (CALL_WINDOW[0] <= local <= CALL_WINDOW[1]):
        return GateResult(False, f"Outside calling hours {CALL_WINDOW[0]}-{CALL_WINDOW[1]} IST")

    return GateResult(True)
