"""Live call interpreter, v0 (browser prototype). Separate from Vaani.

    uvicorn interpreter.server:app --port 7870 --reload

    Tab A: http://localhost:7870/?role=sales
    Tab B: http://localhost:7870/?role=customer

Turn-based, like Samsung and Apple: each tab detects the end of a turn itself
(VAD in the browser) and sends ONE WAV clip per turn. The server then runs

    STT (speaker's language) -> translate -> TTS (listener's language)

and pushes captions + audio to the OTHER tab. Waiting for the whole turn means
a Hindi verb or "nahi" at the end of the sentence is never lost.

ENGINES (chosen per room, from the page's "Engine" dropdown):
    sarvam : the turn-based cascade above (one WAV per turn)
    gemini : Gemini Live Translate, continuous (100 ms PCM chunks, see gemini.py)
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from loguru import logger

from interpreter import gemini, sarvam

app = FastAPI()
PAGE = Path(__file__).parent / "static" / "index.html"

LANGUAGES = {
    "hi-IN": "Hindi", "en-IN": "English", "ta-IN": "Tamil", "te-IN": "Telugu",
    "kn-IN": "Kannada", "ml-IN": "Malayalam", "mr-IN": "Marathi",
    "gu-IN": "Gujarati", "bn-IN": "Bengali",
}
ROLES = ("sales", "customer")
VOICE_OF = {"sales": "shubh", "customer": "ritu"}      # the voice the OTHER side hears
GENDER_OF = {"sales": "Male", "customer": None}        # for Hindi/Indic grammar
ANNOUNCEMENT = "Namaste. This call is being translated live."
ENGINES = ("sarvam", "gemini")
SEGMENT_GAP_S = 1.5   # gemini: no new text/audio for this long = that sentence is finished


@dataclass
class Peer:
    ws: WebSocket
    role: str
    speak: str   # language this person speaks
    hear: str    # language this person wants to hear
    live: "LiveDirection | None" = None   # gemini engine only: my open translation session
    live_retry_at: float = 0.0             # gemini: after a failed start, wait before retrying


rooms: dict[str, dict[str, Peer]] = {}   # room name -> {"sales": Peer, "customer": Peer}


# ---------------------------------------------------------------- conversation log
# One JSONL file per conversation: logs/interpreter/<room>-<start time>.jsonl
# (logs/ is git-ignored: call text never reaches git). One JSON object per line.
LOG_DIR = Path(__file__).resolve().parent.parent / "logs" / "interpreter"
VAD_SILENCE_MS = 1400   # the page waits this long in silence before ending a turn (redemptionMs in index.html)


def wav_seconds(wav: bytes) -> float:
    """Length of a 16 kHz, 16-bit mono WAV: (bytes - 44-byte header) / (16000 samples * 2 bytes)."""
    return round(max(len(wav) - 44, 0) / 32000, 2)


class Conversation:
    """Starts when the first person joins an empty room, ends when the room is empty again."""

    def __init__(self, room: str, engine: str):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", room)[:40]
        self.started = time.time()
        self.path = LOG_DIR / f"{safe}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"
        self.next_id = 1
        self.pending: dict[int, dict] = {}   # translated turns waiting for "audio started playing"
        self.speech = {r: {"turns": 0, "seconds": 0.0} for r in ROLES}
        self.system_ms: list[int] = []       # server work per turn (STT + translate + TTS)
        self.felt_ms: list[int] = []         # end of speech -> listener hears audio
        self.lag_ms: list[int] = []          # gemini: speaker's words heard -> translated audio starts
        self.engine = engine
        self.write({"event": "start", "room": room, "engine": engine,
                    "at": datetime.now().isoformat(timespec="seconds")})

    def write(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def new_turn(self, role: str, speech_s: float) -> int:
        self.speech[role]["turns"] += 1
        self.speech[role]["seconds"] = round(self.speech[role]["seconds"] + speech_s, 2)
        turn_id, self.next_id = self.next_id, self.next_id + 1
        return turn_id

    def add_segment(self, role: str, speaks: str, hears: str, seg: dict) -> dict:
        """Gemini: one finished sentence (no turns, so we cut at a 1.5 s gap in its output)."""
        speech_s = round(max(seg["t_in_last"] - seg["t_in"], 0), 2) if seg["t_in"] else 0.0
        lag = round((seg["t_audio"] - seg["t_in"]) * 1000) if seg["t_in"] and seg["t_audio"] else None
        if lag is not None:
            self.lag_ms.append(lag)
        rec = {"event": "segment", "engine": "gemini", "id": self.new_turn(role, speech_s),
               "at": datetime.now().isoformat(timespec="seconds"), "role": role, "speaks": speaks,
               "hears": hears, "speech_s": speech_s, "original": seg["original"].strip(),
               "translated": seg["translated"].strip(), "lag_ms": lag}
        self.write(rec)
        logger.info(f"segment {rec['id']} {role} | lag {lag} ms | {rec['original']!r} -> {rec['translated']!r}")
        return rec

    def played(self, turn_id: int) -> None:
        """The listener's tab reports that the translated audio started playing."""
        rec = self.pending.pop(turn_id, None)
        if rec is None:
            return
        # received -> playing is measured on this server's clock; the silence wait happened before upload.
        rec["felt_delay_ms"] = VAD_SILENCE_MS + round((time.perf_counter() - rec.pop("_received")) * 1000)
        self.felt_ms.append(rec["felt_delay_ms"])
        logger.info(f"turn {turn_id}: listener heard it {rec['felt_delay_ms']} ms after the speaker stopped")
        self.write(rec)

    def close(self) -> None:
        for rec in self.pending.values():    # translated but never played (tab closed)
            rec.pop("_received", None)
            rec["felt_delay_ms"] = None
            self.write(rec)
        avg = lambda xs: round(sum(xs) / len(xs)) if xs else None
        self.write({
            "event": "summary",
            "duration_s": round(time.time() - self.started, 1),
            "speech": self.speech,
            "system_ms": {"avg": avg(self.system_ms), "max": max(self.system_ms, default=None)},
            "felt_delay_ms": {"avg": avg(self.felt_ms), "max": max(self.felt_ms, default=None)},
            "lag_ms": {"avg": avg(self.lag_ms), "max": max(self.lag_ms, default=None)},
        })
        logger.info(f"conversation saved: {self.path}")


conversations: dict[str, Conversation] = {}   # room name -> its current conversation


def other_role(role: str) -> str:
    return "customer" if role == "sales" else "sales"


@app.get("/")
async def page() -> HTMLResponse:
    # Read on every request, so edits to the page show up on refresh.
    return HTMLResponse(PAGE.read_text(encoding="utf-8"))


async def send(peer: Peer | None, msg: dict) -> None:
    if peer is None:
        return
    try:
        await peer.ws.send_json(msg)
    except Exception as e:  # the tab closed mid-send: nothing to do
        logger.debug(f"send to {peer.role} failed: {e}")


async def broadcast_presence(room: str) -> None:
    peers = rooms.get(room, {})
    for p in list(peers.values()):
        await send(p, {"type": "presence", "online": sorted(peers)})


async def announce(customer: Peer) -> None:
    """Tell the customer, in their language, that the call is translated (consent)."""
    try:
        text = await sarvam.translate(ANNOUNCEMENT, "en-IN", customer.hear)
        audio = await sarvam.tts(text, customer.hear, VOICE_OF["sales"])
    except Exception as e:
        logger.warning(f"announcement failed: {e}")
        return
    await send(customer, {"type": "turn", "who": "system", "original": ANNOUNCEMENT,
                          "translated": text, "audio": base64.b64encode(audio).decode()})


async def handle_turn(room: str, me: Peer, wav: bytes) -> None:
    other = rooms.get(room, {}).get(other_role(me.role))
    conv = conversations[room]
    speech_s = wav_seconds(wav)
    await send(me, {"type": "state", "state": "translating"})
    t0 = time.perf_counter()
    try:
        text = await sarvam.stt(wav, me.speak)
        t1 = time.perf_counter()
        if not text:
            await send(me, {"type": "state", "state": "heard_nothing"})
            return
        turn_id = conv.new_turn(me.role, speech_s)
        if other is None:
            # Nobody to translate for yet: show what was heard, spend nothing more.
            conv.write({"event": "turn", "id": turn_id, "role": me.role, "speaks": me.speak,
                        "speech_s": speech_s, "original": text, "translated": None,
                        "note": "other side not connected"})
            await send(me, {"type": "turn", "who": "me", "original": text, "translated": "",
                            "note": "other side not connected"})
            return
        translated = await sarvam.translate(text, me.speak, other.hear, GENDER_OF[me.role])
        t2 = time.perf_counter()
        audio = await sarvam.tts(translated, other.hear, VOICE_OF[me.role])
        t3 = time.perf_counter()
    except Exception as e:
        logger.exception(f"[{room}] turn from {me.role} failed")
        await send(me, {"type": "error", "message": f"{type(e).__name__}: {e}"})
        return

    timing = {"stt_ms": round((t1 - t0) * 1000), "mt_ms": round((t2 - t1) * 1000),
              "tts_ms": round((t3 - t2) * 1000), "total_ms": round((t3 - t0) * 1000)}
    logger.info(f"[{room}] turn {turn_id} {me.role} {me.speak}->{other.hear} | spoke {speech_s} s | "
                f"stt {timing['stt_ms']} ms | translate {timing['mt_ms']} ms | tts {timing['tts_ms']} ms | "
                f"total {timing['total_ms']} ms | {text!r} -> {translated!r}")

    # Written to the file once the listener reports "playing" (or when the conversation ends).
    conv.system_ms.append(timing["total_ms"])
    conv.pending[turn_id] = {
        "event": "turn", "id": turn_id, "at": datetime.now().isoformat(timespec="seconds"),
        "role": me.role, "speaks": me.speak, "hears": other.hear, "speech_s": speech_s,
        "original": text, "translated": translated, **timing, "_received": t0,
    }

    caption = {"type": "turn", "id": turn_id, "original": text, "translated": translated,
               "timing": timing, "speech_s": speech_s}
    await send(me, {**caption, "who": "me"})
    await send(other, {**caption, "who": "them", "audio": base64.b64encode(audio).decode()})


# ---------------------------------------------------------------- gemini engine
class LiveDirection:
    """Gemini: one speaker's continuous audio -> the other side, with live captions and the log.

    There are no turns, so for captions and the log we cut the stream into
    "segments": a segment ends when nothing new has arrived for SEGMENT_GAP_S.
    """

    def __init__(self, room: str, speaker: Peer, listener: Peer):
        self.room, self.speaker, self.listener = room, speaker, listener
        self.target = listener.hear
        self.seg: dict | None = None
        self.translator = gemini.LiveTranslator(self.target, self._on_input, self._on_output, self._on_audio)
        self._watch: asyncio.Task | None = None

    async def start(self) -> None:
        await self.translator.start()
        self._watch = asyncio.create_task(self._watch_loop())

    def _segment(self) -> dict:
        if self.seg is None:
            self.seg = {"original": "", "translated": "", "t_in": None, "t_in_last": None,
                        "t_audio": None, "t_last": time.perf_counter()}
        return self.seg

    async def _caption(self, field: str, text: str) -> None:
        seg, now = self._segment(), time.perf_counter()
        seg[field] += text
        seg["t_last"] = now
        if field == "original":
            seg["t_in"] = seg["t_in"] or now
            seg["t_in_last"] = now
        msg = {"type": "live", "speaker": self.speaker.role, "field": field, "text": text}
        await send(self.speaker, msg)
        await send(self.listener, msg)

    async def _on_input(self, text: str) -> None:      # what Gemini heard (speaker's language)
        await self._caption("original", text)

    async def _on_output(self, text: str) -> None:     # what Gemini said (listener's language)
        await self._caption("translated", text)

    async def _on_audio(self, pcm24k: bytes) -> None:  # translated speech, streamed in small chunks
        seg, now = self._segment(), time.perf_counter()
        seg["t_audio"] = seg["t_audio"] or now
        seg["t_last"] = now
        await send(self.listener, {"type": "audio_chunk", "audio": base64.b64encode(pcm24k).decode()})

    async def _watch_loop(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if self.seg and time.perf_counter() - self.seg["t_last"] > SEGMENT_GAP_S:
                await self._flush()

    async def _flush(self) -> None:
        seg, self.seg = self.seg, None
        if not seg or not (seg["original"].strip() or seg["translated"].strip()):
            return
        conv = conversations.get(self.room)
        rec = conv.add_segment(self.speaker.role, self.speaker.speak, self.target, seg) if conv else {}
        end = {"type": "live_end", "speaker": self.speaker.role,
               "lag_ms": rec.get("lag_ms"), "speech_s": rec.get("speech_s")}
        await send(self.speaker, end)
        await send(self.listener, end)

    async def close(self) -> None:
        if self._watch:
            self._watch.cancel()
        await self._flush()
        await self.translator.close()


async def ensure_live(room: str, me: Peer) -> LiveDirection | None:
    """Open, keep or replace my Gemini session so it always targets the other side's language."""
    other = rooms.get(room, {}).get(other_role(me.role))
    if me.live and (other is None or me.live.listener is not other or me.live.target != other.hear):
        await me.live.close()                # listener left or changed language
        me.live = None
    if other is None or me.live is not None or time.time() < me.live_retry_at:
        return me.live
    direction = LiveDirection(room, me, other)
    try:
        await direction.start()
    except Exception as e:
        me.live_retry_at = time.time() + 5   # don't hammer the API 10 times a second
        logger.exception(f"[{room}] gemini session for {me.role} failed to start")
        await send(me, {"type": "error", "message": f"Gemini: {type(e).__name__}: {e}"})
        return None
    me.live = direction
    logger.info(f"[{room}] gemini session open: {me.role} ({me.speak}) -> {other.role} ({other.hear})")
    return me.live


async def handle_chunk(room: str, me: Peer, pcm: bytes) -> None:
    live = await ensure_live(room, me)
    if live is None:
        return                               # nobody to translate for yet: audio is dropped
    try:
        await live.translator.send(pcm)
    except Exception as e:
        logger.warning(f"[{room}] gemini send failed for {me.role}: {e}")
        await live.close()
        me.live = None


@app.websocket("/ws/{room}/{role}")
async def ws_endpoint(ws: WebSocket, room: str, role: str) -> None:
    if role not in ROLES:
        await ws.close(code=1008)
        return
    await ws.accept()

    join = await ws.receive_json()          # first message: {"speak": "hi-IN", "hear": "en-IN", "engine": "sarvam"}
    speak, hear = join.get("speak"), join.get("hear")
    engine = join.get("engine", "gemini")
    if engine not in ENGINES:
        await ws.send_json({"type": "error", "message": "unsupported engine"})
        await ws.close(code=1008)
        return
    if room in conversations and conversations[room].engine != engine:
        await ws.send_json({"type": "error",
                            "message": f"room '{room}' is using the {conversations[room].engine} engine"})
        await ws.close(code=1008)
        return
    if speak not in LANGUAGES or hear not in LANGUAGES:
        await ws.send_json({"type": "error", "message": "unsupported language"})
        await ws.close(code=1008)
        return

    me = Peer(ws, role, speak, hear)
    if room not in rooms:                    # empty room: a new conversation starts
        conversations[room] = Conversation(room, engine)
    peers = rooms.setdefault(room, {})
    old = peers.get(role)
    peers[role] = me                         # a newer tab with the same role replaces the old one
    if old is not None:
        try:
            await old.ws.close(code=1000)
        except Exception:
            pass
    logger.info(f"[{room}] {role} joined: speaks {speak}, hears {hear}, engine {engine}")
    await broadcast_presence(room)
    if len(peers) == 2:
        await announce(peers["customer"])

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes"):
                if engine == "gemini":       # one 100 ms chunk of a continuous stream (raw PCM)
                    await handle_chunk(room, me, msg["bytes"])
                else:                        # one finished turn of speech (WAV)
                    await handle_turn(room, me, msg["bytes"])
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "played":  # listener: translated audio started playing
                    conversations[room].played(data.get("id"))
                elif data.get("speak") in LANGUAGES and data.get("hear") in LANGUAGES:  # dropdowns
                    me.speak, me.hear = data["speak"], data["hear"]
                    logger.info(f"[{room}] {role} now speaks {me.speak}, hears {me.hear}")
    finally:
        for p in [me, *peers.values()]:      # my session, and any session that was talking to me
            if p.live and (p is me or p.live.listener is me):
                await p.live.close()
                p.live = None
        if peers.get(role) is me:
            del peers[role]
        if not peers:
            rooms.pop(room, None)
            conv = conversations.pop(room, None)
            if conv is not None:
                conv.close()
        logger.info(f"[{room}] {role} left")
        await broadcast_presence(room)
