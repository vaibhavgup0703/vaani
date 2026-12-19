"""Runtime settings, read once from the environment (.env supported).

Provider choices are plain strings so you can A/B components by editing
.env, without touching code. See services.py for what each value maps to
and why the Sarvam model defaults below changed from earlier builds.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # The tenant used when none is given (scripts, dashboard, evals). Real clients live in tenants/
    # on this PC only (.gitignore): set DEFAULT_TENANT=<client id> in .env. demo_wires is made up.
    default_tenant: str = field(default_factory=lambda: _env("DEFAULT_TENANT", "demo_wires"))

    # --- Provider switches (A/B test by editing .env, no code changes) ---
    stt_provider: str = field(default_factory=lambda: _env("STT_PROVIDER", "sarvam"))  # sarvam | deepgram
    tts_provider: str = field(default_factory=lambda: _env("TTS_PROVIDER", "sarvam"))  # sarvam | cartesia
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-6-luna"))
    # Any OpenAI-compatible provider works by setting these two (e.g. Gemini or
    # Groq free tiers). Leave empty to use OpenAI with OPENAI_API_KEY.
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    postcall_model: str = field(default_factory=lambda: _env("POSTCALL_MODEL", "gpt-6-luna"))

    # Verified 2026-10-08 against the installed pipecat-ai==1.10.0: bulbul:v2
    # is deprecated and Sarvam's API now rejects it outright. v3 is the only
    # live TTS model, with a different speaker list (see tenant config).
    sarvam_stt_model: str = field(default_factory=lambda: _env("SARVAM_STT_MODEL", "saaras:v4"))
    sarvam_tts_model: str = field(default_factory=lambda: _env("SARVAM_TTS_MODEL", "bulbul:v3"))
    cartesia_tts_model: str = field(default_factory=lambda: _env("CARTESIA_TTS_MODEL", "sonic-3.6"))

    # --- API keys ---
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    sarvam_api_key: str = field(default_factory=lambda: _env("SARVAM_API_KEY"))
    cartesia_api_key: str = field(default_factory=lambda: _env("CARTESIA_API_KEY"))
    deepgram_api_key: str = field(default_factory=lambda: _env("DEEPGRAM_API_KEY"))
    # Google AI Studio key (Gemini text models + Gemini Live). Must come from a project
    # that can see the Live models, or Live connections fail with HTTP 404.
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    # Postgres (vaani/db.py). Empty = database OFF, calls saved as JSON only.
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    # The /calls dashboard (vaani/dashboard.py). Empty password = dashboard OFF.
    dashboard_password: str = field(default_factory=lambda: _env("DASHBOARD_PASSWORD"))
    dashboard_tenant: str = field(default_factory=lambda: _env("DASHBOARD_TENANT") or _env("DEFAULT_TENANT", "demo_wires"))

    # --- Telephony (Plivo) -- inert until server.py is plugged back in ---
    plivo_auth_id: str = field(default_factory=lambda: _env("PLIVO_AUTH_ID"))
    plivo_auth_token: str = field(default_factory=lambda: _env("PLIVO_AUTH_TOKEN"))
    plivo_from_number: str = field(default_factory=lambda: _env("PLIVO_FROM_NUMBER"))
    public_host: str = field(default_factory=lambda: _env("PUBLIC_HOST"))  # e.g. abcd.ngrok-free.app, no scheme

    # --- WebRTC test server (run_webrtc.py) ---
    webrtc_host: str = field(default_factory=lambda: _env("WEBRTC_HOST", "0.0.0.0"))
    webrtc_port: int = field(default_factory=lambda: int(_env("WEBRTC_PORT", "7860")))

    # --- Public website (run_site.py) ---
    # Shown under the contact form. Empty = not shown. Telegram: the name after t.me/ (no @).
    site_contact_email: str = field(default_factory=lambda: _env("SITE_CONTACT_EMAIL"))
    site_contact_telegram: str = field(default_factory=lambda: _env("SITE_CONTACT_TELEGRAM"))
    # Where contact-form messages arrive (vaani/contact.py). Empty = they are only saved on the server.
    telegram_bot_token: str = field(default_factory=lambda: _env("TELEGRAM_BOT_TOKEN"))
    telegram_chat_id: str = field(default_factory=lambda: _env("TELEGRAM_CHAT_ID"))
    site_max_calls: int = field(default_factory=lambda: int(_env("SITE_MAX_CALLS", "2")))         # at the same time
    site_calls_per_hour: int = field(default_factory=lambda: int(_env("SITE_CALLS_PER_HOUR", "6")))  # per visitor
    site_calls_per_day: int = field(default_factory=lambda: int(_env("SITE_CALLS_PER_DAY", "150")))  # all visitors
    # The server's public IP address. A cloud server only knows its private one, and a visitor cannot
    # reach that. Empty on your own PC.
    site_public_ip: str = field(default_factory=lambda: _env("SITE_PUBLIC_IP"))
    # STUN tells the visitor's browser its own public address. Empty = same network only.
    stun_url: str = field(default_factory=lambda: _env("STUN_URL", "stun:stun.l.google.com:19302"))

    # --- Turn-taking ---
    # Tunes the Silero VAD engine (how long a pause must last to count as
    # "stopped speaking"). Longer than typical defaults because Indian
    # dealers pause mid-sentence and say "जी / हम्म" while listening.
    # NOTE: in pipecat-ai 1.10.0 this is attached via
    # LLMUserAggregatorParams(vad_analyzer=...) in bot.py, not on the
    # transport -- TransportParams has no vad_analyzer field anymore.
    vad_stop_secs: float = field(default_factory=lambda: float(_env("VAD_STOP_SECS", "0.8")))

    # --- Safety: while learning, only these numbers may ever be dialed (telephony path only) ---
    allowed_test_numbers: tuple = field(
        default_factory=lambda: tuple(
            n.strip() for n in _env("ALLOWED_TEST_NUMBERS").split(",") if n.strip()
        )
    )

    tenants_dir: Path = ROOT / "tenants"
    calls_dir: Path = ROOT / "data" / "calls"
    demo_calls_dir: Path = ROOT / "data" / "demo_calls"   # website visitors: no phone number, never in Postgres


settings = Settings()
# Effective LLM credentials: LLM_API_KEY wins, else fall back to OPENAI_API_KEY.
LLM_KEY = settings.llm_api_key or settings.openai_api_key
# Choices the browser test page may pick per call. Anything else is rejected.
# Model codes verified in Google AI Studio on 2026-11-25 (see STATUS.md).
PIPELINE_CHOICES = ("cascade", "gemini_live")
# cascade: Sarvam STT -> LLM -> TTS. Text LLMs, OpenAI or Gemini:
# OpenAI shuts down gpt-4o-mini and gpt-4.1-mini on 14 Jan 2027; kept as a fallback until then.
OPENAI_LLM_CHOICES = ("gpt-6-luna", "gpt-4.1-mini", "gpt-4o-mini")
# Extra request settings a model needs. gpt-6-luna answers HTTP 400 to our temperature (and to
# tools) unless reasoning is off; off is also what a phone call wants. Tested 15 Dec 2026.
OPENAI_MODEL_EXTRA = {"gpt-6-luna": {"reasoning_effort": "none"}}
GEMINI_LLM_CHOICES = ("gemini-4-hydrogen", "gemini-3.5-flash-lite", "gemini-3.8-flash")
LLM_CHOICES = OPENAI_LLM_CHOICES + GEMINI_LLM_CHOICES
TTS_CHOICES = ("sarvam", "cartesia")
# gemini_live: one speech-to-speech model replaces STT + LLM + TTS.
LIVE_MODEL_CHOICES = (
    "gemini-3.8-live",
    "gemini-4-live",            # launched Dec 2026; first test: faster, pitches sooner
    "gemini-3.8-live-extended-thinking",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
)
LIVE_VOICE_CHOICES = ("Charon", "Puck", "Fenrir", "Orus", "Kore")  # first four are male voices
# Who decides that the caller has finished speaking (gemini_live only):
#   local : our Silero VAD + Smart Turn (idle check and goodbye grace keep working)
#   gemini: Gemini's built-in VAD (idle check and goodbye grace are OFF in this mode)
TURN_CHOICES = ("local", "gemini")
# "My language" on both pages: the customer's language (what the agent speaks,
# gemini_live only) and the salesman's caption language. Code -> name for the prompt.
LANGUAGES = {
    "hi-IN": "Hindi", "en-IN": "English", "ta-IN": "Tamil", "te-IN": "Telugu",
    "kn-IN": "Kannada", "ml-IN": "Malayalam", "mr-IN": "Marathi",
    "gu-IN": "Gujarati", "bn-IN": "Bengali",
}
LANGUAGE_CHOICES = tuple(LANGUAGES)
DEFAULT_LANGUAGE = "hi-IN"   # the cascade (Sarvam STT/TTS) is set up for Hindi only
