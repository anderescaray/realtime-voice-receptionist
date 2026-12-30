"""Settings, read from the environment and from the repository's .env file."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

# Which voice layer runs a call: a module name under app/voice/.
VOICE = os.getenv("VOICE", "cascade")

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "7860"))

DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
XAI_API_KEY = os.getenv("XAI_API_KEY", "")

# Cascade (option B). Flux models detect the end of the turn themselves;
# Nova models rely on the local turn model instead.
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "flux-general-multi")
DEEPGRAM_LANGUAGE = os.getenv("DEEPGRAM_LANGUAGE", "multi")  # Nova only
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
KOKORO_VOICE = os.getenv("KOKORO_VOICE", "ef_dora")
# The cascade's voice: "kokoro" (local, free) or "elevenlabs" (hosted, option B2).
CASCADE_TTS = os.getenv("CASCADE_TTS", "kokoro")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
# A Castilian Spanish voice made for customer support; any library voice id works.
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "F0l0zg5A8H7I6s7HBQb9")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")

# Speech-to-speech, option A1 (Gemini Live on the Gemini API).
# GEMINI_MODE: "brain" (ask_clinic -> Claude brain) or "direct" (clinic tools directly).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-live")
GEMINI_VOICE = os.getenv("GEMINI_VOICE", "Kore")
GEMINI_MODE = os.getenv("GEMINI_MODE", "brain")

# Speech-to-speech, option A2 (OpenAI Live API).
OPENAI_LIVE_MODEL = os.getenv("OPENAI_LIVE_MODEL", "gpt-live-1")
OPENAI_VOICE = os.getenv("OPENAI_VOICE", "marin")

# Speech-to-speech, Grok Voice 3.0 (xAI Voice Agent API, wire-compatible with Realtime).
GROK_MODEL = os.getenv("GROK_MODEL", "grok-voice-latest")
GROK_VOICE = os.getenv("GROK_VOICE", "eve")
XAI_REALTIME_URL = os.getenv("XAI_REALTIME_URL", "wss://api.x.ai/v1/realtime")

# One JSONL file per call.
CALLS_DIR = Path(os.getenv("CALLS_DIR", str(ROOT / "data" / "calls")))

# Stereo WAV and timing JSON per call (contracts §9.1).
RECORDINGS_DIR = Path(os.getenv("RECORDINGS_DIR", str(ROOT / "recordings")))

# The seeded clinic database, rebuilt by `make seed`.
CLINIC_DB = Path(os.getenv("CLINIC_DB", str(ROOT / "data" / "clinic.db")))

# Hard cap on a call's length, in seconds.
MAX_CALL_SECS = int(os.getenv("MAX_CALL_SECS", "300"))

# Booking, confirmation, and identification limits (contracts §7.6).
BOOKING_HORIZON_DAYS = int(os.getenv("BOOKING_HORIZON_DAYS", "28"))
URGENCY_MIN_LEAD_MINUTES = int(os.getenv("URGENCY_MIN_LEAD_MINUTES", "120"))
CONFIRM_TRANSCRIPT_WAIT_SECS = float(os.getenv("CONFIRM_TRANSCRIPT_WAIT_SECS", "1.0"))
FIND_PATIENT_MAX_DOB_FAILURES = int(os.getenv("FIND_PATIENT_MAX_DOB_FAILURES", "3"))

BRAIN_TIMEOUT_SECS = float(os.getenv("BRAIN_TIMEOUT_SECS", "12"))
ECHO_WINDOW_SECS = float(os.getenv("ECHO_WINDOW_SECS", "8"))
ECHO_TAIL_SECS = float(os.getenv("ECHO_TAIL_SECS", "0.5"))
ECHO_MATCH_RATIO = float(os.getenv("ECHO_MATCH_RATIO", "0.8"))
TRANSCRIPT_MISSING_MIN_SPEECH_SECS = float(os.getenv("TRANSCRIPT_MISSING_MIN_SPEECH_SECS", "1"))
TRANSCRIPT_MISSING_SECS = float(os.getenv("TRANSCRIPT_MISSING_SECS", "2"))
GEMINI_TRANSCRIPT_SETTLE_SECS = float(os.getenv("GEMINI_TRANSCRIPT_SETTLE_SECS", "0.5"))

CLIPS_VOICE_SET = os.getenv("CLIPS_VOICE_SET", "")
HOLD_PHRASE_SECS = float(os.getenv("HOLD_PHRASE_SECS", "2.5"))
HANGUP_GRACE_SECS = float(os.getenv("HANGUP_GRACE_SECS", "3"))
RESPONSE_TIMEOUT_SECS = float(os.getenv("RESPONSE_TIMEOUT_SECS", "5.0"))
BUSY_MAX_SECS = float(os.getenv("BUSY_MAX_SECS", "15"))
GUARD_MAX_PER_CALL = int(os.getenv("GUARD_MAX_PER_CALL", "4"))
IDLE_PROMPT_SECS = float(os.getenv("IDLE_PROMPT_SECS", "10"))
IDLE_PROMPT_MAX = int(os.getenv("IDLE_PROMPT_MAX", "2"))

TURNSTILE_SITE_KEY = os.getenv("TURNSTILE_SITE_KEY", "")
TURNSTILE_SECRET_KEY = os.getenv("TURNSTILE_SECRET_KEY", "").strip()
TURNSTILE_DISABLED = os.getenv("TURNSTILE_DISABLED") == "1"
TRUSTED_PROXIES = {ip.strip() for ip in os.getenv("TRUSTED_PROXIES", "127.0.0.1,::1").split(",")}
CALLS_PER_VISITOR_PER_DAY = int(os.getenv("CALLS_PER_VISITOR_PER_DAY", "5"))
CALL_ATTEMPTS_PER_MINUTE = int(os.getenv("CALL_ATTEMPTS_PER_MINUTE", "10"))
MAX_CONCURRENT_CALLS = int(os.getenv("MAX_CONCURRENT_CALLS", "5"))
CONCURRENT_CALLS_PER_VISITOR = int(os.getenv("CONCURRENT_CALLS_PER_VISITOR", "2"))

REVIEW_LINK_DAYS = int(os.getenv("REVIEW_LINK_DAYS", "7"))
if REVIEW_LINK_DAYS < 1:
    raise ValueError("REVIEW_LINK_DAYS must be positive")
