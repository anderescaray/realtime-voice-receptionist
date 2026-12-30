"""Fixed bilingual audio, checked before the first caller connects."""

import hashlib
import io
import json
import wave
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from app import config
from app.phrases import PHRASES, phrase_text

DIRECTORY = Path(__file__).with_name("clips")
PROTECTED = {"greeting", "emergency", "technical_close"}


def active_set(voice):
    return (
        config.CLIPS_VOICE_SET
        or {
            "cascade": cascade_set(),
            "gemini": f"gemini-{config.GEMINI_VOICE}",
            "grok": f"grok-{config.GROK_VOICE}",
            "openai": f"openai-{config.OPENAI_VOICE}",
        }[voice].lower()
    )


def cascade_set():
    """The cascade speaks with its TTS voice, so its clips come from the same voice."""
    if config.CASCADE_TTS == "elevenlabs":
        return f"elevenlabs-{config.ELEVENLABS_VOICE_ID}"
    return f"kokoro-{config.KOKORO_VOICE}"


@dataclass(frozen=True)
class Clip:
    text: str
    audio: bytes

    @property
    def seconds(self):
        return len(self.audio) / 48000


@cache
def load(voice_set):
    directory = DIRECTORY / voice_set
    if not (directory / "manifest.json").is_file():
        raise ValueError(
            f"No clips for {voice_set}. For development set CLIPS_VOICE_SET=kokoro-ef_dora"
        )
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["voice_set"] != voice_set:
        raise ValueError(f"Wrong voice set for {voice_set}")
    if (
        voice_set.startswith("elevenlabs-")
        and not config.CLIPS_VOICE_SET
        and voice_set == f"elevenlabs-{config.ELEVENLABS_VOICE_ID}".lower()
        and manifest.get("voice") != config.ELEVENLABS_VOICE_ID
    ):
        raise ValueError(
            f"Clips for {voice_set} belong to voice {manifest.get('voice')!r}, "
            f"not {config.ELEVENLABS_VOICE_ID!r}"
        )
    clips = {}
    for phrase, texts in PHRASES.items():
        for lang in texts:
            filename = f"{phrase}.{lang}.wav"
            data = (directory / filename).read_bytes()
            info = manifest["clips"][filename]
            with wave.open(io.BytesIO(data), "rb") as wav:
                if (
                    wav.getparams()[:3] != (1, 2, 24000)
                    or not wav.getnframes()
                    or info["text"] != phrase_text(phrase, lang)
                    or info["sha256"] != hashlib.sha256(data).hexdigest()
                ):
                    raise ValueError(f"Invalid or stale {voice_set}/{filename}")
                clips[phrase, lang] = Clip(info["text"], wav.readframes(wav.getnframes()))
    return clips
