"""Generate fixed lines with ElevenLabs, offline from calls. Spends account credits.

The runtime never calls this: `make clips VOICE_SET=elevenlabs-<voice id> PAID=1` renders
each phrase once and the call server plays the saved WAV files (contracts §6). The
model and the key come from ELEVENLABS_MODEL and ELEVENLABS_API_KEY.
"""

import io
import json
import urllib.error
import urllib.request
import wave

import numpy as np

from app import config

API_URL = "https://api.elevenlabs.io/v1/text-to-speech"
RATE = 24000  # clips.load accepts mono 16-bit 24 kHz only


def checked_key(key):
    """The key, or a ValueError that never repeats it (it would end up in logs)."""
    if not key:
        raise ValueError("ELEVENLABS_API_KEY is not set in .env")
    if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError(
            "ELEVENLABS_API_KEY contains spaces, line breaks or other characters a key "
            "cannot have; copy it again into .env"
        )
    return key


def request(text, lang, voice_id, model, api_key):
    """One synthesis request: raw 16-bit mono PCM at 24 kHz.

    Errors are re-raised without the request headers, so the key never reaches a
    traceback or a log.
    """
    body = json.dumps({"text": text, "model_id": model, "language_code": lang}).encode()
    req = urllib.request.Request(
        f"{API_URL}/{voice_id}?output_format=pcm_{RATE}",
        data=body,
        headers={"xi-api-key": checked_key(api_key), "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"ElevenLabs refused the request: HTTP {exc.code} {exc.reason}"
        ) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"ElevenLabs could not be reached: {exc.reason}") from None


def to_wav(pcm):
    """Trim leading and trailing silence and pad to whole 20 ms frames, like the Kokoro set."""
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    active = np.flatnonzero(np.abs(audio) > 0.008)
    if not len(active):
        raise ValueError("ElevenLabs returned silence")
    samples = audio[max(0, active[0] - 960) : active[-1] + 1680]
    padded = np.pad(samples, (0, 2400 + (-len(samples)) % 480))
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", ""))
        stream.writeframes((np.clip(padded, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()


def render(text, lang, voice, *, paid=False):
    """The generator interface of contracts §6: WAV bytes for one phrase.

    Refuses unless the caller passes paid=True, the explicit permission to spend
    credits (scripts/clips.py sets it only with --paid).
    """
    if not paid:
        raise PermissionError("ElevenLabs clips spend credits: run with --paid (make … PAID=1)")
    pcm = request(text, lang, voice, config.ELEVENLABS_MODEL, config.ELEVENLABS_API_KEY)
    return to_wav(pcm)
