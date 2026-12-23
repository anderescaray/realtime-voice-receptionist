"""Local generation only. The runtime never invokes synthesis for fixed lines."""

import io
import wave
from functools import cache

import numpy as np


@cache
def model():
    from kokoro_onnx import Kokoro
    from pipecat.services.kokoro.tts import KOKORO_CACHE_DIR

    return Kokoro(
        str(KOKORO_CACHE_DIR / "kokoro-v1.0.onnx"),
        str(KOKORO_CACHE_DIR / "voices-v1.0.bin"),
    )


def render(text, lang, voice):
    audio, rate = model().create(
        text, voice=voice, lang="es" if lang == "es" else "en-us", speed=1.08
    )
    active = np.flatnonzero(np.abs(audio) > 0.008)
    # Keep consonants and a little breathing room at the end. Use an integral
    # number of transport frames so the last samples cannot join another clip.
    samples = audio[max(0, active[0] - 960) : active[-1] + 1680]
    padded = np.pad(samples, (0, 2400 + (-len(samples)) % 480))
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes((np.clip(padded, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()
