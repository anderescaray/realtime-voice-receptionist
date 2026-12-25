"""Build a voice set of fixed clips from the seeded site.

Kokoro sets are local and free. ElevenLabs sets spend account credits, so they need
--paid (contracts §6); without it the script prints what it would generate and stops.
"""

import argparse
import hashlib
import json
from contextlib import closing

from app import config
from app.voice import clips
from app.voice.clipgen import elevenlabs, kokoro
from engine.store import open_db


def plan(site):
    """Every (filename, phrase, language, text) the set needs."""
    for phrase, texts in clips.PHRASES.items():
        for lang in texts:
            yield f"{phrase}.{lang}.wav", phrase, lang, clips.phrase_text(phrase, lang, site)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-set", default=clips.active_set(config.VOICE))
    parser.add_argument(
        "--paid",
        action="store_true",
        help="ElevenLabs only: actually generate (spends account credits)",
    )
    args = parser.parse_args(argv)
    voice_set = args.voice_set
    engine, _, voice = voice_set.partition("-")
    if not voice or not voice.replace("_", "").isalnum():
        parser.error(f"Invalid voice set {voice_set!r}")
    if engine == "elevenlabs":
        # Voice sets are lower-case; the voice id is case-sensitive, so take it from config.
        voice = config.ELEVENLABS_VOICE_ID
        if voice_set != f"elevenlabs-{voice}".lower():
            parser.error(f"Set ELEVENLABS_VOICE_ID to the voice of {voice_set}")
        if args.paid and not config.ELEVENLABS_API_KEY:
            parser.error("ELEVENLABS_API_KEY is not set in .env")
    elif engine != "kokoro":
        parser.error("Only kokoro-<voice> and elevenlabs-<voice id> sets can be generated")

    with closing(open_db(config.CLINIC_DB)) as db:
        site = db.execute("SELECT name,phone FROM site").fetchone()
    lines = list(plan(site))
    if engine == "elevenlabs" and not args.paid:
        chars = sum(len(text) for *_, text in lines)
        print(
            f"Would generate {len(lines)} clips, {chars} characters, with "
            f"{config.ELEVENLABS_MODEL} and voice {voice}. Re-run with --paid."
        )
        return

    directory = clips.DIRECTORY / voice_set
    directory.mkdir(exist_ok=True, parents=True)
    records = {}
    for name, _, lang, text in lines:
        generator = elevenlabs if engine == "elevenlabs" else kokoro
        audio = generator.render(text, lang, voice)
        (directory / name).write_bytes(audio)
        records[name] = dict(text=text, sha256=hashlib.sha256(audio).hexdigest())
        print(name, round(len(audio) / 48000, 2))
    model = config.ELEVENLABS_MODEL if engine == "elevenlabs" else "kokoro-v1.0"
    manifest = dict(voice_set=voice_set, generator=engine, model=model, voice=voice, clips=records)
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    clips.load.cache_clear()
    clips.load(voice_set)


if __name__ == "__main__":
    main()
