"""Build a local Kokoro set from the seeded site. No paid providers."""

import argparse
import hashlib
import json
from contextlib import closing

from app import config
from app.voice import clips
from app.voice.clipgen import kokoro
from engine.store import open_db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice-set", default=clips.active_set(config.VOICE))
    voice_set = parser.parse_args().voice_set
    engine, _, voice = voice_set.partition("-")
    if engine != "kokoro" or not voice or not voice.replace("_", "").isalnum():
        parser.error("Only local kokoro-<voice> generation is supported")
    with closing(open_db(config.CLINIC_DB)) as db:
        site = db.execute("SELECT name,phone FROM site").fetchone()
    directory = clips.DIRECTORY / voice_set
    directory.mkdir(exist_ok=True, parents=True)
    records = {}
    for phrase, texts in clips.PHRASES.items():
        for lang in texts:
            name = f"{phrase}.{lang}.wav"
            text = clips.phrase_text(phrase, lang, site)
            audio = kokoro.render(text, lang, voice)
            (directory / name).write_bytes(audio)
            records[name] = dict(text=text, sha256=hashlib.sha256(audio).hexdigest())
            print(name, round(len(audio) / 48000, 2))
    manifest = dict(
        voice_set=voice_set, generator=engine, model="kokoro-v1.0", voice=voice, clips=records
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    clips.load(voice_set)


if __name__ == "__main__":
    main()
