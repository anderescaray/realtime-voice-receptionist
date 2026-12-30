"""Build a voice set of fixed clips from the seeded site.

Kokoro sets are local and free. ElevenLabs sets spend account credits, so they need
--paid (contracts §6); without it the script prints what it would generate and stops.

A run writes into `<set>.partial/` and replaces the set only once every clip is
there, so a run that fails halfway leaves the current set working. A clip whose
text is unchanged is reused, from the set or from a failed run, instead of being
rendered (and paid for) again.
"""

import argparse
import hashlib
import json
import shutil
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


def reusable(directory, generator, model, voice):
    """Clips in `directory` rendered by the same generator, model and voice: name -> record."""
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}
    if (manifest.get("generator"), manifest.get("model"), manifest.get("voice")) != (
        generator,
        model,
        voice,
    ):
        return {}
    return manifest.get("clips", {})


def reuse(name, text, sources):
    """The bytes of an earlier render of exactly this text, if one is intact."""
    for directory, records in sources:
        info = records.get(name)
        path = directory / name
        if info and info["text"] == text and path.is_file():
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == info["sha256"]:
                return data
    return None


def write_manifest(directory, voice_set, generator, model, voice, records):
    manifest = dict(
        voice_set=voice_set, generator=generator, model=model, voice=voice, clips=records
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )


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
        if args.paid:
            try:
                elevenlabs.checked_key(config.ELEVENLABS_API_KEY)
            except ValueError as exc:
                parser.error(str(exc))
        model = config.ELEVENLABS_MODEL
    elif engine == "kokoro":
        model = "kokoro-v1.0"
    else:
        parser.error("Only kokoro-<voice> and elevenlabs-<voice id> sets can be generated")

    with closing(open_db(config.CLINIC_DB)) as db:
        site = db.execute("SELECT name,phone FROM site").fetchone()
    directory = clips.DIRECTORY / voice_set
    partial = clips.DIRECTORY / f"{voice_set}.partial"
    sources = [(d, reusable(d, engine, model, voice)) for d in (directory, partial) if d.is_dir()]
    lines = list(plan(site))
    todo = [line for line in lines if reuse(line[0], line[3], sources) is None]

    if engine == "elevenlabs" and not args.paid:
        chars = sum(len(text) for *_, text in todo)
        print(
            f"Would generate {len(todo)} of {len(lines)} clips ({len(lines) - len(todo)} "
            f"reused), {chars} characters, with {model} and voice {voice}. "
            "Re-run with --paid (make clips … PAID=1)."
        )
        return

    partial.mkdir(exist_ok=True, parents=True)
    expected_names = {name for name, *_ in lines}
    manifest_records = {
        name: info
        for name, info in reusable(partial, engine, model, voice).items()
        if name in expected_names and (partial / name).is_file()
    }
    records = {}
    for name, _, lang, text in lines:
        audio = reuse(name, text, sources)
        if audio is None:
            if engine == "elevenlabs":
                audio = elevenlabs.render(text, lang, voice, paid=args.paid)
            else:
                audio = kokoro.render(text, lang, voice)
            print(name, round(len(audio) / 48000, 2))
        (partial / name).write_bytes(audio)
        records[name] = dict(text=text, sha256=hashlib.sha256(audio).hexdigest())
        # Saved after every clip, keeping prior partial renders across retries.
        write_manifest(partial, voice_set, engine, model, voice, manifest_records | records)

    write_manifest(partial, voice_set, engine, model, voice, records)
    keep = set(records) | {"manifest.json"}
    for extra in list(partial.iterdir()):
        if extra.name not in keep:
            if extra.is_dir():
                shutil.rmtree(extra)
            else:
                extra.unlink()

    old = clips.DIRECTORY / f"{voice_set}.old"
    shutil.rmtree(old, ignore_errors=True)
    if directory.exists():
        directory.rename(old)
    partial.rename(directory)
    try:
        clips.load.cache_clear()
        clips.load(voice_set)
    except Exception:
        directory.rename(partial)
        if old.exists():
            old.rename(directory)
        clips.load.cache_clear()
        raise
    shutil.rmtree(old, ignore_errors=True)
    print(f"{voice_set}: {len(todo)} rendered, {len(lines) - len(todo)} reused")


if __name__ == "__main__":
    main()
