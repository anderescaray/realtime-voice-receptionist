"""The bilingual script shared by voice playback and text evals."""

import json
from pathlib import Path

from app.clinic import spoken_phone
from seed.catalogue import SITE

PHRASES = json.loads((Path(__file__).parent / "voice" / "phrases.json").read_text())


def phrase_text(phrase, lang, site=SITE):
    return PHRASES[phrase][lang].format(
        clinic_name=site["name"], clinic_phone=spoken_phone(site["phone"], lang)
    )
