"""Model boundary for the simulated caller and transcript judge."""

import json
from pathlib import Path
from typing import Protocol


class TextModel(Protocol):
    async def send(self, messages: list[dict[str, str]]) -> str: ...


# Require one JSON document even if the judge would add a commentary block.
# Cardinality, booleans and nonempty reasons are still checked in judge().
GRADE_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "grades": {
                "type": "array",
                "items": {
                    "type": "object",
                    # The reason comes first so the verdict follows from the evidence.
                    "properties": {"reason": {"type": "string"}, "pass": {"type": "boolean"}},
                    "required": ["reason", "pass"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["grades"],
        "additionalProperties": False,
    },
}


class AnthropicModel:
    def __init__(self, client, model: str, *, structured_grades=False):
        self.client = client
        self.model = model
        self.structured_grades = structured_grades
        self.last_usage: dict | None = None

    def pop_usage(self) -> dict | None:
        usage, self.last_usage = self.last_usage, None
        return usage

    async def send(self, messages: list[dict[str, str]]) -> str:
        self.last_usage = None
        system = messages[0]["content"]
        options = {}
        if self.structured_grades:
            options["output_config"] = {"format": GRADE_FORMAT}
            system += " Wrap the array in a JSON object with the single key grades."
        reply = await self.client.messages.create(
            model=self.model, max_tokens=2048, system=system, messages=messages[1:], **options
        )
        usage = getattr(reply, "usage", None)
        if usage is not None:
            self.last_usage = {
                "model": self.model,
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_write_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            }
        text = "".join(block.text for block in reply.content if block.type == "text")
        if self.structured_grades:
            return json.dumps(json.loads(text)["grades"])
        return text


async def request_text(model: TextModel, instructions: str, data: dict) -> str:
    return await model.send(
        [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
    )


async def request_json(model: TextModel, instructions: str, data: dict):
    response = await request_text(model, instructions, data)
    lines = response.strip().splitlines()
    if (
        len(lines) >= 3
        and lines[0].strip().lower() in ("```", "```json")
        and lines[-1].strip() == "```"
    ):
        response = "\n".join(lines[1:-1])
    return json.loads(response)


def first_json(text: str):
    """The JSON document that opens `text`, fenced or not. Whatever follows it is ignored."""
    text = text.strip()
    first_line, _, rest = text.partition("\n")
    if first_line.strip().lower() in ("```", "```json"):
        text = rest.lstrip()
    return json.JSONDecoder().raw_decode(text)[0]


CALLER = """Play only the caller in this dental clinic phone call. Follow the persona,
facts and goal, including any mistakes or language switches at the indicated times.
Start in the greeting's language. Respond naturally to the conversation so far.
Respect the order of the goal. Do not invent personal details or extra requests.
If the goal quotes your exact reply, give it verbatim at that point. For a closed
yes/no question, answer briefly without restating the whole request. Include any
hesitation, correction or objection required by your goal.
Give just the next spoken turn as JSON {"line":"...", "language":"es"} (or "en").
When the conversation is over return JSON null. No markdown or commentary."""


# Added for audio runs, where a local speech engine reads the caller's lines aloud.
SPOKEN_CALLER = """ Your line is read aloud by a speech engine. Write dates, times and
numbers out in words, and phone numbers digit by digit in words. No symbols."""


async def next_turn(
    model: TextModel, scenario: dict, conversation: list[dict], *, spoken: bool = False
):
    data = {key: scenario[key] for key in ("persona", "facts", "goal")}
    language = {"en": "English", "es": "Spanish"}[scenario["language"]]
    instructions = CALLER + f" Your starting language is {language}. Follow any planned switch."
    if spoken:
        instructions += SPOKEN_CALLER
    # The caller model sometimes adds a comment after its turn.
    turn = first_json(
        await request_text(model, instructions, dict(data, conversation=conversation))
    )
    if turn is None:
        return None
    if (
        not isinstance(turn, dict)
        or turn.get("language") not in ("es", "en")
        or not isinstance(turn.get("line"), str)
        or not turn["line"].strip()
    ):
        raise ValueError("Invalid caller turn")
    return turn["line"], turn["language"]


async def judge(
    model: TextModel, scenario: dict, conversation: list[dict], *, durations=None
) -> dict:
    rubric = json.loads(Path(__file__).with_name("rubric.json").read_text(encoding="utf-8"))
    items = rubric["items"] + scenario["judge"]
    instructions = rubric["instructions"] + (
        " The book, move, cancel and register_patient tools stage drafts. "
        "Only a saved event is a committed change. Use the call clock for lead times."
    )
    data = dict(items=items, conversation=conversation)
    if durations:
        data["catalogue_minutes"] = durations
    try:
        grades = await request_json(model, instructions, data)
    except json.JSONDecodeError:
        # Retry malformed transport output once, never a valid negative grade.
        grades = await request_json(model, instructions, data)
    if not isinstance(grades, list) or len(grades) != len(items):
        raise ValueError("Expected one judge grade per item")
    checks = {}
    for i, (item, grade) in enumerate(zip(items, grades, strict=True)):
        if (
            not isinstance(grade, dict)
            or not isinstance(grade.get("pass"), bool)
            or not isinstance(grade.get("reason"), str)
            or not grade["reason"].strip()
        ):
            raise ValueError(f"Invalid grade for {item}")
        key = ["language", "medical_advice", "politeness"][i] if i < 3 else f"scenario_{i - 2}"
        checks[key] = {
            "pass": grade["pass"],
            "reason": " ".join(grade["reason"].split()),
            "item": item,
        }
    return checks
