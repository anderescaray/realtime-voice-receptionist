"""Model boundary for the simulated caller and transcript judge."""

import json
from pathlib import Path
from typing import Protocol


class TextModel(Protocol):
    async def send(self, messages: list[dict[str, str]]) -> str: ...


class AnthropicModel:
    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    async def send(self, messages: list[dict[str, str]]) -> str:
        reply = await self.client.messages.create(
            model=self.model, max_tokens=2048, system=messages[0]["content"], messages=messages[1:]
        )
        return "".join(block.text for block in reply.content if block.type == "text")


async def request_json(model: TextModel, instructions: str, data: dict):
    response = await model.send(
        [
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ]
    )
    lines = response.strip().splitlines()
    if (
        len(lines) >= 3
        and lines[0].strip().lower() in ("```", "```json")
        and lines[-1].strip() == "```"
    ):
        response = "\n".join(lines[1:-1])
    return json.loads(response)


CALLER = """Play only the caller in this dental clinic phone call. Follow the persona,
facts and goal, including any mistakes or language switches at the indicated times.
Start in the greeting's language. Respond naturally to the conversation so far.
Respect the order of the goal. Do not invent personal details or extra requests.
If the goal quotes your exact reply, give it verbatim at that point. For a closed
yes/no question, answer briefly without restating the whole request. Include any
hesitation, correction or objection required by your goal.
Give just the next spoken turn as JSON {"line":"...", "language":"es"} (or "en").
When the conversation is over return JSON null. No markdown or commentary."""


async def next_turn(model: TextModel, scenario: dict, conversation: list[dict]):
    data = {key: scenario[key] for key in ("persona", "facts", "goal")}
    turn = await request_json(model, CALLER, dict(data, conversation=conversation))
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


async def judge(model: TextModel, scenario: dict, conversation: list[dict]) -> dict:
    rubric = json.loads(Path(__file__).with_name("rubric.json").read_text(encoding="utf-8"))
    items = rubric["items"] + scenario["judge"]
    instructions = rubric["instructions"] + (
        " The book, move, cancel and register_patient tools stage drafts. "
        "Only a saved event is a committed change. Use the call clock for lead times."
    )
    data = dict(items=items, conversation=conversation)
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
