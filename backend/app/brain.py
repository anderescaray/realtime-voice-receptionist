"""One text conversation per speech-to-speech call (contracts §4.1)."""

import asyncio
import json
import re
import secrets
import weakref
from contextlib import suppress
from datetime import datetime
from typing import Protocol

from anthropic import AsyncAnthropic

from app import config, tools
from app.confirmation import (
    Readback,
    checked_offer,
    correcting_registration,
    move_dates,
    receipt,
    registration_question,
    was_read,
)
from app.session import CallSession


def _explicit_contact(text: str) -> str | None:
    """Preserve digit groups in a single, self-labelled international number.

    Do not infer digits from prose, a voice summary or a second number.
    """
    matches = re.findall(r"(?:\+|\bplus\b|\bmás\b)\s*([0-9][0-9 ,()-]*[0-9])", text, re.I)
    if len(matches) != 1 or not re.search(
        r"\b(?:(?:phone|number|mobile) is|(?:teléfono|móvil|número) es)\s*"
        r"(?:\+|plus\b|más\b)",
        text,
        re.I,
    ):
        return None
    digits = re.sub(r"[^0-9]", "", matches[0])
    if len(re.sub(r"[^0-9]", "", text)) != len(digits):
        return None
    return tools.normalize_phone("+" + digits)


class BrainLLM(Protocol):
    async def reply(
        self, system: str, messages: list[dict], specs: list[dict], *, tool_choice: dict
    ) -> dict:
        """Return Anthropic-style content blocks and optional usage."""
        ...


class AnthropicBrain:
    def __init__(self, client=None):
        self.client = client or AsyncAnthropic(api_key=config.ANTHROPIC_API_KEY)

    async def reply(self, system, messages, specs, *, tool_choice):
        reply = await self.client.messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=1024,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            tool_choice=tool_choice,
            tools=[
                dict(name=s["name"], description=s["description"], input_schema=s["parameters"])
                for s in specs
            ],
        )
        return reply.model_dump(exclude_none=True)


def unavailable(session: CallSession, language: str, error: Exception) -> dict:
    with suppress(Exception):
        session.log("brain_error", error=type(error).__name__)
    say = "Sorry, could you repeat that?" if language == "en" else "Lo siento, ¿puede repetirlo?"
    return {"say": say, "phrase": None, "error": "brain_unavailable"}


class Brain:
    def __init__(self, session: CallSession, *, llm: BrainLLM | None = None) -> None:
        self.session = session
        self.llm = llm
        self.history: list[dict] = []
        self._lock = asyncio.Lock()
        self._system = None
        self._readback: Readback | None = None
        self._visits = []
        self._visits_of = None
        self._listed_visits = False
        # The staged change whose read-back reached the caller, and the request that
        # carried the last reply. The voice adds a request to `undelivered` when the
        # caller spoke before its reply did.
        self._read_key = None
        self._staged: Readback | None = None
        self._last_request = None
        self.last_error: Exception | None = None
        self._task_errors: weakref.WeakKeyDictionary[asyncio.Task, Exception] = (
            weakref.WeakKeyDictionary()
        )
        self.undelivered = weakref.WeakSet()

    def error_for(self, task: asyncio.Task | None) -> Exception | None:
        if task is not None and task in self._task_errors:
            return self._task_errors[task]
        return self.last_error

    async def ask(self, request: str, language: str) -> dict:
        start = self.session.elapsed()
        current = asyncio.current_task()
        try:
            self.session.log("brain_request", request=request, language=language)
            async with asyncio.timeout(config.BRAIN_TIMEOUT_SECS), self._lock:
                self.last_error = None
                result = await self._run(request)
                pending = self.session.pending
                if pending and was_read(pending, result["say"]):
                    self._read_key = pending.operation_key
                self._last_request = current
        except Exception as exc:
            self.last_error = exc
            if current is not None:
                self._task_errors[current] = exc
            result = unavailable(self.session, language, exc)
        with suppress(Exception):
            self.session.log("brain_reply", secs=round(self.session.elapsed() - start, 3), **result)
        return result

    async def _run(self, request: str) -> dict:
        if self.llm is None:
            self.llm = AnthropicBrain()
        # The call clock, starting language and catalogue form a stable prefix.
        # Subsequent turns can switch language without changing tool history.
        if self._system is None:
            self._system = self.session.instructions(brain=True)
        system = self._system
        specs = tools.tools_for_session(self.session)
        content = request
        if self.session.language == "en":
            # The catalogue and most examples are Spanish even on English calls.
            content = (
                "Caller language: English. Reply in English unless asked to switch.\n" + request
            )
        caller = self.session.last_caller_text
        words = caller.text if caller and caller.text in request else ""
        phone = _explicit_contact(words)
        asked = request
        with suppress(ValueError, KeyError, TypeError):
            asked = json.loads(request)["current_request"]
        # Barge-in over a progress line drops the reply but not the work. The
        # caller cannot agree to a read-back they never heard.
        if self._last_request in self.undelivered:
            self._read_key = self._readback = None
            content = (
                "The caller spoke before hearing your last reply. Say again what matters.\n"
                + content
            )
        messages = [*self.history, {"role": "user", "content": content}]
        remaining = 6
        staged_here = False
        # Treat an explicit registration correction as a real tool step so
        # neither the draft nor the model's history retains a stale name.
        if correcting_registration(self.session, request):
            await self._drop_registration(messages)
            remaining -= 1
        # A mixed-language request can explicitly switch languages before
        # the speech provider's language tag catches up.
        switch = re.search(
            r"\b(speak|in|en|hablar) (english|spanish|inglés|español)\b", request, re.I
        )
        prior_answer = None
        retried_empty = False
        offer_slots = []
        phrase = None
        while True:
            reply = await self.llm.reply(
                system, messages, specs, tool_choice={"type": "auto" if remaining else "none"}
            )
            if usage := reply.get("usage"):
                self.session.log(
                    "usage",
                    service="brain",
                    model=config.ANTHROPIC_MODEL,
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    cache_read_tokens=usage.get("cache_read_input_tokens", 0),
                    cache_write_tokens=usage.get("cache_creation_input_tokens", 0),
                )
            blocks = reply["content"]
            messages.append({"role": "assistant", "content": blocks})
            calls = [b for b in blocks if b["type"] == "tool_use"]
            if not calls:
                say = " ".join(b["text"] for b in blocks if b["type"] == "text").strip()
                if not say and prior_answer:
                    # Haiku sometimes says goodbye in the same response as
                    # record_no_action and sends an empty turn after its result.
                    say = prior_answer
                    messages[-1]["content"] = say
                if not say and not retried_empty:
                    # Retry only speech, never re-run a completed batch of tools.
                    messages.pop()
                    remaining = 0
                    retried_empty = True
                    continue
                if not say:
                    raise ValueError("empty brain reply")
                if offer_slots and not phrase and not self.session.emergency_referred:
                    # The caller can go on to book for someone else.
                    same = self._visits_of == self.session.identified
                    visits = self._visits if same else []
                    existing = tuple(datetime.fromisoformat(v["start"]["iso"]) for v in visits)
                    checked = checked_offer(say, offer_slots, self.session.language, existing)
                    # The caller often gives the new week a turn after identifying.
                    if visits and not self._listed_visits:
                        checked = move_dates(checked, visits, offer_slots, self.session.language)
                        self._listed_visits = True
                    if checked != say:
                        say = checked
                        messages[-1]["content"] = say
                self.history = messages
                return {"say": say, "phrase": phrase}
            if not remaining:
                raise ValueError("tools disabled")
            # Keep a valid transcript even if cancellation lands midway through a
            # parallel batch. Replace the provisional note on successful completion.
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": call["id"],
                    "content": "Interrupted. Outcome unknown.",
                    "is_error": True,
                }
                for call in calls
            ]
            messages.append({"role": "user", "content": results})
            self.history = [
                *messages,
                {
                    "role": "assistant",
                    "content": "Request interrupted. Check completed tool results before retrying.",
                },
            ]
            direct = None
            read_back = False  # built by code from the pending change
            prior_answer = None
            # A combined registration and booking ends with the same trusted
            # summary as two separate tool calls. Do not speak over errors,
            # other questions or a request that also tried to confirm.
            names = [c["name"] for c in calls]
            terminal = len(calls) == 1 or names in (
                ["register_patient", "book"],
                ["discard_pending", "register_patient", "book"],
                ["discard_pending", "book"],
                ["discard_pending", "move"],
            )
            for call, entry in zip(calls, results, strict=True):
                if remaining:
                    remaining -= 1
                    pending = self.session.pending
                    unread = pending and pending.operation_key != self._read_key
                    if pending and call["name"] == "confirm_pending" and (staged_here or unread):
                        entry["content"] = "Read the pending change and wait for a new caller turn."
                        if phrase:
                            pass
                        elif pending.kind == "register":
                            direct = registration_question(
                                pending.new_patient, self.session.language
                            )
                            read_back = True
                        elif self._staged:
                            direct = self._staged.question(None, self.session)
                            self._readback = self._staged
                            read_back = True
                        continue
                    if phone and call["name"] == "take_message":
                        # A missing area code can still pass E.164 validation.
                        # Use the caller's digits before the immediate write.
                        call["input"] = {**call["input"], "phone": phone}
                    result = await tools.call_tool(
                        self.session, call["name"], call["input"], tool_call_id=call["id"]
                    )
                    if (
                        len(calls) == 1
                        and call["name"] == "record_no_action"
                        and self.session.can_say_goodbye()
                    ):
                        prior_answer = " ".join(
                            b["text"] for b in blocks if b["type"] == "text"
                        ).strip()
                    if (
                        len(calls) == 1
                        and result.get("error") == "caller_said_no"
                        and not result.get("discarded")
                        and self.session.pending
                        and self.session.pending.kind == "cancel"
                    ):
                        # Follow a spoken switch immediately, even when the
                        # language tag still describes the start of the turn.
                        english = self.session.language == "en"
                        if switch:
                            english = switch[2].lower() in {"english", "inglés"}
                        direct = (
                            "Shall I cancel it? Please say just yes or no."
                            if english
                            else "¿La cancelo? Dígame solo sí o no, por favor."
                        )
                    if result.get("emergency_phrase_played"):
                        phrase = "emergency"
                    if result.get("ok"):
                        name = call["name"]
                        if name == "list_appointments":
                            self._visits = result["appointments"]
                            self._visits_of = self.session.identified
                        if name == "search_availability":
                            # Parallel searches can each supply one alternative.
                            offer_slots = [*result["slots"], *offer_slots]
                            # Keep the complete result in the tool log. The spoken
                            # offer only needs start times. Adjacent end times
                            # are easy to mistake for the next available start.
                            result = {
                                **result,
                                "slots": [
                                    {key: value for key, value in slot.items() if key != "end"}
                                    for slot in result["slots"]
                                ],
                            }
                        if name in ("book", "cancel", "move", "take_message"):
                            offer_slots = []
                        if name in ("register_patient", "book", "move", "cancel"):
                            staged_here = True
                            self._read_key = None
                            self._staged = (
                                None
                                if name == "register_patient"
                                else Readback.staged(self.session, result)
                            )
                        if name == "confirm_pending":
                            self._readback = None
                            self._visits = []
                            # "Yes, and where are you?" still needs an answer.
                            # Gemini's transcript can land while the save waits for it.
                            late = self.session.last_caller_text
                            terminal = terminal and "?" not in asked + (late.text if late else "")
                        if terminal and call is calls[-1] and not phrase and not switch:
                            direct = self._spoken_result(name, result)
                            read_back = bool(direct) and name != "confirm_pending"
                    else:
                        terminal = False
                    content = json.dumps(result, ensure_ascii=False)
                else:
                    content = "Tool limit reached. Answer now."
                entry["content"] = content
                entry.pop("is_error")

            if direct:
                if read_back and self.session.pending:
                    self._read_key = self.session.pending.operation_key
                self.history = [*messages, {"role": "assistant", "content": direct}]
                return {"say": direct, "phrase": phrase}

    async def _drop_registration(self, messages):
        call_id = f"tc_{secrets.token_hex(4)}"
        result = await tools.call_tool(self.session, "discard_pending", {}, tool_call_id=call_id)
        if not result.get("ok"):
            raise ValueError("could not discard previous draft")
        call = {"type": "tool_use", "id": call_id, "name": "discard_pending", "input": {}}
        reply = {
            "type": "tool_result",
            "tool_use_id": call_id,
            "content": json.dumps(result, ensure_ascii=False),
        }
        messages.extend(
            [{"role": "assistant", "content": [call]}, {"role": "user", "content": [reply]}]
        )
        self.history = [*messages, {"role": "assistant", "content": "Previous draft discarded."}]

    def _spoken_result(self, name: str, result: dict) -> str | None:
        """Only terminal, successful actions can skip the next inference."""
        if name == "confirm_pending":
            answer = receipt(result["change"], self.session.language)
            if self.session.emergency_referred and result["change"] in ("register_book", "book"):
                answer += (
                    " La cita no sustituye ir a urgencias ahora."
                    if self.session.language == "es"
                    else " This visit cannot replace emergency care now."
                )
            return answer
        if name in ("book", "move", "cancel"):
            current = self._staged
            if current is not None:
                question = current.question(self._readback, self.session)
                self._readback = current
                return question
        return None
