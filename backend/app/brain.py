"""One text conversation per speech-to-speech call (contracts §4.1)."""

import asyncio
import json
from contextlib import suppress
from typing import Protocol

from anthropic import AsyncAnthropic

from app import config, tools
from app.confirmation import Readback, receipt
from app.session import CallSession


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
        self._readback: Readback | None = None

    async def ask(self, request: str, language: str) -> dict:
        start = self.session.elapsed()
        try:
            self.session.log("brain_request", request=request, language=language)
            async with asyncio.timeout(config.BRAIN_TIMEOUT_SECS), self._lock:
                result = await self._run(request)
        except Exception as exc:
            result = unavailable(self.session, language, exc)
        with suppress(Exception):
            self.session.log("brain_reply", secs=round(self.session.elapsed() - start, 3), **result)
        return result

    async def _run(self, request: str) -> dict:
        if self.llm is None:
            self.llm = AnthropicBrain()
        system = self.session.instructions(brain=True)
        specs = tools.tools_for_session(self.session)
        messages = [*self.history, {"role": "user", "content": request}]
        remaining = 6
        staged_here = False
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
                if not say:
                    raise ValueError("empty brain reply")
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
            for call, entry in zip(calls, results, strict=True):
                if remaining:
                    remaining -= 1
                    if staged_here and call["name"] == "confirm_pending":
                        entry["content"] = "Read the pending change and wait for a new caller turn."
                        continue
                    result = await tools.call_tool(
                        self.session, call["name"], call["input"], tool_call_id=call["id"]
                    )
                    if result.get("emergency_phrase_played"):
                        phrase = "emergency"
                    if result.get("ok"):
                        name = call["name"]
                        if name in ("register_patient", "book", "move", "cancel"):
                            staged_here = True
                        if len(calls) == 1 and not phrase:
                            direct = self._spoken_result(name, result)
                    content = json.dumps(result, ensure_ascii=False)
                else:
                    content = "Tool limit reached. Answer now."
                entry["content"] = content
                entry.pop("is_error")

            if direct:
                self.history = [*messages, {"role": "assistant", "content": direct}]
                return {"say": direct, "phrase": None}

    def _spoken_result(self, name: str, result: dict) -> str | None:
        """Only terminal, successful actions can skip the next inference."""
        if name == "confirm_pending":
            self._readback = None
            return receipt(result["change"], self.session.language)
        if name in ("book", "move", "cancel"):
            current = Readback.staged(self.session, result)
            if current is not None:
                question = current.question(self._readback, self.session)
                self._readback = current
                return question
        return None
