"""Pure silence guard and dead-air state machine (contracts §5.11, §7.1–§7.7).

Fed with events and the call's timing clock (`now`, monotonic seconds since call
start); produces log events and control actions without touching audio or I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from app import config

# Progress cues and dead-air prompts do not count as answering a caller turn.
_NON_ANSWERING_PHRASES: frozenset[str] = frozenset(
    {"hold", "hold_diary", "hold_check", "hold_short", "still_there", "cap_warning", "recover"}
)


@dataclass(frozen=True)
class HygieneSettings:
    """Numeric thresholds for the silence guard and dead-air prompts (§7.6)."""

    response_timeout_secs: float = 5.0
    guard_max_per_call: int = 4
    idle_prompt_secs: float = 10.0
    idle_prompt_max: int = 2
    echo_tail_secs: float = 0.5

    @classmethod
    def from_config(cls) -> HygieneSettings:
        return cls(
            response_timeout_secs=config.RESPONSE_TIMEOUT_SECS,
            guard_max_per_call=config.GUARD_MAX_PER_CALL,
            idle_prompt_secs=config.IDLE_PROMPT_SECS,
            idle_prompt_max=config.IDLE_PROMPT_MAX,
            echo_tail_secs=config.ECHO_TAIL_SECS,
        )


@dataclass(frozen=True)
class LogEvent:
    kind: str
    fields: dict[str, Any]


@dataclass(frozen=True)
class PlayPhrase:
    phrase_id: str


@dataclass(frozen=True)
class Nudge:
    pass


@dataclass(frozen=True)
class EndCall:
    phrase_id: str | None
    immediate: bool = False


Action = LogEvent | PlayPhrase | Nudge | EndCall


class CallHygiene:
    """Response guard and dead-air tracker driven purely by events and `now`."""

    def __init__(
        self,
        *,
        supports_nudge: bool = False,
        settings: HygieneSettings | None = None,
    ) -> None:
        self.supports_nudge = supports_nudge
        self.settings = settings or HygieneSettings.from_config()

        self.turn: int = 0
        self.turn_answered: bool = True
        self.turn_skipped_logged: bool = False

        self.agent_speaking: bool = False
        self.agent_audio_end: float | None = None
        self.busy_depth: int = 0
        self.closing: bool = False

        self.guard_state: Literal["idle", "armed", "recovering"] = "idle"
        self.guard_turn: int = 0
        self.guard_armed_at: float | None = None
        self.guard_deadline: float | None = None
        self.guard_attempt: int = 0
        self.guard_firings: int = 0
        self.consecutive_failures: int = 0
        self.held_while_busy: bool = False

        self.idle_prompts: int = 0
        self.idle_deadline: float | None = None
        self.idle_held: bool = False

    def _maybe_skip_previous_turn(self) -> list[Action]:
        if self.turn > 0 and not self.turn_answered and not self.turn_skipped_logged:
            self.turn_skipped_logged = True
            return [LogEvent("turn_skipped", {"turn": self.turn})]
        return []

    def on_caller_speech_started(
        self, now: float, *, speech_start: float | None = None
    ) -> list[Action]:
        """Handle transport speech onset.

        Speech that could still be echo (§7.7) disarms and resets nothing until its
        transcript is classified. Dead air is judged from transcripts, never loudness,
        so VAD speech onset never resets `idle_prompts` or `idle_deadline`.
        """
        if self.closing:
            return []
        onset = now if speech_start is None else speech_start
        could_be_echo = self.agent_speaking or (
            self.agent_audio_end is not None
            and onset < self.agent_audio_end + self.settings.echo_tail_secs
        )
        if could_be_echo:
            return []
        self.guard_state = "idle"
        self.guard_deadline = None
        self.held_while_busy = False
        return []

    def on_caller_transcript(self, now: float, *, echo: bool = False) -> list[Action]:
        """Handle a final caller transcript (§7.1, §7.4, §7.7)."""
        if echo or self.closing:
            return []

        actions = self._maybe_skip_previous_turn()
        self.idle_prompts = 0
        self.idle_deadline = None
        self.idle_held = False

        self.turn += 1
        self.turn_answered = False
        self.turn_skipped_logged = False
        self.guard_attempt = 0

        if not self.agent_speaking:
            self.guard_state = "armed"
            self.guard_turn = self.turn
            self.guard_armed_at = now
            if self.busy_depth > 0:
                self.guard_deadline = None
                self.held_while_busy = True
            else:
                self.guard_deadline = now + self.settings.response_timeout_secs
                self.held_while_busy = False
        else:
            self.guard_state = "idle"
            self.guard_deadline = None
            self.held_while_busy = False
        return actions

    def on_transcript_missing(self, now: float, *, speech_end: float) -> list[Action]:
        """Handle `transcript_missing` (§5.11, §7.1): arms only the silence guard."""
        if self.closing:
            return []

        actions = self._maybe_skip_previous_turn()
        # Does not reset `idle_prompts` (§5.11); only pauses dead-air while waiting.
        self.idle_deadline = None
        self.idle_held = False

        self.turn += 1
        self.turn_answered = False
        self.turn_skipped_logged = False
        self.guard_attempt = 0

        if not self.agent_speaking:
            self.guard_state = "armed"
            self.guard_turn = self.turn
            self.guard_armed_at = speech_end
            if self.busy_depth > 0:
                self.guard_deadline = None
                self.held_while_busy = True
            else:
                self.guard_deadline = speech_end + self.settings.response_timeout_secs
                self.held_while_busy = False
        else:
            self.guard_state = "idle"
            self.guard_deadline = None
            self.held_while_busy = False
        return actions

    def on_agent_audio_started(
        self,
        now: float,
        *,
        is_phrase: bool = False,
        phrase_id: str | None = None,
    ) -> list[Action]:
        """Handle agent audio leaving the server (model speech or fixed phrase)."""
        self.agent_speaking = True
        self.idle_deadline = None
        self.idle_held = False

        if is_phrase and phrase_id == "recover":
            return []

        actions: list[Action] = []
        if self.guard_state == "recovering" and not is_phrase:
            armed_at = now if self.guard_armed_at is None else self.guard_armed_at
            extra = round(max(0.0, now - armed_at), 3)
            self.consecutive_failures = 0
            self.guard_state = "idle"
            self.guard_deadline = None
            self.held_while_busy = False
            self.turn_answered = True
            actions.append(
                LogEvent(
                    "silence_guard_recovered",
                    {"turn": self.guard_turn, "extra_secs": extra},
                )
            )
            return actions

        if self.guard_state == "armed":
            if not is_phrase or phrase_id not in _NON_ANSWERING_PHRASES:
                self.guard_state = "idle"
                self.guard_deadline = None
                self.held_while_busy = False
                self.turn_answered = True
            else:
                # A non-answering clip (e.g. hold) disarms the active wait; if a busy
                # scope is open, ending that scope re-arms with a fresh deadline.
                self.guard_state = "idle"
                self.guard_deadline = None
        elif not is_phrase or phrase_id not in _NON_ANSWERING_PHRASES:
            self.turn_answered = True

        return actions

    def on_agent_audio_ended(self, now: float, *, goodbye_pending: bool = False) -> list[Action]:
        """Handle agent audio finishing; starts the dead-air timer when idle (§7.4)."""
        self.agent_speaking = False
        self.agent_audio_end = now
        if self.closing or goodbye_pending or self.guard_state != "idle":
            return []
        if self.busy_depth > 0:
            self.idle_held = True
            self.idle_deadline = None
            return []
        self.idle_deadline = now + self.settings.idle_prompt_secs
        self.idle_held = False
        return []

    def on_busy_started(self, now: float) -> list[Action]:
        """Hold both the silence guard and dead-air timer while a tool/brain works."""
        self.busy_depth += 1
        if self.guard_state in ("armed", "recovering") or (
            self.turn > 0 and not self.turn_answered
        ):
            self.held_while_busy = True
            self.guard_deadline = None
        if self.idle_deadline is not None:
            self.idle_held = True
            self.idle_deadline = None
        return []

    def on_busy_ended(self, now: float, *, goodbye_pending: bool = False) -> list[Action]:
        """Release the busy hold; re-arms the guard with a fresh deadline (§7.1)."""
        self.busy_depth = max(0, self.busy_depth - 1)
        if self.busy_depth > 0 or self.closing:
            return []

        if self.held_while_busy:
            self.held_while_busy = False
            if not self.agent_speaking and not self.turn_answered:
                if self.guard_state == "idle":
                    self.guard_state = "armed"
                    self.guard_turn = self.turn
                self.guard_armed_at = now
                self.guard_deadline = now + self.settings.response_timeout_secs
            else:
                self.guard_state = "idle"
                self.guard_deadline = None
            return []

        if (
            self.idle_held
            and not self.agent_speaking
            and self.guard_state == "idle"
            and not goodbye_pending
        ):
            self.idle_held = False
            self.idle_deadline = now + self.settings.idle_prompt_secs
        return []

    def mark_closing(self) -> None:
        self.closing = True
        self.guard_state = "idle"
        self.guard_deadline = None
        self.held_while_busy = False
        self.idle_deadline = None
        self.idle_held = False

    def tick(self, now: float, *, goodbye_pending: bool = False) -> list[Action]:
        """Advance timers at monotonic call time `now`."""
        if self.closing or self.busy_depth > 0:
            return []

        # 1. Response guard (§7.1, §7.3).
        if (
            self.guard_state == "armed"
            and self.guard_deadline is not None
            and now >= self.guard_deadline
        ):
            return self._fire_guard(now)

        if (
            self.guard_state == "recovering"
            and self.guard_deadline is not None
            and now >= self.guard_deadline
        ):
            return self._recovery_timed_out(now)

        # 2. Dead air after the agent spoke (§7.4).
        if (
            not self.agent_speaking
            and self.guard_state == "idle"
            and not goodbye_pending
            and self.idle_deadline is not None
            and now >= self.idle_deadline
        ):
            self.idle_deadline = None
            if self.idle_prompts < self.settings.idle_prompt_max:
                self.idle_prompts += 1
                return [
                    LogEvent("dead_air_prompt", {"count": self.idle_prompts}),
                    PlayPhrase("still_there"),
                ]
            self.mark_closing()
            return [EndCall("idle_close", immediate=False)]

        return []

    def _fire_guard(self, now: float) -> list[Action]:
        self.guard_firings += 1
        self.guard_attempt += 1
        armed_at = now if self.guard_armed_at is None else self.guard_armed_at
        waited = round(max(0.0, now - armed_at), 3)
        actions: list[Action] = [
            LogEvent(
                "silence_guard_fired",
                {
                    "turn": self.guard_turn,
                    "waited_secs": waited,
                    "attempt": self.guard_attempt,
                },
            )
        ]

        if not self.supports_nudge:
            self.consecutive_failures += 1
            if (
                self.consecutive_failures >= 2
                or self.guard_firings >= self.settings.guard_max_per_call
            ):
                self.mark_closing()
                actions.append(
                    LogEvent("voice_unresponsive", {"guard_firings": self.guard_firings})
                )
                actions.append(EndCall("technical_close", immediate=True))
                return actions
            actions.append(PlayPhrase("recover"))
            self.guard_state = "recovering"
            self.guard_armed_at = now
            self.guard_deadline = now + self.settings.response_timeout_secs
            return actions

        if self.guard_firings >= self.settings.guard_max_per_call:
            self.mark_closing()
            actions.append(LogEvent("voice_unresponsive", {"guard_firings": self.guard_firings}))
            actions.append(EndCall("technical_close", immediate=True))
            return actions

        actions.append(PlayPhrase("recover"))
        actions.append(Nudge())
        self.guard_state = "recovering"
        self.guard_armed_at = now
        self.guard_deadline = now + self.settings.response_timeout_secs
        return actions

    def _recovery_timed_out(self, now: float) -> list[Action]:
        armed_at = now if self.guard_armed_at is None else self.guard_armed_at
        if not self.supports_nudge:
            self.guard_firings += 1
            self.guard_attempt += 1
            self.consecutive_failures += 1
            waited = round(max(0.0, now - armed_at), 3)
            self.mark_closing()
            return [
                LogEvent(
                    "silence_guard_fired",
                    {
                        "turn": self.guard_turn,
                        "waited_secs": waited,
                        "attempt": self.guard_attempt,
                    },
                ),
                LogEvent("voice_unresponsive", {"guard_firings": self.guard_firings}),
                EndCall("technical_close", immediate=True),
            ]

        self.consecutive_failures += 1
        if self.consecutive_failures >= 2:
            self.mark_closing()
            return [
                LogEvent("voice_unresponsive", {"guard_firings": self.guard_firings}),
                EndCall("technical_close", immediate=True),
            ]

        # First failed recovery in a row: play `recover` and `nudge()` once more (§7.3).
        self.guard_firings += 1
        self.guard_attempt += 1
        waited = round(max(0.0, now - armed_at), 3)
        actions: list[Action] = [
            LogEvent(
                "silence_guard_fired",
                {
                    "turn": self.guard_turn,
                    "waited_secs": waited,
                    "attempt": self.guard_attempt,
                },
            )
        ]
        if self.guard_firings >= self.settings.guard_max_per_call:
            self.mark_closing()
            actions.append(LogEvent("voice_unresponsive", {"guard_firings": self.guard_firings}))
            actions.append(EndCall("technical_close", immediate=True))
            return actions

        actions.append(PlayPhrase("recover"))
        actions.append(Nudge())
        self.guard_armed_at = now
        self.guard_deadline = now + self.settings.response_timeout_secs
        return actions
