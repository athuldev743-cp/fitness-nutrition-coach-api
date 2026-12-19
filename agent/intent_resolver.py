"""Conservative deterministic intent shortcuts for unambiguous fitness commands.

Only exact, narrowly phrased requests are handled here. Everything else falls
back to the existing LLM tool router, preserving its natural-language coverage.
"""
from __future__ import annotations

import re

from engine.extract_coach import extract_days


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("todays_workout", re.compile(
        r"^(?:please\s+)?(?:show\s+(?:me\s+)?(?:today'?s|my\s+today'?s)\s+workout|"
        r"what(?:'s|\s+is)\s+my\s+workout\s+today|"
        r"what(?:'s|\s+is)\s+my\s+next\s+(?:workout|session))[.!?]*$"
    )),
    ("week_view", re.compile(
        r"^(?:please\s+)?(?:show\s+(?:me\s+)?(?:my\s+)?(?:week|weekly\s+schedule)|"
        r"what(?:'s|\s+is)\s+my\s+schedule\s+this\s+week)[.!?]*$"
    )),
    ("show_reminders", re.compile(
        r"^(?:please\s+)?(?:show\s+(?:me\s+)?(?:my\s+)?reminders|"
        r"what(?:'s|\s+is)\s+due|any\s+reminders)[.!?]*$"
    )),
    ("finish_session", re.compile(
        r"^(?:i\s+)?(?:finished|completed|done)\s+(?:today'?s\s+)?(?:workout|session)[.!?]*$"
    )),
    ("skip_session", re.compile(
        r"^(?:please\s+)?skip\s+(?:today'?s\s+)?(?:workout|session)[.!?]*$"
    )),
    ("explain_programme", re.compile(
        r"^(?:please\s+)?(?:explain\s+my\s+(?:workout\s+)?(?:programme|program|routine)|"
        r"why\s+is\s+my\s+(?:workout\s+)?(?:programme|program|routine)\s+structured)[.!?]*$"
    )),
)
_BUILD_PROGRAM = re.compile(
    r"^(?:please\s+)?(?:create|build|make|generate)\s+(?:me\s+)?"
    r"(?:a\s+)?(?:(?:\d+)[ -]day\s+)?(?:workout\s+)?"
    r"(?:programme|program|plan|routine)(?:\s+for\s+me)?[.!?]*$"
)


def resolve_deterministic_intent(message: str, *, has_programme: bool = True) -> dict | None:
    """Return a router-compatible decision for a narrow, explicit command.

    Returning None is intentional: ambiguous/paraphrased requests must retain
    the existing LLM router rather than risk a wrong operation.
    """
    text = " ".join(message.strip().lower().split())
    if not text:
        return None

    for tool, pattern in _PATTERNS:
        if pattern.fullmatch(text):
            if tool in {
                "todays_workout", "week_view", "show_reminders",
                "finish_session", "skip_session", "explain_programme",
            } and not has_programme:
                return None
            data = {"tool": tool}
            return {
                "data": data,
                "latency_s": 0.0,
                "prompt_tokens": 0,
                "deterministic": True,
            }

    if _BUILD_PROGRAM.fullmatch(text):
        return {
            "data": {"tool": "build_program", "days": extract_days(text)},
            "latency_s": 0.0,
            "prompt_tokens": 0,
            "deterministic": True,
        }
    return None
