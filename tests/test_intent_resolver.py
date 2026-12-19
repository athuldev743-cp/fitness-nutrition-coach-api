from agent.intent_resolver import resolve_deterministic_intent


def _tool(message: str, *, has_programme: bool = True):
    decision = resolve_deterministic_intent(message, has_programme=has_programme)
    return decision["data"]["tool"] if decision else None


def test_clear_read_commands_bypass_llm_router():
    assert _tool("Show me today's workout") == "todays_workout"
    assert _tool("What's my workout today?") == "todays_workout"
    assert _tool("Show my weekly schedule") == "week_view"
    assert _tool("Show me my reminders") == "show_reminders"
    assert _tool("Explain my programme") == "explain_programme"


def test_explicit_write_commands_keep_existing_confirmation_tools():
    assert _tool("I finished today's workout") == "finish_session"
    assert _tool("Skip today's session") == "skip_session"


def test_clear_programme_creation_extracts_days_without_llm():
    decision = resolve_deterministic_intent("Build me a 4-day workout programme")
    assert decision is not None
    assert decision["data"] == {"tool": "build_program", "days": 4}
    assert decision["latency_s"] == 0.0
    assert decision["prompt_tokens"] == 0


def test_ambiguous_or_open_ended_requests_fall_back_to_llm():
    assert resolve_deterministic_intent(
        "I want to get stronger but I am not sure how to train"
    ) is None
    assert resolve_deterministic_intent(
        "Can you explain why my programme is structured this way?"
    ) is None
    assert resolve_deterministic_intent("What should I do today?") is None


def test_programme_dependent_commands_do_not_bypass_when_no_programme_exists():
    assert _tool("Show me today's workout", has_programme=False) is None
    assert _tool("Show my weekly schedule", has_programme=False) is None
    assert _tool("I finished today's workout", has_programme=False) is None


def test_empty_message_is_not_classified():
    assert resolve_deterministic_intent("   ") is None
