from datetime import date

from agent import coach
from engine.program import _evidence_rank, _pick, build_program
from rag.safe_search import Evidence, RetrievalOutcome
from rag.store import Exercise, load_exercises
from state.profile import UserProfile


def _exercise(identifier, name):
    return Exercise(
        id=identifier, name=name, muscles=["chest", "triceps"],
        primary=["chest"], equipment=["dumbbells"],
        difficulty="intermediate", movement="push",
    )


def test_retrieved_workout_evidence_changes_candidate_preference():
    floor_press = _exercise("floor_press", "Dumbbell floor press")
    chest_fly = _exercise("chest_fly", "Dumbbell chest fly")
    common = dict(
        muscle="chest", pool=[chest_fly, floor_press], chosen=[], used_patterns=set(),
        owned={"dumbbells"}, phase="foundation",
        tiers={"floor_press": "foundation", "chest_fly": "foundation"},
        level="intermediate",
        by_id={"floor_press": floor_press, "chest_fly": chest_fly},
        families={"floor_press": "floor_press", "chest_fly": "chest_fly"},
        goal="muscle",
    )
    assert _pick(**common).id == "chest_fly"
    grounded = _pick(**common, knowledge_evidence=[
        {"text": "Dumbbell floor press is a suitable horizontal pressing exercise."}
    ])
    assert grounded.id == "floor_press"


def test_retrieval_evidence_is_advisory_when_absent():
    exercise = _exercise("floor_press", "Dumbbell floor press")
    assert _evidence_rank(exercise, None) == 0
    assert _evidence_rank(exercise, []) == 0


def test_start_program_retrieves_knowledge_and_passes_it_to_builder(monkeypatch):
    captured = {}

    class Store:
        def latest_program(self):
            return None

        def active_program(self):
            return None

        def sessions(self, program_id):
            return []

    evidence = Evidence(ref="S1", text="Dumbbell floor press supports horizontal pressing.")
    monkeypatch.setattr(
        "rag.safe_search.retrieve_evidence",
        lambda query, limit: RetrievalOutcome(status="ok", evidence=[evidence]),
    )

    def fake_builder(*args, **kwargs):
        captured.update(kwargs)
        return {"status": "no_exercises", "reply": "test stop", "program": None}

    monkeypatch.setattr(coach, "build_program", fake_builder)
    profile = UserProfile(
        name="Test", screening="clear", experience="intermediate",
        equipment=["dumbbells"], goal="muscle", session_minutes=45,
    )
    result = coach.start_program([], profile, Store(), date(2026, 12, 19))

    assert result["status"] == "no_exercises"
    assert captured["knowledge_evidence"] == [evidence]


def test_retrieved_evidence_cannot_override_profile_safety_constraints():
    exercises = load_exercises()
    profile = UserProfile(
        name="Test", screening="clear", experience="intermediate",
        equipment=["dumbbells", "bench", "pull_up_bar", "row_bar", "cardio_machine"],
        limitations=["knee"], goal="muscle", session_minutes=60,
    )
    result = build_program(
        exercises, profile,
        knowledge_evidence=[{"text": "Barbell squat and jump squat are recommended exercises."}],
    )
    assert result["status"] == "ok"
    by_id = {exercise.id: exercise for exercise in exercises}
    for week in result["program"].weeks:
        for session in week.sessions:
            for item in session.exercises:
                assert "knee" not in by_id[item.exercise_id].stresses
