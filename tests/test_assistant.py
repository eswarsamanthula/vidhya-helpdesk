"""Independent feature checks. These do not run the held-out evaluation."""

import json
from unittest.mock import Mock

import pytest

from helpdesk.conversation import Assistant, previous, split_questions
from helpdesk.journeys import JOURNEYS, checklist, next_action
from helpdesk.local_events import Events, export_chat, search
from helpdesk.student_ui import vote


def turn(bot, text, history):
    parts = bot.respond(text, history)
    history.extend([{"role": "user", "content": text}, {"role": "assistant", "parts": parts}])
    return parts


@pytest.mark.parametrize(
    "phrase",
    ["hi", "Hey there!", "Good morning", "thank you", "thanks!", "bye", "help", "What can you do?"],
)
def test_social_bypasses_retrieval(phrase, retriever):
    engine = Mock(wraps=retriever)
    engine.kb = retriever.kb
    assert Assistant(engine).respond(phrase, [])[0]["status"] == "social"
    engine.answer.assert_not_called()


@pytest.mark.parametrize(
    "phrase,ids",
    [
        ("Hello, when are exams and when are results published?", ["EXM01", "EXM07"]),
        ("library hours and hostel facilities", ["CAM10", "CAM01"]),
        (
            "What scholarships are available? How do I apply? When is the deadline?",
            ["SCH01", "SCH02", "SCH07"],
        ),
        ("What is the minimum attendance requirement? Is there a swimming pool?", ["ACA02", None]),
        ("exam schedule and results", ["EXM01", "EXM07"]),
    ],
)
def test_multiple(phrase, ids, retriever):
    assert [p.get("matched_question_id") for p in Assistant(retriever).respond(phrase, [])] == ids


def test_compound():
    assert len(split_questions("Which documents do I need for Class 10 and Class 12?")) == 1


@pytest.mark.parametrize(
    "topic,follow,expected",
    [
        ("admissions", "How do I apply?", "ADM05"),
        ("admissions", "What documents are required?", "ADM03"),
        ("admissions", "What about the fees?", "ADM07"),
        ("scholarships", "When is the deadline?", "SCH07"),
        ("placements", "Am I eligible?", "PLC02"),
        ("Does the campus have a library?", "What are its hours?", "CAM10"),
        ("exams", "What about results?", "EXM07"),
    ],
)
def test_context(topic, follow, expected, retriever):
    bot = Assistant(retriever)
    history = []
    turn(bot, topic, history)
    turn(bot, "thanks", history)
    assert turn(bot, follow, history)[0]["matched_question_id"] == expected
    assert bot.respond(follow, [])[0]["status"] == "clarify"


def test_clarify_and_resume(retriever):
    bot = Assistant(retriever)
    history = []
    turn(bot, "When is the deadline?", history)
    assert "Scholarships" in previous(history)["options"]
    assert turn(bot, "Scholarships", history)[0]["matched_question_id"] == "SCH07"


def test_no_guess_after_two_topics(retriever):
    bot = Assistant(retriever)
    h = []
    turn(bot, "admissions and scholarships", h)
    assert turn(bot, "How do I apply?", h)[0]["status"] == "clarify"


@pytest.mark.parametrize("category", list(JOURNEYS))
def test_checklist(category, kb, retriever):
    bot = Assistant(retriever)
    assert bot.respond(category + " checklist", [])[0]["category"] == category
    done = set()
    for step in checklist(kb, category, done):
        assert next_action(checklist(kb, category, done)) == step
        assert step["answer"] == kb.set_index("id").at[step["id"], "answer"]
        done.add(step["id"])
    assert done and next_action(checklist(kb, category, done)) is None


@pytest.mark.parametrize(
    "question,decision",
    [
        ("What is the minimum attendance requirement?", "Accepted"),
        ("college fees", "Rejected"),
        ("Is there a swimming pool?", "No candidate"),
    ],
)
def test_explanation(question, decision, retriever):
    result = Assistant(retriever).respond(question, [])[0]
    assert decision in result["explanation"]["reason"]
    assert result["score"] == retriever.answer(question)["score"]
    if decision == "Accepted":
        assert "attendance" in result["explanation"]["terms"]


def test_missing_price(retriever):
    p = Assistant(retriever).respond("What are the hostel fees?", [])[0]
    assert p["status"] == "fallback" and "withheld" in p["explanation"]["reason"]


def test_local_gaps(tmp_path):
    log = Events(tmp_path / "local.jsonl")
    log.gap("Is there a swimming pool?")
    log.gap("Does OVIT have a swimming pool?")
    log.gap("Email me at test@example.edu")
    assert log.counts()[0]["swimming pool"] == 2
    assert "test@" not in log.path.read_text()


def test_vote_once_and_anonymous(tmp_path):
    log = Events(tmp_path / "ratings")
    part = {"answer": "private"}
    vote(part, True, log)
    vote(part, False, log)
    vote({}, False, log)
    assert log.counts()[1] == {True: 1, False: 1}
    assert all(set(json.loads(line)) == {"helpful"} for line in log.path.read_text().splitlines())


def test_search(kb):
    assert "ACA02" in search(kb, "ATTENDANCE 75").id.values
    assert search(kb, "[.*").empty
    assert len(search(kb, "")) == 60


def test_export(retriever):
    history = []
    turn(Assistant(retriever), "library hours and hostel facilities", history)
    text = export_chat(history)
    assert "Fictional" in text and "8 am" in text and "laundry" in text


def test_no_benchmark_writes():
    from pathlib import Path
    import hashlib

    root = Path(__file__).resolve().parents[1]
    m = json.loads((root / "reports/metrics.json").read_text())
    assert m["total_queries"] == 85
    assert (
        hashlib.sha256((root / "data/holdout_queries.csv").read_bytes()).hexdigest()
        == m["test_dataset_sha256"]
    )


@pytest.mark.parametrize(
    "phrase,first",
    [
        ("Diploma checklist", "ADM08"),
        ("Graduation checklist", "ACA09"),
        ("Internship checklist", "PLC08"),
        ("Financial aid checklist", "SCH05"),
        ("Revaluation checklist", "EXM07"),
        ("Library checklist", "CAM10"),
    ],
)
def test_focused_path_and_next(phrase, first, kb, retriever):
    bot = Assistant(retriever)
    h = []
    turn(bot, phrase, h)
    part = turn(bot, "what's next?", h)[0]
    assert part["focused"]
    assert checklist(kb, part["category"], set(), True)[0]["id"] == first


def test_verb_carry(retriever):
    parts = Assistant(retriever).respond("How do I apply for admissions and scholarships?", [])
    assert [p["matched_question_id"] for p in parts] == ["ADM05", "SCH02"]


def test_switch_and_clear_context(retriever):
    bot = Assistant(retriever)
    a, b = [], []
    turn(bot, "Admissions", a)
    turn(bot, "Scholarships", b)
    assert turn(bot, "Deadline?", a)[0]["matched_question_id"] == "ADM02"
    assert turn(bot, "Deadline?", b)[0]["matched_question_id"] == "SCH07"
    b.clear()
    assert turn(bot, "Deadline?", b)[0]["status"] == "clarify"


def test_local_log_recovery(tmp_path):
    log = Events(tmp_path / "local")
    log.path.write_text("bad line\n")
    log.vote(True)
    assert log.counts()[1][True] == 1


def test_hidden_gap_does_not_retrain(retriever, tmp_path):
    bot = Assistant(retriever)
    q = "Is there a swimming pool?"
    before = bot.respond(q, [])
    Events(tmp_path / "local").gap(q)
    assert before == bot.respond(q, [])


def test_no_unsupported_followup_as_policy(retriever):
    bot = Assistant(retriever)
    h = []
    turn(bot, "Hostel facilities", h)
    assert turn(bot, "What about fees?", h)[0]["status"] == "fallback"


def test_export_plan_progress(kb, retriever):
    history = []
    turn(Assistant(retriever), "Admissions checklist", history)
    text = export_chat(history, lambda part: checklist(kb, part["category"], {"ADM02"}))
    assert "[x] Check the application window" in text and "[ ] Gather" in text


def test_clarify_goal(retriever):
    bot = Assistant(retriever)
    h = []
    assert len(turn(bot, "Guide me", h)[0]["options"]) == 6
    assert turn(bot, "Examinations", h)[0]["status"] == "plan"


def test_restore_legacy_chat(retriever):
    history = [{"role": "assistant", "result": retriever.answer("Library hours")}]
    bot = Assistant(retriever)
    bot.restore(history)
    assert history[0]["parts"][0]["explanation"]["terms"]
    assert "8 am" in export_chat(history)
    assert bot.respond("What are its hours?", history)[0]["matched_question_id"] == "CAM10"


@pytest.mark.parametrize("paste", ["What? " * 16, "a" * 1250])
def test_bulk_paste_has_no_gap_or_retrieval(paste, retriever):
    engine = Mock(wraps=retriever)
    engine.kb = retriever.kb
    assert Assistant(engine).respond(paste, [])[0]["status"] == "clarify"
    engine.answer.assert_not_called()
