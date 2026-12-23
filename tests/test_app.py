from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=40)


def test_application_starts_without_exceptions():
    at = _app().run()
    assert not at.exception
    assert at.title[0].value == "College Helpdesk Assistant"
    assert len(at.chat_input) == 1
    assert len(at.tabs) == 3


def test_application_answers_supported_question():
    at = _app().run()
    at.chat_input[0].set_value("What is the minimum attendance requirement?").run()
    assert not at.exception
    assert len(at.chat_message) == 2
    rendered = " ".join(m.value for m in at.markdown)
    assert "75 percent" in rendered
    assert "Academics" in rendered


def test_application_rejects_out_of_scope_question():
    at = _app().run()
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert not at.exception
    warnings = " ".join(w.value for w in at.warning).lower()
    assert "could not find" in warnings


def test_clear_chat_button():
    at = _app().run()
    at.chat_input[0].set_value("What is the minimum attendance requirement?").run()
    assert len(at.chat_message) == 2
    clear = next(b for b in at.button if b.label == "Clear chat")
    clear.click().run()
    assert len(at.chat_message) == 0


def test_hosted_activity_is_session_scoped(monkeypatch):
    monkeypatch.delenv("OVIT_EVENT_FILE", raising=False)
    first = _app().run()
    first.chat_input[0].set_value("What is the weather on Jupiter?").run()
    assert not first.exception
    events = first.session_state["session_events"]
    assert sum(events.counts()[0].values()) == 1
    events.vote(True)
    first.run()
    assert first.session_state["session_events"].counts()[1][True] == 1
    second = _app().run()
    assert not second.exception
    assert second.session_state["session_events"].counts() == ({}, {})
