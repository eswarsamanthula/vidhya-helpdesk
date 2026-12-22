from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helpdesk.config import KB_PATH, load_selected_settings
from helpdesk.knowledge_base import load_knowledge_base
from helpdesk.preprocessing import TextPreprocessor, build_vocabulary
from helpdesk.retriever import HelpdeskRetriever


@pytest.fixture(scope="session")
def kb() -> pd.DataFrame:
    return load_knowledge_base(KB_PATH)


@pytest.fixture(scope="session")
def preprocessor(kb) -> TextPreprocessor:
    return TextPreprocessor(build_vocabulary(kb["question"] + " " + kb["aliases"]), True)


@pytest.fixture(scope="session")
def retriever(kb) -> HelpdeskRetriever:
    settings = load_selected_settings()
    return HelpdeskRetriever(
        kb,
        config_name=settings["config_name"],
        threshold=float(settings["threshold"]),
        spell_correct=bool(settings["spell_correct"]),
        word_weight=float(settings.get("word_weight", 0.70)),
        word_floor=float(settings.get("word_floor", 0.08)),
        min_gate_hits=int(settings.get("min_gate_hits", 1)),
    )

@pytest.fixture(autouse=True)
def isolated_assistant_events(monkeypatch, tmp_path):
    """No test interactions should affect actual student analytics."""
    monkeypatch.setenv("OVIT_EVENT_FILE", str(tmp_path / "test-events.jsonl"))
