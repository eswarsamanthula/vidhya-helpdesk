from pathlib import Path

import pandas as pd
import pytest

from helpdesk.config import CATEGORIES, KB_PATH
from helpdesk.knowledge_base import (
    KnowledgeBaseError,
    category_summary,
    load_knowledge_base,
    validate_knowledge_base,
)


def test_knowledge_base_has_required_size_and_categories(kb):
    assert len(kb) >= 50
    assert kb["id"].is_unique
    assert set(kb["category"]) == set(CATEGORIES)
    counts = kb["category"].value_counts()
    for category in CATEGORIES:
        assert counts[category] >= 10
    assert (kb["question"].str.len() > 10).all()
    assert (kb["answer"].str.len() > 20).all()


def test_category_summary(kb):
    summary = category_summary(kb)
    assert list(summary["Category"]) == CATEGORIES
    assert summary["Questions"].sum() == len(kb)


def test_validation_rejects_duplicate_ids(kb):
    bad = pd.concat([kb, kb.iloc[[0]]], ignore_index=True)
    errors = validate_knowledge_base(bad)
    assert any("Duplicate id" in e for e in errors)


def test_validation_rejects_duplicate_questions(kb):
    bad = kb.copy()
    bad.loc[1, "question"] = bad.loc[0, "question"]
    errors = validate_knowledge_base(bad)
    assert any("Duplicate question" in e for e in errors)


def test_validation_rejects_blank_answer(kb):
    bad = kb.copy()
    bad.loc[0, "answer"] = "   "
    errors = validate_knowledge_base(bad)
    assert any("answer" in e for e in errors)


def test_validation_rejects_invalid_category(kb):
    bad = kb.copy()
    bad.loc[0, "category"] = "Hostel Life"
    errors = validate_knowledge_base(bad)
    assert any("Invalid category" in e for e in errors)


def test_validation_rejects_missing_columns(kb):
    errors = validate_knowledge_base(kb.drop(columns=["answer"]))
    assert errors and "Missing required column" in errors[0]


def test_missing_file_raises():
    with pytest.raises(KnowledgeBaseError):
        load_knowledge_base(Path("does_not_exist.csv"))


def test_aliases_are_present(kb):
    assert "aliases" in kb.columns
    assert (kb["aliases"].str.len() > 0).all()
