import pytest

from helpdesk.retriever import HelpdeskRetriever


def test_direct_question_retrieval(retriever):
    result = retriever.answer("What is the minimum attendance requirement?")
    assert result["status"] == "answered"
    assert result["matched_question_id"] == "ACA02"
    assert result["category"] == "Academics"
    assert 0.0 <= result["score"] <= 1.0
    assert result["answer"]


def test_paraphrased_question_retrieval(retriever):
    result = retriever.answer("How much attendance do I need to sit for exams?")
    assert result["status"] == "answered"
    assert result["matched_question_id"] == "ACA02"


def test_spelling_error_retrieval(retriever):
    result = retriever.answer("What is the atendance requirement?")
    assert result["status"] == "answered"
    assert result["matched_question_id"] == "ACA02"


def test_out_of_scope_question_falls_back(retriever):
    result = retriever.answer("What is the capital of France?")
    assert result["status"] == "fallback"
    assert result["matched_question_id"] is None
    assert "could not find" in result["answer"].lower()


def test_empty_input_handled(retriever):
    for value in ["", "   ", None]:
        result = retriever.answer(value)
        assert result["status"] == "empty"
        assert result["score"] == 0.0


def test_top_three_matches_are_ranked(retriever):
    result = retriever.answer("What is the minimum attendance requirement?")
    matches = result["top_matches"]
    assert 1 <= len(matches) <= 3
    scores = [m["score"] for m in matches]
    assert scores == sorted(scores, reverse=True)
    assert len({m["id"] for m in matches}) == len(matches)


def test_threshold_controls_fallback(kb):
    query = "What attendance is needed each semester?"
    low = HelpdeskRetriever(kb, threshold=0.0, spell_correct=True)
    high = HelpdeskRetriever(kb, threshold=0.99, spell_correct=True)
    assert low.answer(query)["status"] == "answered"
    assert high.answer(query)["status"] == "fallback"


def test_ambiguous_query_flagged(retriever):
    result = retriever.answer("What is the schedule for exams and results?")
    assert result["status"] == "answered"
    assert result["ambiguous"] is True
    assert len(result["top_matches"]) >= 2


def test_configurable_configurations_produce_results(kb):
    for config in ["word_tfidf", "char_tfidf", "hybrid_gated", "word_char_union"]:
        engine = HelpdeskRetriever(kb, config_name=config, threshold=0.2)
        result = engine.answer("When are semester exams held?")
        assert result["status"] == "answered"
        assert result["matched_question_id"]


def test_hybrid_gate_rejects_unrelated_query(kb):
    engine = HelpdeskRetriever(
        kb, config_name="hybrid_gated", threshold=0.30,
        word_weight=0.2, word_floor=0.08, min_gate_hits=1,
    )
    assert engine.answer("Who won the cricket world cup?")["status"] == "fallback"
    assert engine.answer("What is the atendance requirement?")["matched_question_id"] == "ACA02"


def test_invalid_configuration_raises(kb):
    with pytest.raises(ValueError):
        HelpdeskRetriever(kb, config_name="neural_network")
    with pytest.raises(ValueError):
        HelpdeskRetriever(kb, threshold=1.5)


def test_result_contains_required_fields(retriever):
    result = retriever.answer("What hostel facilities are available on campus?")
    for key in [
        "status", "query", "answer", "matched_question_id", "matched_question",
        "category", "score", "similarity_score", "top_matches", "alternatives",
        "ambiguous", "threshold",
    ]:
        assert key in result
