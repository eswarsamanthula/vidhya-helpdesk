from pathlib import Path

import pandas as pd
import pytest

from helpdesk.config import CALIBRATION_PATH, HOLDOUT_PATH, TEST_PATH
from helpdesk.evaluation import (
    EvaluationDataError,
    error_rows,
    evaluate_retriever,
    load_queries,
    select_best,
)


def test_holdout_dataset_shape_and_types():
    queries = load_queries(HOLDOUT_PATH)
    assert len(queries) >= 80
    assert queries["query_id"].is_unique
    assert queries["query"].is_unique
    counts = queries["query_type"].value_counts()
    assert counts["direct"] >= 3
    assert counts["paraphrase"] >= 40
    assert counts["ambiguous"] >= 10
    assert counts["out_of_scope"] >= 15
    assert queries.loc[queries["expect_fallback_bool"], "expected_id_list"].map(len).eq(0).all()


def test_calibration_and_holdout_are_separate():
    calibration = load_queries(CALIBRATION_PATH)
    holdout = load_queries(HOLDOUT_PATH)
    legacy = load_queries(TEST_PATH)
    assert len(calibration) >= 80
    assert not set(calibration["query"].str.casefold()) & set(holdout["query"].str.casefold())
    assert not set(legacy["query"].str.casefold()) & set(holdout["query"].str.casefold())


def test_metrics_denominators(retriever):
    queries = load_queries(HOLDOUT_PATH).head(10)
    detail, metrics = evaluate_retriever(retriever, queries)
    supported = detail[~detail["expect_fallback"]]
    unsupported = detail[detail["expect_fallback"]]
    assert metrics["total_queries"] == len(queries)
    assert metrics["supported_queries"] == len(supported)
    assert metrics["unsupported_queries"] == len(unsupported)
    assert metrics["overall_accuracy"] == pytest.approx(detail["correct"].mean(), abs=1e-4)
    if len(supported):
        assert metrics["top1_supported_accuracy"] == pytest.approx(
            supported["top1_hit"].mean(), abs=1e-4
        )
    if len(unsupported):
        assert metrics["unsupported_detection_rate"] == pytest.approx(
            (unsupported["status"] != "answered").mean(), abs=1e-4
        )


def test_error_rows_only_contains_errors(retriever):
    queries = load_queries(HOLDOUT_PATH)
    detail, _ = evaluate_retriever(retriever, queries)
    errors = error_rows(detail)
    assert errors["correct"].eq(False).all() | (errors["category_correct"].eq(False)).all()


def test_selection_prefers_higher_balanced_score():
    rows = pd.DataFrame(
        [
            {"config_name": "a", "spell_correct": True, "threshold": 0.2,
             "balanced_score": 0.8, "overall_accuracy": 0.8,
             "top1_supported_accuracy": 0.8, "false_acceptance_rate": 0.1},
            {"config_name": "b", "spell_correct": True, "threshold": 0.3,
             "balanced_score": 0.9, "overall_accuracy": 0.9,
             "top1_supported_accuracy": 0.9, "false_acceptance_rate": 0.0},
        ]
    )
    assert select_best(rows)["config_name"] == "b"


def test_invalid_query_file_raises(tmp_path: Path):
    path = tmp_path / "bad.csv"
    path.write_text("query_id,query\n1,hello\n", encoding="utf-8")
    with pytest.raises(EvaluationDataError):
        load_queries(path)

