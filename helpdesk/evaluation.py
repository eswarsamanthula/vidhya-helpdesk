"""Calibration and final-test evaluation with explicit metric denominators."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CALIBRATION_PATH, TEST_PATH
from .retriever import HelpdeskRetriever

QUERY_TYPES = ["direct", "paraphrase", "spelling", "ambiguous", "out_of_scope"]
QUERY_COLUMNS = [
    "query_id", "query", "query_type", "expected_ids",
    "expected_category", "expect_fallback", "notes",
]


class EvaluationDataError(ValueError):
    pass


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_queries(path: str | Path = TEST_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise EvaluationDataError(f"Query file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in QUERY_COLUMNS if c not in df.columns]
    if missing:
        raise EvaluationDataError(f"Missing query column(s): {', '.join(missing)}")
    if df.empty:
        raise EvaluationDataError("Query file is empty.")

    invalid_types = sorted(set(df["query_type"]) - set(QUERY_TYPES))
    if invalid_types:
        raise EvaluationDataError(f"Invalid query_type value(s): {', '.join(invalid_types)}")

    for column in ["query_id", "query", "query_type"]:
        blank = df[column].astype(str).str.strip() == ""
        if blank.any():
            raise EvaluationDataError(f"Blank '{column}' in row(s) {df.index[blank].tolist()}")

    duplicated = df["query_id"][df["query_id"].duplicated()].tolist()
    if duplicated:
        raise EvaluationDataError(f"Duplicate query_id(s): {', '.join(duplicated)}")

    duplicated_queries = df["query"][
        df["query"].astype(str).str.strip().str.casefold().duplicated()
    ].tolist()
    if duplicated_queries:
        raise EvaluationDataError(f"Duplicate query text: {duplicated_queries}")

    df["expected_id_list"] = df["expected_ids"].apply(
        lambda s: [x.strip() for x in str(s).split(";") if x.strip()]
    )
    df["expect_fallback_bool"] = df["expect_fallback"].apply(_parse_bool)

    for _, row in df.iterrows():
        if row["expect_fallback_bool"] and row["expected_id_list"]:
            raise EvaluationDataError(
                f"{row['query_id']}: out-of-scope queries must not have expected ids."
            )
        if not row["expect_fallback_bool"] and not row["expected_id_list"]:
            raise EvaluationDataError(
                f"{row['query_id']}: supported queries need at least one expected id."
            )
    return df.reset_index(drop=True)


def evaluate_retriever(
    retriever: HelpdeskRetriever,
    queries: pd.DataFrame,
    threshold: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    if threshold is not None:
        retriever.threshold = float(threshold)

    rows = []
    for _, row in queries.iterrows():
        start = time.perf_counter()
        result = retriever.answer(row["query"])
        latency_ms = (time.perf_counter() - start) * 1000.0

        expected = list(row["expected_id_list"])
        expected_category = str(row["expected_category"]).strip()
        is_supported = not row["expect_fallback_bool"]
        top1 = result["top_matches"][0]["id"] if result["top_matches"] else None
        top3 = [m["id"] for m in result["top_matches"][:3]]
        answered = result["status"] == "answered"

        if is_supported:
            correct = answered and top1 in expected
        else:
            correct = not answered

        hit1 = is_supported and top1 in expected
        hit3 = is_supported and any(mid in expected for mid in top3)
        category_correct = (
            is_supported
            and answered
            and bool(expected_category)
            and result["category"] == expected_category
        )

        rows.append(
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "query_type": row["query_type"],
                "expected_ids": ";".join(expected),
                "expected_category": expected_category,
                "expect_fallback": bool(row["expect_fallback_bool"]),
                "status": result["status"],
                "predicted_id": top1,
                "predicted_category": result["category"],
                "score": round(float(result["score"]), 6),
                "threshold": retriever.threshold,
                "top3_ids": ";".join(top3),
                "correct": bool(correct),
                "top1_hit": bool(hit1),
                "top3_hit": bool(hit3),
                "category_correct": bool(category_correct),
                "ambiguous_flag": bool(result["ambiguous"]),
                "latency_ms": round(latency_ms, 3),
            }
        )

    detail = pd.DataFrame(rows)
    supported = detail[~detail["expect_fallback"]]
    unsupported = detail[detail["expect_fallback"]]
    answered_supported = supported[supported["status"] == "answered"]
    category_rows = answered_supported[answered_supported["expected_category"] != ""]

    metrics = {
        "total_queries": int(len(detail)),
        "supported_queries": int(len(supported)),
        "unsupported_queries": int(len(unsupported)),
        "ambiguous_queries": int((detail["query_type"] == "ambiguous").sum()),
        "overall_accuracy": round(float(detail["correct"].mean()), 4),
        "top1_supported_accuracy": round(float(supported["top1_hit"].mean()), 4)
        if len(supported) else 0.0,
        "top3_supported_accuracy": round(float(supported["top3_hit"].mean()), 4)
        if len(supported) else 0.0,
        "category_accuracy": round(float(category_rows["category_correct"].mean()), 4)
        if len(category_rows) else 0.0,
        "category_accuracy_denominator": int(len(category_rows)),
        "supported_answer_rate": round(float((supported["status"] == "answered").mean()), 4)
        if len(supported) else 0.0,
        "supported_correct_answer_rate": round(float(supported["correct"].mean()), 4)
        if len(supported) else 0.0,
        "unsupported_detection_rate": round(float((unsupported["status"] != "answered").mean()), 4)
        if len(unsupported) else 0.0,
        "false_acceptance_rate": round(float((unsupported["status"] == "answered").mean()), 4)
        if len(unsupported) else 0.0,
        "incorrect_rejection_rate": round(float((supported["status"] != "answered").mean()), 4)
        if len(supported) else 0.0,
        "average_response_time_ms": round(float(detail["latency_ms"].mean()), 3),
        "median_response_time_ms": round(float(detail["latency_ms"].median()), 3),
        "p95_response_time_ms": round(float(detail["latency_ms"].quantile(0.95)), 3),
        "threshold": float(retriever.threshold),
        "config_name": retriever.config_name,
        "spell_correct": retriever.spell_correct,
        "decision_counts": {
            "supported_answered": int((supported["status"] == "answered").sum()),
            "supported_rejected": int((supported["status"] != "answered").sum()),
            "unsupported_rejected": int((unsupported["status"] != "answered").sum()),
            "unsupported_accepted": int((unsupported["status"] == "answered").sum()),
        },
        "per_query_type": {
            str(k): {
                "count": int(len(g)),
                "accuracy": round(float(g["correct"].mean()), 4),
            }
            for k, g in detail.groupby("query_type")
        },
        "per_category": {
            str(k): {
                "count": int(len(g)),
                "top1_accuracy": round(float(g["top1_hit"].mean()), 4),
                "answered_accuracy": round(
                    float(
                        g[g["status"] == "answered"]["top1_hit"].mean()
                    ) if (g["status"] == "answered").any() else 0.0,
                    4,
                ),
            }
            for k, g in supported[supported["expected_category"] != ""].groupby(
                "expected_category"
            )
        },
    }
    return detail, metrics


def error_rows(detail: pd.DataFrame) -> pd.DataFrame:
    mask = (~detail["correct"]) | (
        (detail["status"] == "answered")
        & (detail["expected_category"] != "")
        & (~detail["category_correct"])
    )
    return detail[mask].copy()


def calibrate(
    retriever_factory,
    queries: pd.DataFrame,
    configs: dict,
    spell_options: tuple[bool, ...] = (True, False),
    thresholds: tuple[float, ...] = tuple(np.round(np.arange(0.10, 0.60, 0.05), 2)),
) -> pd.DataFrame:
    rows = []
    for config_name in configs:
        for spell_correct in spell_options:
            retriever = retriever_factory(config_name, spell_correct)
            for threshold in thresholds:
                _, metrics = evaluate_retriever(retriever, queries, threshold=float(threshold))
                balanced = (
                    metrics["supported_correct_answer_rate"]
                    + metrics["unsupported_detection_rate"]
                ) / 2
                rows.append(
                    {
                        "config_name": config_name,
                        "spell_correct": spell_correct,
                        "threshold": float(threshold),
                        "overall_accuracy": metrics["overall_accuracy"],
                        "top1_supported_accuracy": metrics["top1_supported_accuracy"],
                        "top3_supported_accuracy": metrics["top3_supported_accuracy"],
                        "unsupported_detection_rate": metrics["unsupported_detection_rate"],
                        "false_acceptance_rate": metrics["false_acceptance_rate"],
                        "incorrect_rejection_rate": metrics["incorrect_rejection_rate"],
                        "balanced_score": round(float(balanced), 4),
                    }
                )
    return pd.DataFrame(rows)


def select_best(calibration_df: pd.DataFrame) -> pd.Series:
    ordered = calibration_df.sort_values(
        by=[
            "balanced_score",
            "overall_accuracy",
            "top1_supported_accuracy",
            "false_acceptance_rate",
            "threshold",
        ],
        ascending=[False, False, False, True, True],
    )
    return ordered.iloc[0]


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
