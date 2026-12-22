from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helpdesk.config import (
    HOLDOUT_PATH,
    KB_PATH,
    METRICS_PATH,
    REPORTS_DIR,
    SELECTED_CONFIG_PATH,
    load_selected_settings,
)
from helpdesk.evaluation import error_rows, evaluate_retriever, load_queries, write_json
from helpdesk.knowledge_base import load_knowledge_base
from helpdesk.retriever import HelpdeskRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(HOLDOUT_PATH))
    args = parser.parse_args()
    dataset_path = Path(args.dataset)
    kb = load_knowledge_base(KB_PATH)
    queries = load_queries(dataset_path)
    settings = load_selected_settings(SELECTED_CONFIG_PATH)

    retriever = HelpdeskRetriever(
        kb,
        config_name=settings["config_name"],
        threshold=float(settings["threshold"]),
        spell_correct=bool(settings["spell_correct"]),
        word_weight=float(settings.get("word_weight", 0.70)),
        word_floor=float(settings.get("word_floor", 0.08)),
        min_gate_hits=int(settings.get("min_gate_hits", 1)),
    )
    detail, metrics = evaluate_retriever(retriever, queries)

    metrics["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics["test_dataset"] = str(dataset_path.relative_to(ROOT))
    metrics["test_dataset_sha256"] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    freeze_path = REPORTS_DIR / "holdout_freeze.json"
    if freeze_path.exists():
        metrics["holdout_freeze"] = json.loads(freeze_path.read_text(encoding="utf-8"))
    metrics["knowledge_base"] = str(KB_PATH.relative_to(ROOT))
    metrics["selected_settings"] = settings
    metrics["metric_definitions"] = {
        "overall_accuracy": "Correct decisions / all queries (supported: answered with top-1 id in expected set; out-of-scope: rejected).",
        "top1_supported_accuracy": "Queries with top-1 id in expected ids / all supported queries, independent of threshold.",
        "top3_supported_accuracy": "Queries with any expected id in top-3 / all supported queries, independent of threshold.",
        "category_accuracy": "Returned category equals expected category / supported queries that were answered and have an expected category.",
        "unsupported_detection_rate": "Out-of-scope queries rejected / all out-of-scope queries.",
        "false_acceptance_rate": "Out-of-scope queries answered / all out-of-scope queries.",
        "incorrect_rejection_rate": "Supported queries rejected / all supported queries.",
        "average_response_time_ms": "Mean retrieval latency over all queries, measured in-process.",
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(REPORTS_DIR / "evaluation_results.csv", index=False)
    errors = error_rows(detail)
    errors.to_csv(REPORTS_DIR / "evaluation_errors.csv", index=False)
    write_json(METRICS_PATH, metrics)

    print(f"Config: {settings['config_name']} | threshold={settings['threshold']} | spell_correct={settings['spell_correct']}")
    print(f"Test queries: {metrics['total_queries']} (supported {metrics['supported_queries']}, unsupported {metrics['unsupported_queries']})")
    for key in [
        "overall_accuracy",
        "top1_supported_accuracy",
        "top3_supported_accuracy",
        "category_accuracy",
        "unsupported_detection_rate",
        "false_acceptance_rate",
        "incorrect_rejection_rate",
        "average_response_time_ms",
    ]:
        print(f"{key}: {metrics[key]}")
    print(f"Errors: {len(errors)}")
    print(f"Wrote {REPORTS_DIR / 'evaluation_results.csv'}")
    print(f"Wrote {REPORTS_DIR / 'evaluation_errors.csv'}")
    print(f"Wrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
