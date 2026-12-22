from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helpdesk.config import CALIBRATION_PATH, KB_PATH, REPORTS_DIR, SELECTED_CONFIG_PATH
from helpdesk.evaluation import evaluate_retriever, load_queries, select_best, write_json
from helpdesk.knowledge_base import load_knowledge_base
from helpdesk.retriever import CONFIGS, HelpdeskRetriever

THRESHOLDS = (0.20, 0.25, 0.30, 0.35, 0.40)
HYBRID_WEIGHTS = (0.0, 0.2, 0.3, 0.4)
HYBRID_FLOORS = (0.08, 0.12)
HYBRID_GATES = (1,)


def main() -> None:
    kb = load_knowledge_base(KB_PATH)
    queries = load_queries(CALIBRATION_PATH)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def factory(config_name: str, spell_correct: bool, **kwargs) -> HelpdeskRetriever:
        return HelpdeskRetriever(
            kb, config_name=config_name, threshold=0.30,
            spell_correct=spell_correct, **kwargs
        )

    rows = []
    for config_name in CONFIGS:
        for spell_correct in (True, False):
            if config_name == "hybrid_gated":
                variants = (
                    {"word_weight": ww, "word_floor": wf, "min_gate_hits": mh}
                    for ww in HYBRID_WEIGHTS
                    for wf in HYBRID_FLOORS
                    for mh in HYBRID_GATES
                )
            else:
                variants = ({},)
            for kwargs in variants:
                retriever = factory(config_name, spell_correct, **kwargs)
                for threshold in THRESHOLDS:
                    _, metrics = evaluate_retriever(retriever, queries, threshold=threshold)
                    balanced = (
                        metrics["supported_correct_answer_rate"]
                        + metrics["unsupported_detection_rate"]
                    ) / 2
                    rows.append({
                        "config_name": config_name,
                        "spell_correct": spell_correct,
                        "threshold": threshold,
                        "word_weight": kwargs.get("word_weight", ""),
                        "word_floor": kwargs.get("word_floor", ""),
                        "min_gate_hits": kwargs.get("min_gate_hits", ""),
                        "overall_accuracy": metrics["overall_accuracy"],
                        "top1_supported_accuracy": metrics["top1_supported_accuracy"],
                        "top3_supported_accuracy": metrics["top3_supported_accuracy"],
                        "unsupported_detection_rate": metrics["unsupported_detection_rate"],
                        "false_acceptance_rate": metrics["false_acceptance_rate"],
                        "incorrect_rejection_rate": metrics["incorrect_rejection_rate"],
                        "balanced_score": round(float(balanced), 4),
                    })
    calibration_df = pd.DataFrame(rows)
    comparison_path = REPORTS_DIR / "config_comparison.csv"
    calibration_df.to_csv(comparison_path, index=False)

    best = select_best(calibration_df)
    kwargs = {}
    for key in ("word_weight", "word_floor", "min_gate_hits"):
        value = best.get(key, "")
        if str(value).strip() != "":
            kwargs[key] = int(value) if key == "min_gate_hits" else float(value)
    retriever = factory(str(best["config_name"]), bool(best["spell_correct"]), **kwargs)
    _, best_metrics = evaluate_retriever(
        retriever, queries, threshold=float(best["threshold"])
    )

    payload = {
        "config_name": str(best["config_name"]),
        "threshold": float(best["threshold"]),
        "spell_correct": bool(best["spell_correct"]),
        **kwargs,
        "selection_method": (
            "Maximise balanced score = mean(supported_correct_answer_rate, "
            "unsupported_detection_rate), tie-break by overall accuracy, "
            "top-1 accuracy, lower false acceptance, then lower threshold."
        ),
        "calibration_dataset": str(CALIBRATION_PATH.relative_to(ROOT)),
        "calibration_query_count": int(len(queries)),
        "calibration_metrics": best_metrics,
    }
    write_json(SELECTED_CONFIG_PATH, payload)

    print(f"Calibration queries: {len(queries)}")
    print(f"Combinations evaluated: {len(calibration_df)}")
    print(calibration_df.sort_values("balanced_score", ascending=False).head(10).to_string(index=False))
    print(f"\nSelected: {best['config_name']} | spell_correct={best['spell_correct']} | threshold={best['threshold']} | {kwargs}")
    print(f"Balanced score: {best['balanced_score']}")
    print(f"Wrote {comparison_path}")
    print(f"Wrote {SELECTED_CONFIG_PATH}")


if __name__ == "__main__":
    main()
