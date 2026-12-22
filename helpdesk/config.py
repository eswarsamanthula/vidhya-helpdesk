"""Project paths and shared constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

KB_PATH = DATA_DIR / "knowledge_base.csv"
CALIBRATION_PATH = DATA_DIR / "calibration_queries.csv"
TEST_PATH = DATA_DIR / "test_queries.csv"
HOLDOUT_PATH = DATA_DIR / "holdout_queries.csv"
SELECTED_CONFIG_PATH = REPORTS_DIR / "selected_config.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"

CATEGORIES = [
    "Admissions",
    "Academics",
    "Placements",
    "Scholarships",
    "Examinations",
    "Campus facilities",
]

MIN_KB_SIZE = 50
QUESTIONS_PER_CATEGORY = 10

DEFAULT_THRESHOLD = 0.30
DEFAULT_CONFIG = "word_char_union"
MIN_SUGGESTION_SCORE = 0.10
AMBIGUITY_MARGIN = 0.05

FALLBACK_ANSWER = (
    "I could not find a reliable answer to that question in the college "
    "knowledge base. Please rephrase it using words such as admission, "
    "examination, placement, scholarship or hostel, or contact the helpdesk "
    "at helpdesk@ovit.example."
)

EMPTY_INPUT_ANSWER = "Please type a question about college services so that I can help you."

DISCLAIMER = (
    "OVIT is a fictional college created for this assignment. All policies, "
    "fees and statistics in the knowledge base are illustrative and must not "
    "be treated as verified institutional facts."
)


def load_selected_settings(path: Path | None = None) -> dict:
    """Return the calibrated configuration, or safe defaults if absent."""
    import json

    path = Path(path) if path else SELECTED_CONFIG_PATH
    settings = {
        "config_name": DEFAULT_CONFIG,
        "threshold": DEFAULT_THRESHOLD,
        "spell_correct": True,
        "word_weight": 0.70,
        "word_floor": 0.08,
        "min_gate_hits": 1,
    }
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return settings
        settings.update({k: stored[k] for k in settings if k in stored})
    return settings
