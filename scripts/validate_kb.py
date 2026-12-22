from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from helpdesk.config import KB_PATH, CATEGORIES
from helpdesk.knowledge_base import load_knowledge_base, category_summary


def main() -> None:
    df = load_knowledge_base(KB_PATH)
    summary = category_summary(df)
    print(f"Knowledge base: {KB_PATH}")
    print(f"Rows: {len(df)} | Categories: {df['category'].nunique()}")
    print(summary.to_string(index=False))
    assert len(df) >= 50
    assert set(df["category"]) == set(CATEGORIES)
    assert df["id"].is_unique
    print("Validation: PASSED")


if __name__ == "__main__":
    main()
