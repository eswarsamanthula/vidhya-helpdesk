"""Knowledge-base loading and dataset validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CATEGORIES, KB_PATH, MIN_KB_SIZE, QUESTIONS_PER_CATEGORY

REQUIRED_COLUMNS = ["id", "question", "answer", "category"]


class KnowledgeBaseError(ValueError):
    pass


def validate_knowledge_base(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        return [f"Missing required column(s): {', '.join(missing_columns)}"]

    if df.empty:
        return ["Knowledge base is empty."]

    for column in REQUIRED_COLUMNS:
        blank = df[column].isna() | (df[column].astype(str).str.strip() == "")
        if blank.any():
            ids = df.loc[blank, "id"].astype(str).tolist()
            errors.append(f"Missing or blank '{column}' for id(s): {', '.join(ids)}")

    if len(df) < MIN_KB_SIZE:
        errors.append(f"Knowledge base has {len(df)} rows; at least {MIN_KB_SIZE} required.")

    ids = df["id"].astype(str).str.strip()
    duplicated_ids = ids[ids.duplicated()].unique().tolist()
    if duplicated_ids:
        errors.append(f"Duplicate id(s): {', '.join(duplicated_ids)}")

    questions = df["question"].astype(str).str.strip().str.casefold()
    duplicated_questions = df.loc[questions.duplicated(), "id"].astype(str).tolist()
    if duplicated_questions:
        errors.append(f"Duplicate question text for id(s): {', '.join(duplicated_questions)}")

    invalid_categories = sorted(set(df["category"]) - set(CATEGORIES))
    if invalid_categories:
        errors.append(f"Invalid category value(s): {', '.join(map(str, invalid_categories))}")

    counts = df["category"].value_counts()
    missing_categories = [c for c in CATEGORIES if counts.get(c, 0) == 0]
    if missing_categories:
        errors.append(f"Category(ies) with no rows: {', '.join(missing_categories)}")

    for category in CATEGORIES:
        n = int(counts.get(category, 0))
        if 0 < n < QUESTIONS_PER_CATEGORY:
            errors.append(
                f"Category '{category}' has {n} questions; {QUESTIONS_PER_CATEGORY} expected."
            )

    return errors


def load_knowledge_base(path: str | Path = KB_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise KnowledgeBaseError(f"Knowledge base not found: {path}")

    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise KnowledgeBaseError(f"Could not read knowledge base: {exc}") from exc

    df.columns = [str(c).strip().lower() for c in df.columns]
    for optional in ("source", "aliases"):
        if optional in df.columns:
            df[optional] = df[optional].astype(str).str.strip()
        else:
            df[optional] = ""

    errors = validate_knowledge_base(df)
    if errors:
        raise KnowledgeBaseError("Invalid knowledge base:\n- " + "\n- ".join(errors))

    df = df.copy()
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].astype(str).str.strip()
    return df.reset_index(drop=True)


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    return pd.DataFrame(
        {"Category": counts.index, "Questions": counts.values}
    )
