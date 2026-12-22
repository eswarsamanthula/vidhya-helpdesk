"""TF-IDF retrieval with cosine similarity, thresholding and fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from .config import (
    AMBIGUITY_MARGIN,
    DEFAULT_CONFIG,
    DEFAULT_THRESHOLD,
    EMPTY_INPUT_ANSWER,
    FALLBACK_ANSWER,
    MIN_SUGGESTION_SCORE,
)
from .preprocessing import TextPreprocessor, build_vocabulary

CONFIGS = {
    "word_tfidf": {
        "kind": "word",
        "word_ngrams": (1, 2),
        "char_ngrams": None,
    },
    "char_tfidf": {
        "kind": "char",
        "word_ngrams": None,
        "char_ngrams": (3, 5),
    },
    "hybrid_gated": {
        "kind": "hybrid",
        "word_ngrams": (1, 2),
        "char_ngrams": (3, 5),
    },
    "word_char_union": {
        "kind": "union",
        "word_ngrams": (1, 2),
        "char_ngrams": (3, 5),
    },
}

GATE_IGNORED_TOKENS = {
    "apply",
    "book",
    "college",
    "download",
    "give",
    "help",
    "need",
    "offer",
    "ovit",
    "process",
    "provide",
    "request",
    "require",
    "student",
    "ticket",
    "want",
}


@dataclass(frozen=True)
class Match:
    id: str
    question: str
    answer: str
    category: str
    score: float

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "category": self.category,
            "score": float(self.score),
        }


class HelpdeskRetriever:
    def __init__(
        self,
        knowledge_base: pd.DataFrame,
        config_name: str = DEFAULT_CONFIG,
        threshold: float = DEFAULT_THRESHOLD,
        spell_correct: bool = True,
        word_weight: float = 0.70,
        word_floor: float = 0.08,
        min_gate_hits: int = 1,
    ):
        if config_name not in CONFIGS:
            raise ValueError(f"Unknown retrieval config: {config_name}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0 and 1.")
        if not 0.0 <= word_weight <= 1.0:
            raise ValueError("word_weight must be between 0 and 1.")
        if not 0.0 <= word_floor <= 1.0:
            raise ValueError("word_floor must be between 0 and 1.")
        if min_gate_hits < 1:
            raise ValueError("min_gate_hits must be at least 1.")

        self.kb = knowledge_base.reset_index(drop=True).copy()
        self.config_name = config_name
        self.config = CONFIGS[config_name]
        self.threshold = float(threshold)
        self.spell_correct = spell_correct
        self.word_weight = float(word_weight)
        self.word_floor = float(word_floor)
        self.min_gate_hits = int(min_gate_hits)
        reference_texts = [
            f"{q} {a}".strip()
            for q, a in zip(self.kb["question"], self.kb.get("aliases", ""))
        ]
        self.preprocessor = TextPreprocessor(
            vocabulary=build_vocabulary(reference_texts),
            spell_correct=spell_correct,
        )
        self.corpus = [self.preprocessor.preprocess(text) for text in reference_texts]
        self.reference_tokens = [set(text.split()) for text in self.corpus]
        if self.config["kind"] == "hybrid":
            self.word_vectorizer = self._word_vectorizer()
            self.char_vectorizer = self._char_vectorizer()
            self.word_matrix = self.word_vectorizer.fit_transform(self.corpus)
            self.char_matrix = self.char_vectorizer.fit_transform(self.corpus)
            self.vectorizer = None
            self.matrix = None
        else:
            self.word_vectorizer = None
            self.char_vectorizer = None
            self.word_matrix = None
            self.char_matrix = None
            self.vectorizer = self._make_vectorizer()
            self.matrix = self.vectorizer.fit_transform(self.corpus)

    def _word_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=self.config["word_ngrams"],
            sublinear_tf=True,
            min_df=1,
            norm="l2",
            lowercase=False,
        )

    def _char_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.config["char_ngrams"],
            sublinear_tf=True,
            min_df=1,
            norm="l2",
            lowercase=False,
        )

    def _make_vectorizer(self):
        kind = self.config["kind"]
        if kind == "word":
            return self._word_vectorizer()
        if kind == "char":
            return self._char_vectorizer()
        return FeatureUnion(
            [
                ("word", self._word_vectorizer()),
                ("char", self._char_vectorizer()),
            ],
            transformer_weights={"word": 1.0, "char": 0.6},
        )

    def rank(self, query: str, top_k: int = 3) -> list[Match]:
        if not isinstance(query, str) or not query.strip():
            return []
        processed = self.preprocessor.preprocess(query)
        if not processed:
            return []
        if self.config["kind"] == "hybrid":
            query_tokens = set(processed.split())
            word_vector = self.word_vectorizer.transform([processed])
            char_vector = self.char_vectorizer.transform([processed])
            word_scores = cosine_similarity(word_vector, self.word_matrix).ravel()
            char_scores = cosine_similarity(char_vector, self.char_matrix).ravel()
            scores = self.word_weight * word_scores + (1.0 - self.word_weight) * char_scores
            for idx, reference_tokens in enumerate(self.reference_tokens):
                gate_hits = len(
                    (query_tokens & reference_tokens) - GATE_IGNORED_TOKENS
                )
                if gate_hits < self.min_gate_hits or word_scores[idx] < self.word_floor:
                    scores[idx] = 0.0
        else:
            query_vector = self.vectorizer.transform([processed])
            scores = cosine_similarity(query_vector, self.matrix).ravel()
        top_k = max(1, min(top_k, len(scores)))
        order = np.argsort(-scores)[:top_k]
        matches = []
        for idx in order:
            row = self.kb.iloc[int(idx)]
            matches.append(
                Match(
                    id=str(row["id"]),
                    question=str(row["question"]),
                    answer=str(row["answer"]),
                    category=str(row["category"]),
                    score=float(scores[int(idx)]),
                )
            )
        return matches

    def answer(self, query: str, top_k: int = 3) -> dict:
        if not isinstance(query, str) or not query.strip():
            return {
                "status": "empty",
                "query": query if isinstance(query, str) else "",
                "answer": EMPTY_INPUT_ANSWER,
                "matched_question_id": None,
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "similarity_score": 0.0,
                "top_matches": [],
                "alternatives": [],
                "ambiguous": False,
                "threshold": self.threshold,
            }

        matches = self.rank(query, top_k=max(3, top_k))
        if not matches:
            return {
                "status": "fallback",
                "query": query,
                "answer": FALLBACK_ANSWER,
                "matched_question_id": None,
                "matched_question": None,
                "category": None,
                "score": 0.0,
                "similarity_score": 0.0,
                "top_matches": [],
                "alternatives": [],
                "ambiguous": False,
                "threshold": self.threshold,
            }

        best = matches[0]
        answered = best.score >= self.threshold
        suggestions = [m.as_dict() for m in matches if m.score >= MIN_SUGGESTION_SCORE]
        ambiguous = False
        if answered and len(matches) > 1:
            second = matches[1]
            ambiguous = (
                second.score >= self.threshold
                and (best.score - second.score) < AMBIGUITY_MARGIN
                and second.id != best.id
            )

        return {
            "status": "answered" if answered else "fallback",
            "query": query,
            "answer": best.answer if answered else FALLBACK_ANSWER,
            "matched_question_id": best.id if answered else None,
            "matched_question": best.question if answered else None,
            "category": best.category if answered else None,
            "score": best.score,
            "similarity_score": best.score,
            "top_matches": [m.as_dict() for m in matches[:3]],
            "alternatives": [
                m.as_dict() for m in (matches[1:3] if answered else matches[:3])
            ],
            "suggestions": suggestions,
            "ambiguous": ambiguous,
            "threshold": self.threshold,
        }

