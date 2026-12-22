"""Lightweight, conservative NLP preprocessing for student questions."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from rapidfuzz import fuzz, process

ABBREVIATIONS = {
    r"\bb\s*\.?\s*tech\b": " btech ",
    r"\bm\s*\.?\s*tech\b": " mtech ",
    r"\bph\s*\.?\s*d\b": " phd ",
    r"\b10\s*\+\s*2\b": " 10+2 ",
    r"\bcgpa\b": " cgpa ",
}

PHRASES = {
    "get a seat": "admission",
    "get seat": "admission",
    "passing score": "pass marks",
    "passing marks": "pass marks",
    "last date": "deadline",
    "due date": "deadline",
    "answer script": "answer sheet",
    "financial aid": "scholarship",
    "financial help": "scholarship",
    "undergraduate engineering": "btech",
    "eating options": "canteen",
    "eating option": "canteen",
    "accommodation options": "hostel",
    "accommodation option": "hostel",
    "steps to": "process to",
}

SYNONYMS = {
    "admissions": "admission",
    "academics": "academic",
    "placements": "placement",
    "scholarships": "scholarship",
    "examinations": "exam",
    "examination": "exam",
    "exams": "exam",
    "exam": "exam",
    "fees": "fee",
    "courses": "course",
    "hostels": "hostel",
    "libraries": "library",
    "labs": "lab",
    "laboratories": "lab",
    "laboratory": "lab",
    "companies": "company",
    "recruiters": "recruiter",
    "internships": "internship",
    "documents": "document",
    "marksheets": "marksheet",
    "mark": "marks",
    "form": "form",
    "forms": "form",
    "classes": "class",
    "lectures": "lecture",
    "buses": "bus",
    "sports": "sport",
    "facilities": "facility",
    "timings": "timing",
    "deadlines": "deadline",
    "results": "result",
    "backlogs": "backlog",
    "credits": "credit",
    "branches": "branch",
    "programmes": "programme",
    "programs": "programme",
    "undergraduate": "ug",
    "seat": "admission",
    "seats": "admission",
    "joining": "admission",
    "join": "admission",
    "steps": "process",
    "procedure": "process",
    "procedures": "process",
    "certificate": "document",
    "certificates": "document",
    "paperwork": "document",
    "firms": "company",
    "firm": "company",
    "hire": "recruit",
    "hires": "recruit",
    "hiring": "recruit",
    "recruitment": "recruit",
    "financial": "scholarship",
    "accommodation": "hostel",
    "eating": "canteen",
    "food": "canteen",
    "passing": "pass",
    "clearing": "pass",
    "clear": "pass",
    "needed": "require",
    "need": "require",
    "needs": "require",
    "required": "require",
    "requirement": "require",
    "requirements": "require",
    "compulsory": "minimum",
    "offers": "offer",
    "offered": "offer",
    "provides": "offer",
    "provided": "offer",
    "provide": "offer",
    "happen": "conduct",
    "happens": "conduct",
    "held": "conduct",
    "scheduled": "conduct",
    "schedule": "conduct",
    "conducted": "conduct",
    "apply": "apply",
    "applying": "apply",
    "applied": "apply",
    "application": "apply",
    "applications": "apply",
    "students": "student",
    "books": "book",
    "answer": "answer",
    "script": "sheet",
}

STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "about", "as", "and", "or", "but", "if", "then", "than", "that",
    "this", "these", "those", "i", "me", "my", "we", "our", "us", "you",
    "your", "it", "its", "be", "been", "being", "am", "is", "are", "was",
    "were", "do", "does", "did", "have", "has", "had", "will", "would",
    "could", "should", "shall", "may", "might", "must", "please", "tell",
    "give", "want", "like", "help", "there", "here", "any", "some", "get",
    "got", "also", "so", "very", "just", "into", "over", "under", "per",
    "what", "who", "whom", "whose", "why", "how", "can",
}

NEGATION_WORDS = {
    "not", "no", "never", "without", "except", "nor", "cannot", "cant",
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "wont",
}

PROTECTED_WORDS = NEGATION_WORDS | {
    "when", "where", "which", "much", "many", "long", "far", "before",
    "after", "during", "fail", "failed", "pass", "passed", "minimum",
    "maximum", "second", "third", "first", "final", "last", "both", "each",
    "every", "all", "only",
}

DOMAIN_TERMS = {
    "admission", "academic", "placement", "scholarship", "exam", "campus",
    "hostel", "library", "canteen", "sport", "gym", "transport", "wifi",
    "facility", "fee", "btech", "mtech", "phd", "cgpa", "attendance",
    "backlog", "semester", "credit", "elective", "internship", "recruiter",
    "company", "salary", "package", "stipend", "revaluation", "supplementary",
    "hall", "ticket", "marksheet", "merit", "income", "eligibility", "document",
    "counselling", "quota", "lateral", "transfer", "branch", "programme",
    "lab", "bus", "medical", "doctor", "nurse", "ambulance", "timing",
}

WORD_RE = re.compile(r"[a-z0-9]+(?:\+[a-z0-9]+)?")


class TextPreprocessor:
    """Normalizes text and optionally repairs small out-of-vocabulary typos."""

    def __init__(self, vocabulary: Iterable[str] | None = None, spell_correct: bool = True):
        self.vocabulary = tuple(sorted({w for w in (vocabulary or ()) if w}))
        self.spell_correct = spell_correct

    def normalize(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKC", text).lower()
        text = text.replace("&", " and ")
        for pattern, replacement in ABBREVIATIONS.items():
            text = re.sub(pattern, replacement, text)
        for phrase, replacement in PHRASES.items():
            text = text.replace(phrase, replacement)
        text = text.replace("'", "").replace("\u2019", "")
        text = re.sub(r"[^a-z0-9+\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text: str) -> list[str]:
        return WORD_RE.findall(self.normalize(text))

    def basic_tokens(self, text: str) -> list[str]:
        tokens = []
        for token in self.tokenize(text):
            token = SYNONYMS.get(token, token)
            if token in STOPWORDS and token not in PROTECTED_WORDS:
                continue
            if token:
                tokens.append(token)
        return tokens

    def _correct(self, token: str) -> str:
        if (
            not self.spell_correct
            or not self.vocabulary
            or len(token) < 4
            or token.isdigit()
            or token in PROTECTED_WORDS
            or token in self.vocabulary
        ):
            return token
        match = process.extractOne(
            token, self.vocabulary, scorer=fuzz.ratio, score_cutoff=84
        )
        if match and abs(len(match[0]) - len(token)) <= max(2, len(token) // 3):
            return match[0]
        return token

    def preprocess(self, text: str) -> str:
        return " ".join(self._correct(t) for t in self.basic_tokens(text))

    def tokens(self, text: str) -> list[str]:
        return self.preprocess(text).split()


def build_vocabulary(texts: Iterable[str]) -> set[str]:
    builder = TextPreprocessor(spell_correct=False)
    vocab: set[str] = set(DOMAIN_TERMS)
    for text in texts:
        vocab.update(builder.basic_tokens(text))
    return vocab
