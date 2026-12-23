"""Append-only local events. No chat, session identifier or identity in votes."""

from collections import Counter
import json
from pathlib import Path
import re
import threading

_LOCK = threading.Lock()
DEFAULT_LOG = Path(__file__).resolve().parents[1] / ".local" / "assistant.jsonl"


def clean_question(question):
    # Discard entire messages with contact details or self-identification.
    if re.search(
        r"@|https?://|www\.|\d{5}|(?:\d[ .()+-]*){7}|\b(?:my name|my id|my roll|i am|i'm|my email|my address|call me|password)\b",
        question,
        re.I,
    ):
        return "[private question]"
    return " ".join(question.split())[:240]


def topic(question):
    if question == "[private question]":
        return "Private question"
    words = re.findall(r"[a-z]{3,}", question.lower())
    noise = set(
        "what when which where how who why there the does are can would have has any about tell please campus ovit college available offer offers student students for from and with that this get you your our provide".split()
    )
    tokens = [w for w in words if w not in noise]
    return " ".join(tokens[:3]) or "Other"


class SessionEvents:
    """Per-visitor counts for hosted use. Do not retain the original query."""

    def __init__(self):
        self.gaps = Counter()
        self.votes = Counter()

    def gap(self, question):
        self.gaps[topic(clean_question(question))] += 1

    def vote(self, helpful):
        self.votes[bool(helpful)] += 1

    def counts(self):
        return self.gaps.copy(), self.votes.copy()


class Events:
    def __init__(self, path=DEFAULT_LOG):
        self.path = Path(path)

    def _append(self, row):
        with _LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf8") as file:
                file.write(json.dumps(row) + "\n")

    def gap(self, question):
        safe = clean_question(question)
        self._append({"gap": safe, "topic": topic(safe)})

    def vote(self, helpful):
        self._append({"helpful": bool(helpful)})

    def counts(self):
        gaps, votes = Counter(), Counter()
        with _LOCK:
            if self.path.exists():
                with self.path.open(encoding="utf8", errors="replace") as file:
                    for line in file:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(row, dict):
                            if isinstance(row.get("topic"), str):
                                gaps[row["topic"]] += 1
                            elif isinstance(row.get("helpful"), bool):
                                votes[row["helpful"]] += 1
        return gaps, votes


def search(kb, text):
    words = text.casefold().split()
    fields = (
        kb[["question", "answer", "aliases", "category", "id"]]
        .fillna("")
        .agg(" ".join, axis=1)
        .str.casefold()
    )
    for word in words:
        kb = kb.loc[fields.loc[kb.index].str.contains(word, regex=False)]
    return kb


def export_chat(messages, plans=None):
    lines = ["OVIT • Fictional college • Illustrative policies only", ""]
    for msg in messages:
        if msg["role"] == "user":
            lines.append("Student — " + msg["content"])
        else:
            for part in msg["parts"]:
                lines.append("OVIT — " + part["answer"])
                if part["status"] == "plan" and plans:
                    for step in plans(part):
                        mark = "x" if step["done"] else " "
                        lines.append(f"[{mark}] {step['action']} · {step['id']} · {step['answer']}")
                if part.get("matched_question"):
                    lines.append(
                        f"{part['category']} · {part['matched_question']} · Similarity {part['score']:.3f}"
                    )
        lines.append("")
    return "\n".join(lines)
