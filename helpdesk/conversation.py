"""Deterministic dialogue routing around the unmodified OVIT retriever."""

import re

from sklearn.metrics.pairwise import cosine_similarity

from .journeys import FOCUSES, JOURNEYS
from .config import FALLBACK_ANSWER
from .retriever import GATE_IGNORED_TOKENS

SOCIAL = {
    r"(?:(?:hi+|hello+|hey+|howdy|namaste|good (?:morning|evening|afternoon))(?: there| assistant| ovit)?|how are you)": "Hello! What would you like to know about OVIT?",
    r"(?:thank you|thanks|thankyou|thx)(?: very much| a lot| so much)?": "You're welcome. You can ask a follow-up here.",
    r"bye(?: bye)?|goodbye|see you(?: later)?|good night": "Goodbye! Good luck with your studies.",
    r"help|help me|please help(?: me)?|can you help(?: me)?|what can you do|what can i ask|how does this work|how can you help(?: me)?": "Ask about admissions, academics, placements, scholarships, exams or campus facilities. Try “How do I apply for a scholarship?” followed by “When is the deadline?” You can also ask for a checklist.",
}
DOMAINS = {
    "Admissions": r"admissions?|admit|diploma|lateral entry|b\.?tech applications?",
    "Academics": r"academics?|attendance|credits?|graduat\w*|degree|electives?",
    "Placements": r"placements?|internships?|recruit\w*|jobs?",
    "Scholarships": r"scholarships?|need.based|financial aid|grants?",
    "Examinations": r"exams?|examinations?|hall tickets?|revaluation|exam results?",
    "Campus facilities": r"campus facilities|hostels?|library|wi-fi|canteen|gym|transport|first week",
}
# Follow-ups are resolved to existing questions, never to authored policy text.
FOLLOW = {
    "apply": {"Admissions": "ADM05", "Scholarships": "SCH02"},
    "deadline": {"Admissions": "ADM02", "Scholarships": "SCH07"},
    "documents": {"Admissions": "ADM03", "Scholarships": "SCH02"},
    "eligibility": {"Placements": "PLC02", "Examinations": "EXM08"},
    "fees": {"Admissions": "ADM07"},
    "timing": {"Admissions": "ADM02", "Placements": "PLC03", "Examinations": "EXM01"},
    "contact": {"Scholarships": "SCH10", "Placements": "PLC10"},
    "results": {"Examinations": "EXM07", "Admissions": "ADM10"},
}
CUES = {
    "deadline": r"deadline|last date|closing date|due date|when is it due",
    "documents": r"documents?|certificates?|paperwork",
    "fees": r"fees?|cost|how much (?:is it|does it cost)",
    "apply": r"apply|application process|sign up",
    "eligibility": r"eligible|eligibility|qualify",
    "timing": r"timings?|hours?|when (?:is it|do they|does it|are they)|when|dates?",
    "contact": r"contact|who do i ask",
    "results": r"results?|merit list",
}
PLAN = r"\b(checklist|step.by.step|roadmap|guide me|my plan|help me prepare|help me apply|i want to (?:apply|prepare|plan|join|get ready)|i need to prepare|plan my|prepare for|journey)\b"
INTRO = re.compile(r"^(?:hi+|hey+|hello+|thanks|thank you|good morning)\b[!, .]+", re.I)


def domains(text):
    return [
        name
        for name, pattern in DOMAINS.items()
        if re.search(r"\b(?:" + pattern + r")\b", text, re.I)
    ]


def cue(text):
    return next(
        (c for c, pattern in CUES.items() if re.search(r"\b(?:" + pattern + r")\b", text, re.I)),
        None,
    )


def split_questions(text):
    text = INTRO.sub("", text.strip()) or text
    text = re.sub(
        r",\s*(?:and\s+)?(?=(?:academics|admissions|placements|exams|scholarships|library|hostel|campus facilities)\b)",
        ";",
        text,
        flags=re.I,
    )
    # Keep compound nouns together unless a second question or topic starts.
    pieces = []
    for sentence in re.split(
        r"[?;!\n]+|\.\s+|,\s*(?=(?:how|what|when|where|who|is|do|can)\b)", text, flags=re.I
    ):
        if not sentence.strip(" .,"):
            continue
        chunks = re.split(r"\s+(?:and|also|plus|&)\s+", sentence, flags=re.I)
        current = chunks[0]
        for tail in chunks[1:]:
            if (
                domains(tail)
                or cue(tail.lower())
                or re.match(
                    r"(?:how|what|when|where|who|is|do|can|are|does|tell|thanks|bye|swimming|wifi|wi-fi)\b",
                    tail,
                    re.I,
                )
            ):
                pieces.append(current.strip(" .,"))
                current = tail
            else:
                current += " and " + tail
        pieces.append(current.strip(" .,"))
    return pieces or [text]


def explain(engine, result):
    matches = result.get("top_matches", [])
    if not matches or matches[0]["score"] == 0:
        return {
            "terms": [],
            "reason": "No candidate passed both the meaningful-word and minimum word-similarity checks.",
        }
    best = matches[0]
    idx = engine.kb.index[engine.kb.id == best["id"]][0]
    processed = engine.preprocessor.preprocess(result["query"])
    terms = sorted((set(processed.split()) & engine.reference_tokens[idx]) - GATE_IGNORED_TOKENS)
    word = cosine_similarity(
        engine.word_vectorizer.transform([processed]), engine.word_matrix[idx]
    )[0, 0]
    reason = "Accepted" if result["status"] == "answered" else "Rejected"
    comparison = "met" if result["status"] == "answered" else "fell below"
    return {
        "terms": terms,
        "candidate": best["question"],
        "reason": f"{reason}. Word similarity {word:.3f} passed the {engine.word_floor:.2f} minimum. The combined score {result['score']:.3f} {comparison} the {engine.threshold:.2f} threshold.",
    }


def previous(messages):
    for msg in reversed(messages):
        if msg["role"] != "assistant":
            continue
        parts = [p for p in msg["parts"] if p["status"] != "social"]
        if parts:
            if len(parts) == 1:
                return parts[0]
            return {
                "options": list(dict.fromkeys(p["category"] for p in parts if p.get("category")))
            }
    return {}


def clarify(request, options=None):
    options = options or list(FOLLOW.get(request, {})) or list(JOURNEYS)
    return dict(
        status="clarify",
        answer="Which topic do you mean? Choose one below or ask a more specific question.",
        request=request,
        options=options,
    )


class Assistant:
    def __init__(self, engine):
        self.engine = engine
        self.rows = engine.kb.set_index("id")

    def restore(self, messages):
        """Upgrade older session records without repeating retrieval or logging."""
        for msg in messages:
            if msg["role"] != "assistant":
                continue
            if "parts" not in msg:
                msg["parts"] = [msg["result"]] if "result" in msg else []
            for part in msg["parts"]:
                if part["status"] == "plan":
                    part.setdefault("focused", False)
                elif "explanation" not in part and "score" in part:
                    part["original"] = part["query"]
                    part["explanation"] = explain(self.engine, part)

    def respond(self, text, messages):
        clauses = split_questions(text) if len(text) <= 1200 else []
        if not clauses or len(clauses) > 8:
            return [
                dict(
                    status="clarify",
                    answer="Please send up to eight short questions at a time, within 1,200 characters. Leave out personal details.",
                )
            ]
        clean = text.strip().lower().strip(" .!?,")
        for pattern, answer in SOCIAL.items():
            if re.fullmatch(pattern, clean):
                return [dict(status="social", answer=answer)]
        parts = []
        context = previous(messages)
        for clause in clauses:
            # In “apply for admissions and scholarships”, carry the shared verb
            # only across clauses in this message, never across independent chats.
            shared = cue(parts[0]["original"].lower()) if parts and " and " in clean else None
            if (
                shared
                and clause.lower() in ("admissions", "scholarships")
                and shared in ("apply", "deadline", "documents")
            ):
                context = {"request": shared}
            item = self.route(clause, context)
            item["original"] = clause
            parts.append(item)
            if item["status"] != "social":
                context = item
        return parts

    def route(self, clause, context):
        lower = clause.lower()
        for pattern, answer in SOCIAL.items():
            if re.fullmatch(pattern, lower):
                return dict(status="social", answer=answer)
        explicit = domains(lower)
        selected = explicit[0] if len(explicit) == 1 else None
        prior = context.get("category")
        category = selected or prior
        request = cue(lower)
        if selected and lower in (
            selected.lower(),
            selected.lower().rstrip("s"),
            "exams",
            "campus facilities",
        ):
            request = context.get("request") or request
        if lower in ("what about this", "what else", "more", "more information"):
            return clarify(None)
        resume = lower in ("next", "what next", "what should i do next", "what's next", "next step")
        if re.search(PLAN, lower) or request == "plan" or resume:
            if not explicit and re.search(
                r"\b(?:passport|visa|loan|hotel|travel abroad|swimming pool)\b", lower
            ):
                return self.retrieve(clause, missing="This goal has no handbook workflow.")
            if not category:
                return clarify("plan")
            pattern, focus = FOCUSES[category]
            focused = bool(re.search(pattern, lower)) or (resume and context.get("focused", False))
            track = focus if focused else JOURNEYS[category]
            return dict(status="plan", category=category, answer=track.goal, focused=focused)
        if lower in (
            "it",
            "that",
            "what about it",
            "tell me more",
            "more details",
            "what about that",
            "how",
            "why",
        ):
            if context.get("matched_question"):
                return dict(
                    status="clarify",
                    answer="Which detail would you like to check?",
                    options=[a["question"] for a in context["alternatives"] if a["score"] > 0]
                    or [context["matched_question"]],
                )
            return clarify(None)
        code = None
        overview = {
            "Admissions": "ADM01",
            "Scholarships": "SCH01",
            "Placements": "PLC02",
            "Examinations": "EXM01",
            "Academics": "ACA01",
            "Campus facilities": "CAM01",
        }
        if (
            selected
            and not request
            and lower in (selected.lower(), selected.lower().rstrip("s"), "exams")
        ):
            code = overview[selected]
        if (
            lower in ("what about fees", "what about the fees", "fees", "how much is it")
            and prior == "Scholarships"
        ):
            return clarify(
                None, [self.rows.at["SCH03", "question"], self.rows.at["SCH05", "question"]]
            )
        if re.fullmatch(r"(?:what (?:are|is) (?:the )?)?admission fees?", lower):
            return clarify(
                None, [self.rows.at["ADM07", "question"], self.rows.at["ADM01", "question"]]
            )
        if lower in ("how much", "what is the amount", "how much is it worth"):
            if context.get("matched_question_id") == "SCH03":
                code = "SCH03"
            elif prior == "Admissions":
                code = "ADM07"
            elif prior == "Scholarships":
                return clarify(
                    None, [self.rows.at["SCH03", "question"], self.rows.at["SCH05", "question"]]
                )
            else:
                return clarify("fees")
        # Limit topic expansion to short, elliptical requests. Never reuse a previous
        # policy as an answer to an unrelated complete question.
        residue = re.sub(
            r"\b(am|what|which|about|the|a|an|and|are|is|it|its|they|them|their|there|that|i|my|do|does|can|how|much|when|where|for|to|need|required|please|online|open|start|begin|available|will|be|who|should|whom|what's|any|of|this|on|those|these|cost|what’s)\b",
            " ",
            lower,
        )
        if request:
            residue = re.sub(r"\b(?:" + CUES[request] + r")\b", " ", residue)
            for pattern in DOMAINS.values():
                residue = re.sub(r"\b(?:" + pattern + r")\b", " ", residue)
        if (
            not code
            and request
            and not residue.strip()
            and (
                not explicit or context.get("request") or lower in ("results", "fees", "documents")
            )
        ):
            if not category:
                options = [name for name in context.get("options", []) if name in FOLLOW[request]]
                return clarify(request, options)
            code = FOLLOW[request].get(category)
            if request == "timing" and prior == "Scholarships":
                code = "SCH07"
            if request == "timing" and context.get("matched_question_id") in ("CAM02", "CAM10"):
                code = "CAM10"
            if not code and request == "fees" and prior == "Campus facilities":
                query = context.get("matched_question", "") + " " + clause
                return self.retrieve(query, missing="The previous entry does not give a price.")
            if not code:
                return clarify(request)
        if lower == "scholarship application deadline":
            code = "SCH07"
        if (
            lower in ("what about scholarships", "what about placements", "what about admissions")
            and selected
        ):
            code = overview[selected]
        if lower in ("attendance", "minimum attendance", "attendance requirement"):
            code = "ACA02"
        if lower in ("results", "exam results") and prior == "Examinations":
            code = "EXM07"
        query = self.rows.at[code, "question"] if code else clause
        missing = None
        if re.search(
            r"\b(?:hostel|bus|library|gym|transport|tuition|canteen)\b", lower
        ) and re.search(r"\b(?:fees?|price|cost|charges?)\b", lower):
            missing = "The handbook does not state this price."
        if re.search(r"\bhotels?\b", lower):
            missing = "Hotel information is outside the campus handbook."
        return self.retrieve(query, missing)

    def retrieve(self, query, missing=None):
        result = self.engine.answer(query)
        result["explanation"] = explain(self.engine, result)
        if missing and result["status"] == "answered":
            result["explanation"]["reason"] += (
                " The conversation layer withheld the answer. " + missing
            )
            result.update(
                status="fallback",
                answer=FALLBACK_ANSWER,
                matched_question_id=None,
                matched_question=None,
                category=None,
                suggestions=[],
                alternatives=[],
            )
        return result
