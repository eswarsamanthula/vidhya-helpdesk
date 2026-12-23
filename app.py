from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from helpdesk.config import (
    DISCLAIMER,
    METRICS_PATH,
    REPORTS_DIR,
    SELECTED_CONFIG_PATH,
    load_selected_settings,
)
from helpdesk.knowledge_base import category_summary, load_knowledge_base
from helpdesk.retriever import HelpdeskRetriever
from helpdesk.interface import campus, dashboard
from helpdesk.conversation import Assistant
from helpdesk.journeys import JOURNEYS, checklist
from helpdesk.local_events import Events, SessionEvents, export_chat, search
from helpdesk.student_ui import actions, analytics, plan, reasoning

st.set_page_config(
    page_title="OVIT College Helpdesk Assistant",
    page_icon=":material/local_library:",
    layout="wide",
    initial_sidebar_state="auto",
)

st.html(ROOT / "helpdesk" / "desk.css")

EXAMPLES = {
    "Admissions": "What is the admission process for the B.Tech programme?",
    "Academics": "What is the minimum attendance requirement?",
    "Placements": "Which companies recruit students from OVIT?",
    "Scholarships": "What scholarships are available at OVIT?",
    "Examinations": "When are the semester examinations conducted?",
    "Campus facilities": "What hostel facilities are available on campus?",
}


@st.cache_resource(show_spinner=False)
def load_resources():
    kb = load_knowledge_base()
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
    return kb, retriever, settings


try:
    kb, retriever, settings = load_resources()
except Exception as exc:
    st.error(f"The knowledge base could not be loaded: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None


event_file = os.getenv("OVIT_EVENT_FILE")
if event_file:
    events = Events(event_file)
    activity_label = "Local activity"
    activity_notice = "Unsupported questions are logged locally."
else:
    if "session_events" not in st.session_state:
        st.session_state.session_events = SessionEvents()
    events = st.session_state.session_events
    activity_label = "Session activity"
    activity_notice = "Activity counts are private to this session."
assistant = Assistant(retriever)
assistant.restore(st.session_state.messages)


def ask(question: str) -> None:
    question = (question or "").strip()
    if not question:
        return
    parts = assistant.respond(question, st.session_state.messages)
    for part in parts:
        if part["status"] == "fallback":
            try:
                events.gap(part["original"])
            except OSError:
                st.toast("The local knowledge gap log is unavailable.")
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "parts": parts})


query_param = st.query_params.get("q")
if isinstance(query_param, list):
    query_param = query_param[0] if query_param else None
if query_param and query_param != st.session_state.get("_last_query_param"):
    st.session_state._last_query_param = query_param
    st.session_state.pending = query_param

if st.session_state.pending:
    pending = st.session_state.pending
    st.session_state.pending = None
    with st.spinner("Checking the OVIT handbook…"):
        ask(pending)


def render_assistant(result: dict, message_index: int, position: int) -> None:
    key = f"{state.thread}-{message_index}-{position}"
    status = result["status"]
    if status in ("social", "clarify", "plan"):
        st.write(result["answer"])
        for number, option in enumerate(result.get("options", [])):
            st.button(option, key=f"option-{key}-{number}", on_click=submit, args=(option,))
        if status == "plan":
            plan(kb, result["category"], key, result.get("focused", False))
        return
    if status == "answered":
        st.markdown(result["answer"])
        st.markdown(
            f"<span class='chip'>{result['category']}</span>"
            f"<span class='chip score'>Cosine similarity: {result['score']:.3f}</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Handbook question · {result['matched_question']}")
        if result.get("ambiguous"):
            st.info(
                "More than one topic matches this question. The closest answer is shown; "
                "review the related questions below to confirm the intended topic."
            )
    elif status == "fallback":
        st.warning(result["answer"])
        if result.get("suggestions"):
            st.markdown("**Possibly related questions**")
    else:
        st.info(result["answer"])

    actions(result, key, events)
    reasoning(result)
    alternatives = result.get("alternatives") or []
    if alternatives and any(a["score"] > 0 for a in alternatives):
        with st.expander("Related questions", expanded=False):
            for alt in alternatives:
                cols = st.columns([0.82, 0.18], vertical_alignment="center")
                with cols[0]:
                    st.markdown(f"**{alt['question']}**")
                    st.caption(f"{alt['category']} · cosine similarity {alt['score']:.3f}")
                with cols[1]:
                    st.button(
                        "Ask",
                        key=f"rel-{key}-{alt['id']}",
                        on_click=submit,
                        args=(alt["question"],),
                    )


state = st.session_state
pages = ["Chat", "Knowledge base", "Evaluation"]
state.setdefault("archives", {})
state.setdefault("topic", "All")
state.setdefault("thread", 0)
state.setdefault("serial", 0)


def navigate(page, topic=None):
    state.page = page
    if topic is not None:
        state.topic = topic


def switch(thread=None, clear=False):
    if clear:
        state.archives.pop(state.thread, None)
        state.progress = {
            k: v for k, v in state.get("progress", {}).items() if k[0] != state.thread
        }
    elif state.messages:
        state.archives[state.thread] = state.messages
    if thread is None:
        state.serial += 1
        thread = state.serial
    state.thread = thread
    state.messages = state.archives.pop(thread, [])
    navigate("Chat", "All")


def submit(question=None):
    state.pending = question or state.get("composer")
    state.topic = "All"
    navigate("Chat")


def exported_plan(part):
    category = part["category"]
    completed = state.get("progress", {}).get((state.thread, category), set())
    return checklist(kb, category, completed, part.get("focused", False))


def clear_history():
    state.archives.clear()
    state.progress = {}
    switch(clear=True)


with st.sidebar:
    st.html('<div class="brand"><b>OVIT</b> Helpdesk</div>')
    st.title("College Helpdesk Assistant", anchor=False)
    st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=switch)
    for page, icon in zip(pages, ["chat_bubble_outline", "menu_book", "bar_chart"]):
        st.button(
            page,
            icon=f":material/{icon}:",
            key="go" + page.replace(" ", ""),
            width="stretch",
            on_click=navigate,
            args=(page,),
            type="secondary" if state.get("page", "Chat") == page else "tertiary",
        )
    with st.expander("Student checklists", icon=":material/checklist:"):
        goal = st.selectbox("My goal", list(JOURNEYS), format_func=lambda k: JOURNEYS[k].goal)
        st.button("Open checklist", on_click=submit, args=(f"{goal} checklist",))
    st.caption("Browse by category")
    icons = ["account_balance", "school", "work_outline", "payments", "event_note", "apartment"]
    for topic, icon in zip(EXAMPLES, icons):
        st.button(
            topic,
            icon=f":material/{icon}:",
            width="stretch",
            type="tertiary",
            on_click=navigate,
            args=("Chat", topic),
        )
    st.caption("Chat history")
    if not state.archives and not state.messages:
        st.caption("Chats appear here during this session.")
    for thread, messages in reversed(
        list(state.archives.items()) + [(state.thread, state.messages)]
    ):
        if messages:
            title = messages[0]["content"]
            st.button(
                title[:30] + ("…" if len(title) > 30 else ""),
                key=f"history{thread}",
                type="tertiary",
                width="stretch",
                on_click=switch,
                args=(thread,),
                icon=":material/history:",
            )
    if state.messages:
        st.button(
            "Clear chat",
            type="tertiary",
            icon=":material/delete_outline:",
            on_click=switch,
            kwargs={"clear": True},
        )
        st.download_button(
            "Export conversation",
            export_chat(state.messages, exported_plan).encode("utf8"),
            file_name="OVIT-conversation.txt",
            mime="text/plain",
            on_click="ignore",
        )
    if state.archives:
        with st.popover("Clear all chats"):
            st.write("Remove all session chats and checklist progress?")
            st.button("Remove all chats", on_click=clear_history)
    with st.expander("About OVIT"):
        st.caption(DISCLAIMER)
        st.caption(
            "Feedback and missing topics are counted only in this session."
            if not event_file else "Unanswered questions are saved on this computer for gap analysis. Votes contain only a helpful or unhelpful rating. Clearing a chat does not delete the analytics log."
        )
        st.caption(
            f"{len(kb)} entries · {settings['config_name']} · Threshold {settings['threshold']:.2f} · Spelling repair {'on' if settings['spell_correct'] else 'off'}"
        )

chat, library, evaluation = st.tabs(pages, key="page", on_change="rerun")
# Preserve scroll during filter changes, but start a new view at its heading.
view_id = (state.page, state.thread, bool(state.messages))
if state.get("last_view") != view_id:
    state.last_view = view_id
    st.html(
        "<script>document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)</script>",
        unsafe_allow_javascript=True,
    )

if chat.open:
    with chat:
        if not state.messages:
            with st.container(key="skyline", horizontal=True, horizontal_alignment="center"):
                st.image(campus(), width=328, alt="")
            st.html(
                '<div class="greeting">What would you like to know?</div><div class="intro">Ask about student life at OVIT or request a checklist.</div>'
            )
            st.chat_input(
                "Ask about attendance, admissions, hostels…",
                key="composer",
                on_submit=submit,
                height=68,
            )
        else:
            with st.container(key="conversation_title"):
                st.subheader("OVIT Helpdesk", anchor=False)
            with st.container(
                key="transcript", height=540, border=False, autoscroll=len(state.messages) > 2
            ):
                latest_plan = {
                    part["category"]: (i, j)
                    for i, msg in enumerate(state.messages)
                    for j, part in enumerate(msg.get("parts", []))
                    if part["status"] == "plan"
                }
                for index, message in enumerate(state.messages):
                    if message["role"] == "user":
                        with st.chat_message("user", avatar=":material/person:"):
                            st.text(message["content"])
                    else:
                        with st.chat_message("assistant", avatar=":material/menu_book:"):
                            parts = message.get("parts") or []
                            for pos, part in enumerate(parts):
                                if len(parts) > 1:
                                    if pos:
                                        st.divider()
                                    st.text(f"{pos + 1}. {part['original']}")
                                if part["status"] == "plan" and latest_plan[part["category"]] != (
                                    index,
                                    pos,
                                ):
                                    st.caption(part["answer"] + " · See the latest checklist below")
                                else:
                                    render_assistant(part, index, pos)
            st.caption(
                f"Fictional OVIT · Similarity is a ranking score, not a probability. {activity_notice} Avoid personal details."
            )
            st.bottom.chat_input("Ask another question…", key="composer", on_submit=submit)
        if not state.messages or state.topic != "All":
            with st.container(key="suggestions"):
                with st.container(
                    horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
                ):
                    st.markdown("**Suggested questions**")
                    st.selectbox(
                        "Category",
                        ["All"] + list(EXAMPLES),
                        key="topic",
                        label_visibility="collapsed",
                        width=174,
                    )
                questions = (
                    list(EXAMPLES.items())
                    if state.topic == "All"
                    else [(state.topic, q) for q in kb.loc[kb.category == state.topic, "question"]]
                )
                for i, (category, q) in enumerate(questions):
                    label = f"**{category}**　{q}" if state.topic == "All" else q
                    st.button(
                        label,
                        key=f"suggest{i}",
                        icon=":material/north_west:",
                        type="tertiary",
                        width="stretch",
                        on_click=submit,
                        args=(q,),
                    )
            st.caption(
                f"OVIT is fictional. {activity_notice} Avoid personal details."
            )

if library.open:
    with library:
        st.subheader("Knowledge-base overview")
        summary = category_summary(kb)
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Question-answer pairs", len(kb))
        col_b.metric("Categories", kb["category"].nunique())
        col_c.metric("Duplicate IDs", int(kb["id"].duplicated().sum()))
        st.dataframe(
            summary,
            alt="Each of the six categories contains ten questions.",
            hide_index=True,
            width="stretch",
        )

        st.subheader("Browse entries")
        chosen = st.selectbox("Filter by category", ["All"] + summary["Category"].tolist())
        view = kb if chosen == "All" else kb[kb["category"] == chosen]
        keyword = st.text_input(
            "Search the knowledge base", placeholder="Search questions, answers or keywords"
        )
        view = search(view, keyword)
        st.caption(f"{len(view)} matching entries")
        st.dataframe(
            view[["id", "question", "answer", "category", "source"]],
            hide_index=True,
            width="stretch",
            alt="Questions, answers and sources for the selected category.",
            column_config={
                "id": st.column_config.TextColumn("ID", width="small"),
                "question": st.column_config.TextColumn("Question", width="large"),
                "answer": st.column_config.TextColumn("Answer", width="large"),
                "category": st.column_config.TextColumn("Category", width="medium"),
                "source": st.column_config.TextColumn("Source", width="medium"),
            },
        )
        st.download_button(
            "Download knowledge base (CSV)",
            data=kb.to_csv(index=False).encode("utf-8"),
            file_name="knowledge_base.csv",
            mime="text/csv",
        )
        st.caption(
            "New entries can be added to data/knowledge_base.csv (id, question, answer, "
            "category, source, aliases) and the application picks them up on restart."
        )


if evaluation.open:
    with evaluation:
        section = st.segmented_control(
            "Results",
            ["Original benchmark", activity_label],
            default="Original benchmark",
            required=True,
        )
        if section == activity_label:
            analytics(events, activity_label)
            st.stop()
        if not METRICS_PATH.exists():
            st.info("No saved evaluation results are available.")
            st.stop()
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        dashboard(metrics)
        with st.expander("Detailed results by question type"):
            type_table = pd.DataFrame(metrics.get("per_query_type", {})).T.reset_index()
            type_table.columns = ["Query type", "Count", "Accuracy"]
            order = ["direct", "paraphrase", "spelling", "ambiguous", "out_of_scope"]
            type_table["_order"] = (
                type_table["Query type"].map({name: i for i, name in enumerate(order)}).fillna(99)
            )
            type_table = type_table.sort_values("_order").drop(columns="_order")
            type_table["Accuracy"] = type_table["Accuracy"].map(lambda x: f"{float(x):.1%}")
            st.markdown("**Accuracy by query type**")
            st.dataframe(
                type_table,
                alt="Decision accuracy by question type, including unsupported questions.",
                hide_index=True,
                width="stretch",
            )

        with st.expander("View original evaluation figures"):
            figure_paths = [
                (REPORTS_DIR / "figures" / "metrics_overview.png", "Key metrics"),
                (REPORTS_DIR / "figures" / "accuracy_by_query_type.png", "Accuracy by query type"),
                (REPORTS_DIR / "figures" / "category_accuracy.png", "Category-wise performance"),
                (
                    REPORTS_DIR / "figures" / "similarity_distribution.png",
                    "Similarity score distribution",
                ),
                (REPORTS_DIR / "figures" / "threshold_calibration.png", "Threshold calibration"),
            ]
            chart_descriptions = {
                "Key metrics": "Overall accuracy was 96.47 percent. Unsupported detection was 86.67 percent.",
                "Accuracy by query type": "Unsupported questions had the lowest decision accuracy.",
                "Category-wise performance": "The only supported first-choice error was in admissions.",
                "Similarity score distribution": "Some unsupported questions scored above the acceptance threshold.",
                "Threshold calibration": "The selected similarity threshold was 0.30.",
            }
            available = [(p, c) for p, c in figure_paths if p.exists()]
            if available:
                for i in range(0, len(available), 2):
                    cols = st.columns(2)
                    for col, (path, caption) in zip(cols, available[i : i + 2]):
                        with col:
                            st.image(
                                str(path),
                                caption=caption,
                                alt=chart_descriptions[caption],
                                width="stretch",
                            )

        errors_path = REPORTS_DIR / "evaluation_errors.csv"
        if errors_path.exists():
            with st.expander("Incorrect or ambiguous responses (error analysis)"):
                errors = pd.read_csv(errors_path)
                st.dataframe(
                    errors[
                        [
                            "query_id",
                            "query",
                            "query_type",
                            "expected_ids",
                            "predicted_id",
                            "score",
                            "top3_ids",
                        ]
                    ],
                    alt="Expected and predicted matches for the three holdout errors.",
                    hide_index=True,
                    width="stretch",
                )

        comparison_path = REPORTS_DIR / "config_comparison.csv"
        if comparison_path.exists():
            with st.expander("Retrieval configuration comparison (calibration data)"):
                comparison = pd.read_csv(comparison_path)
                st.dataframe(
                    comparison.sort_values("balanced_score", ascending=False).head(15),
                    alt="Calibration settings ranked by balanced score.",
                    hide_index=True,
                    width="stretch",
                )
