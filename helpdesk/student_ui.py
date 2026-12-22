"""Student-facing controls. Persistence and retrieval are handled separately."""

from base64 import b64encode
import streamlit as st
from .journeys import checklist, next_action


def copy_control(text, key):
    # Only base64 data and an internally generated numeric key enter the markup.
    payload = b64encode(text.encode()).decode()
    st.html(
        f"""
        <button type="button" class="copy-answer" id="copy-{key}" data-content="{payload}">Copy answer</button>
        <script>
        (() => {{
          const btn = document.getElementById("copy-{key}");
          if (!btn) return;
          btn.onclick = async () => {{
            const value = new TextDecoder().decode(Uint8Array.from(atob(btn.dataset.content), c => c.charCodeAt(0)));
            try {{
              await navigator.clipboard.writeText(value);
              btn.textContent = "Copied";
            }} catch {{
              const field = document.createElement("textarea");
              field.value = value;
              field.readOnly = true;
              btn.after(field);
              field.select();
              btn.textContent = "Select and copy below";
            }}
          }};
        }})();
        </script>""",
        unsafe_allow_javascript=True,
    )


def vote(part, helpful, events):
    if "vote" not in part:
        try:
            events.vote(helpful)
            part["vote"] = helpful
        except OSError:
            st.toast("Feedback could not be saved on this device.")


def actions(part, key, events):
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        copy_control(part["answer"], key)
        if "vote" in part:
            st.caption("Feedback saved · " + ("Helpful" if part["vote"] else "Unhelpful"))
        else:
            for helpful, label, icon in [
                (True, "Helpful", "thumb_up"),
                (False, "Unhelpful", "thumb_down"),
            ]:
                st.button(
                    label,
                    icon=f":material/{icon}:",
                    key=f"{key}-{icon}",
                    type="tertiary",
                    on_click=vote,
                    args=(part, helpful, events),
                )


def complete(done, code, key):
    if st.session_state[key]:
        done.add(code)
    else:
        done.discard(code)


def plan(kb, category, key, focused):
    progress = st.session_state.setdefault("progress", {})
    done = progress.setdefault((st.session_state.thread, category), set())
    steps = checklist(kb, category, done, focused)
    todo = next_action(steps)
    if not steps:
        st.info("No handbook steps are available for this goal.")
        return
    st.caption(
        f"{sum(s['done'] for s in steps)} of {len(steps)} complete · Suggested order for fictional OVIT"
    )
    st.markdown(f"**Next** · {todo['action']}" if todo else "**Checklist complete**")
    for step in steps:
        code = step["id"]
        widget = f"step-{key}-{code}"
        st.checkbox(
            step["action"],
            value=step["done"],
            key=widget,
            on_change=complete,
            args=(done, code, widget),
        )
        with st.expander(f"{code} · {step['source']}"):
            st.write(step["answer"])


def reasoning(part):
    explanation = part["explanation"]
    with st.expander("Why this answer?" if part["status"] == "answered" else "Why no answer?"):
        if part.get("original") != part["query"]:
            st.caption("Resolved handbook search")
            st.text(part["query"])
        if part["status"] != "answered" and explanation.get("candidate"):
            st.write("Closest question · " + explanation["candidate"])
        terms = ", ".join(explanation["terms"]) or "No qualifying overlap"
        st.write("Matching terms · " + terms)
        st.write(explanation["reason"])
        st.caption(
            f"Retrieval score {part['score']:.3f} · Threshold {part['threshold']:.2f}. Similarity measures text overlap, not probability."
        )


def analytics(events):
    st.subheader("Local activity")
    st.caption("Usage on this device only. These counts are separate from the frozen benchmark.")
    try:
        gaps, votes = events.counts()
    except OSError:
        st.warning("The local activity log could not be read.")
        return
    st.markdown("**Student feedback**")
    st.write(
        f"{votes[True]} helpful · {votes[False]} unhelpful · {sum(votes.values())} anonymous ratings"
    )
    if votes:
        st.progress(
            votes[True] / sum(votes.values()),
            text=f"{votes[True] / sum(votes.values()):.0%} helpful",
        )
    st.markdown("**Knowledge gaps**")
    st.caption(f"{sum(gaps.values())} unsupported questions · Grouped by keywords")
    if gaps:
        st.dataframe(
            [{"Missing topic": k, "Questions": v} for k, v in gaps.most_common(20)],
            hide_index=True,
            alt="Most frequent missing keywords from local fallback questions.",
        )
    else:
        st.write("No unsupported questions recorded yet.")
