"""The briefing as the first thing on the page (Streamlit)."""

import html
import logging
from collections.abc import Callable
from datetime import date

import groq
import streamlit as st

from src.briefing.briefing import Briefing, as_source
from src.briefing.facts import group_passages
from src.ingestion.errors import DocumentError
from src.ingestion.pdf_view import draw_page, find_pdf

logger = logging.getLogger(__name__)

FIRST_SHOWN = 5


def mark_quotes(source: dict) -> str:
    """The passage as HTML, with its quotes marked. Everything else is escaped."""
    text, position, parts = source["text"], 0, []
    for quote in sorted(source.get("quotes", []), key=lambda quote: quote["start"]):
        start, end = quote["start"], quote["start"] + len(quote["text"])
        if start >= position:
            parts += [html.escape(text[position:start]), f"<mark>{html.escape(text[start:end])}</mark>"]
            position = end
    body = "".join(parts) + html.escape(text[position:])
    return f'<div style="white-space: pre-wrap; overflow-wrap: anywhere">{body}</div>'


def _plain(text: str) -> str:
    """Text from a document or the LLM, without letting it become maths, a link or an image."""
    for sign in "\\`*_[]<>$#~|:":
        text = text.replace(sign, "\\" + sign)
    return " ".join(text.split())


@st.dialog("Both sources", width="large")
def show_both(sources: list[dict]) -> None:
    for column, source in zip(st.columns(2), sources, strict=True):
        with column:
            st.markdown(f"**{_plain(source['file_name'])}**")
            st.caption(_plain(source["section"] or "Text"))
            if source["page"]:
                try:
                    image, marked = draw_page(find_pdf(source["id"]), source["page"], source["text"], source["quotes"])
                    st.image(image, width="stretch")
                    if marked:
                        continue
                except DocumentError as error:
                    st.info(str(error))
            st.html(mark_quotes(source))


def _show_finding(finding: dict, briefing: Briefing, passages: dict, ask: Callable[[str], None]) -> None:
    facts = [finding["a"], finding["b"]]
    with st.container(border=True):
        st.markdown(f"**{_plain(finding['title'])}**")
        st.markdown(_plain(finding["why"]))
        for column, fact in zip(st.columns(2), facts, strict=True):
            with column:
                st.caption(_plain(fact["file"]))
                st.html(f"<mark>{html.escape(' '.join(fact['quote']['text'].split()))}</mark>")
        with st.container(horizontal=True):
            sources = [as_source(fact, passages) for fact in facts]
            if all(sources) and st.button("Open both", key=f"open_{finding['key']}", icon=":material/compare:"):
                show_both(sources)
            if st.button("Ask about this", key=f"ask_{finding['key']}", icon=":material/chat:"):
                said = " and ".join(f'{f["file"]} says "{" ".join(f["quote"]["text"].split())}"' for f in facts)
                question = "Which one should I follow, and why?" if finding["verdict"] == "conflict" else "What should I do with this?"
                ask(f"{said}. {question}")
            label = "Not a conflict" if finding["verdict"] == "conflict" else "Not useful"
            if st.button(label, key=f"dismiss_{finding['key']}", type="tertiary"):
                briefing.dismiss(finding["key"])
                st.rerun()


def _show_findings(title: str, findings: list[dict], *args) -> None:
    if not findings:
        return
    st.subheader(title)
    for finding in findings[:FIRST_SHOWN]:
        _show_finding(finding, *args)
    if len(findings) > FIRST_SHOWN:
        with st.expander(f"{len(findings) - FIRST_SHOWN} more"):
            for finding in findings[FIRST_SHOWN:]:
                _show_finding(finding, *args)


def _in_days(days: int) -> str:
    return {0: "today", 1: "tomorrow"}.get(days, f"in {days} days")


def _show_upcoming(upcoming: list[dict]) -> None:
    if not upcoming:
        return
    st.subheader(":material/event: This is coming up")
    with st.container(border=True):
        for fact in upcoming[:12]:
            day = date.fromisoformat(fact["date"])
            st.markdown(f"**{day.day} {day:%b}, {_in_days(fact['days'])}:** {_plain(' '.join(fact['quote']['text'].split()))}")
            st.caption(_plain(fact["file"]))


def _show_changes(briefing: Briefing, files: set[str]) -> None:
    changes = [c for c in briefing.changes if c["file"] in files]
    if not changes:
        return
    st.subheader(":material/history: This changed")
    for change in changes:
        with st.container(border=True):
            st.markdown(f"**{_plain(change['file'])}**")
            for item in change["changed"][:FIRST_SHOWN]:
                before, after = st.columns(2)
                before.caption("Before")
                before.html(f"<del>{html.escape(item['old'])}</del>")
                after.caption("Now")
                after.html(f"<mark>{html.escape(item['new'])}</mark>")
            for name, sentences in (("New", change["added"]), ("Removed", change["removed"])):
                if sentences:
                    with st.expander(f"{name} sentences: {len(sentences)}"):
                        st.text("\n\n".join(sentences))
            if change["outdated"]:
                st.warning(
                    "\n".join(f"- {_plain(o['question'][:150])}" for o in change["outdated"][:10]),
                    title="Saved answers that used the old text. Ask again:",
                )
            if st.button("Got it", key=f"seen_{change['file']}", type="tertiary"):
                briefing.remove_change(change["file"])
                st.rerun()


def show_briefing(
    briefing: Briefing,
    passages: dict,
    files: set[str],
    ask: Callable[[str], None],
    explain_error: Callable[[Exception], str],
) -> None:
    """files are the documents of the chosen collection. ask puts a question in the chat."""
    waiting = briefing.sync(passages)
    if waiting or not briefing.compared:
        with st.container(border=True):
            names = ", ".join(waiting[:4]) + (f" and {len(waiting) - 4} more" if len(waiting) > 4 else "")
            st.markdown("**Let me read your notes and tell you what I notice**")
            st.markdown(
                "I look for places where your notes disagree, dates that are coming up, and notes that help each other."
            )
            if waiting:
                requests = len(group_passages(briefing.get_unread(passages)))
                st.caption(
                    f"Not read yet: {_plain(names)}. This sends the full text to Groq. Reading takes about {requests} of "
                    "your 100 free requests a day, and comparing takes a few more. Each note is read only once."
                )
            if st.button("Read my notes" if waiting else "Finish comparing", type="primary", icon=":material/auto_awesome:"):
                bar = st.progress(0.0, "Starting")
                try:
                    briefing.read(passages, lambda share, text: bar.progress(min(share, 1.0), f"{text}. Keep this page open."))
                except Exception as error:
                    logger.exception("Failed to read the notes for the briefing")
                    text = f"{explain_error(error)} What was read so far is saved."
                    if isinstance(error, groq.RateLimitError):
                        text += " The briefing needs the best model, so continue later. You can still ask questions."
                    st.error(text)
                else:
                    st.rerun()

    conflicts = briefing.get_findings("conflict", files)
    args = (briefing, passages, ask)
    _show_findings(":material/warning: Your notes disagree", conflicts, *args)
    _show_changes(briefing, files)
    _show_upcoming(briefing.get_upcoming(files))
    _show_findings(":material/link: These belong together", briefing.get_findings("link", files), *args)
    if briefing.files and not waiting:
        st.caption(
            f"Checked {briefing.count_facts()} facts from {len(briefing.files)} notes."
            + ("" if conflicts else " No conflicts found.")
            + " It can miss things, so check what matters."
        )
