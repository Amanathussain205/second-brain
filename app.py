"""Second Brain chat page.

Run from the project root:
    python -m streamlit run app.py
"""

import logging

import altair as alt
import groq
import httpx
import pandas as pd
import streamlit as st

from src.config import settings
from src.generation.charts import Chart, split_charts
from src.generation.chat_store import delete_chat, load_chat, save_chat
from src.generation.rag import NOT_FOUND, answer_question
from src.generation.summary import WHICH_NOTE
from src.ingestion.documents import (
    NO_COLLECTION,
    add_document,
    get_collection,
    list_documents,
    move_document,
    remove_document,
)
from src.ingestion.errors import DocumentError
from src.ingestion.loader import LOADERS
from src.ingestion.store import get_vector_store
from src.retrieval.retriever import get_retriever

logger = logging.getLogger(__name__)

EXAMPLES = [
    "Summarize all my notes",
    "What are the most important dates and numbers in my notes?",
    "What should I do next, based on my notes?",
]


@st.cache_resource(show_spinner="Loading your notes...")
def load_retriever():
    """Keep one retriever for all questions, because creating it is slow."""
    return get_retriever()


@st.cache_data(show_spinner=False)
def list_notes() -> dict[str, int]:
    return list_documents(get_vector_store())


def reload_notes() -> None:
    """Forget the cached search index, so the next question sees the current notes."""
    load_retriever.clear()
    list_notes.clear()


def as_safe_markdown(text: str) -> str:
    """Stop '$' becoming maths, and stop an answer from loading images off the web."""
    return text.replace("$", r"\$").replace("![", "[")


def explain_error(error: Exception) -> str:
    """Turn a technical error into something the user can act on."""
    if isinstance(error, groq.AuthenticationError):
        return "Groq rejected your API key. Check GROQ_API_KEY in the .env file, then restart the app."
    if isinstance(error, groq.RateLimitError):
        if "per day" in str(error):
            return "You've used all of today's free Groq requests. Try again later, or set LLM_MODEL to another model in .env."
        return "You've reached Groq's usage limit. Wait a minute, then ask again."
    if isinstance(error, groq.NotFoundError):
        return f"Groq no longer offers the model {settings.llm_model}. Set LLM_MODEL in the .env file."
    if isinstance(error, groq.APIConnectionError):
        return "Can't reach Groq. Check your internet connection, then ask again."
    if isinstance(error, (ConnectionError, httpx.ConnectError)):
        return "Can't reach Ollama. Open the Ollama app, then ask again."
    if isinstance(error, (RuntimeError, DocumentError)):  # our own messages
        return str(error)
    return f"Something went wrong ({type(error).__name__}). The terminal shows the details."


def show_chart(chart: Chart) -> None:
    all_numbers = all(isinstance(x, float) for x, _ in chart.points)
    data = pd.DataFrame({"x": [x if all_numbers else str(x) for x, _ in chart.points],
                         "y": [y for _, y in chart.points]})
    numeric_x = all_numbers and chart.type != "bar"
    x = alt.X("x", type="quantitative" if numeric_x else "ordinal", title=chart.x_label or None,
              sort=None, scale=alt.Scale(zero=False) if numeric_x else alt.Undefined)
    start, end = chart.y_range()
    y_scale = alt.Scale(domainMin=start, domainMax=alt.Undefined if end is None else end, zero=False)
    y = alt.Y("y:Q", title=chart.y_label or None, scale=y_scale)
    base = alt.Chart(data, title=chart.title).encode(x=x, y=y, tooltip=["x", "y"])
    marks = {
        "bar": base.mark_bar,
        "line": lambda: base.mark_line(point=True),
        "scatter": lambda: base.mark_circle(size=120),
    }
    st.altair_chart(marks[chart.type]())


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        if message["role"] == "user":
            st.markdown(as_safe_markdown(message["content"]))
            if message.get("collection") is not None:
                st.caption(f"Asked in: {name_collection(message['collection'])}")
            return
        for part in split_charts(message["content"]):
            if isinstance(part, Chart):
                show_chart(part)
            else:
                st.markdown(as_safe_markdown(part))

        for source in message["sources"]:
            title = " > ".join(filter(None, [source["file_name"], source["section"]]))
            with st.expander(f"Source {source['number']}: {title}"):
                st.text(source["text"])
        if not message["sources"] and message["content"] != NOT_FOUND and message.get("kind") != WHICH_NOTE:
            st.warning("This answer cites no source. It may come from earlier in this chat, so check it.")


def name_collection(collection: str | None) -> str:
    if collection is None:
        return "All notes"
    return collection if collection != NO_COLLECTION else "Not in a collection"


def choose_collection(label: str, collections: list[str], default: str, key: str) -> str:
    """Pick a collection or type a new one."""
    options = [NO_COLLECTION, *collections]
    return st.selectbox(
        label,
        options,
        index=options.index(default) if default in options else 0,
        format_func=name_collection,
        accept_new_options=True,
        help="Choose one, or type a new name and press Enter.",
        key=key,
    ) or NO_COLLECTION


def add_uploads(files: list, replace: bool, collection: str) -> list[tuple[str, str]]:
    """Add each file and return (kind, message) notices. One bad file doesn't stop the rest."""
    notices = []
    for file in files:
        try:
            count = add_document(get_vector_store(), file.name, file.getvalue(), replace, collection)
            # Look up where it is, because a replaced file stays in its old collection.
            saved = [n for n in list_documents(get_vector_store()) if n.split("/")[-1].lower() == file.name.lower()]
            place = get_collection(saved[0]) if saved else NO_COLLECTION
            where = f" to {place}" if place != NO_COLLECTION else ""
            notices.append(("success", f"Added {file.name}{where} ({count} passage{'s' if count != 1 else ''})."))
        except Exception as error:
            if not isinstance(error, DocumentError):
                logger.exception("Failed to add %s", file.name)
            notices.append(("error", f"{file.name}: {explain_error(error)}"))
    reload_notes()
    return notices


def show_notes_sidebar() -> str | None:
    """Show the notes panel and return the collection to ask about (None = all notes)."""
    try:
        all_notes = list_notes()
    except Exception as error:
        logger.exception("Failed to list notes")
        st.error(explain_error(error))
        return None
    used = {get_collection(name) for name in all_notes}
    collections = sorted(used - {NO_COLLECTION}, key=str.lower)

    scope = None
    if collections:
        scopes = [None, *collections, *([NO_COLLECTION] if NO_COLLECTION in used else [])]
        if st.session_state.get("scope") not in scopes:  # its last note was moved or removed
            st.session_state["scope"] = None
        scope = st.selectbox(
            "Ask about",
            scopes,
            format_func=name_collection,
            key="scope",
            help="Answers and summaries use only the notes in this collection.",
        )

    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add notes", type=[s.lstrip(".") for s in sorted(LOADERS)], accept_multiple_files=True
        )
        collection = choose_collection("Collection (optional)", collections, scope or NO_COLLECTION, f"add_to_{scope}")
        replace = st.checkbox("Replace files that have the same name", help="A replaced file stays in its collection.")
        submitted = st.form_submit_button("Add to my notes")
    if submitted and files:
        with st.spinner("Reading and indexing. Long files can take a few minutes."):
            st.session_state["notices"] = add_uploads(files, replace, collection)
        st.rerun()

    # The container is always there, so the panel below stays open when a notice disappears.
    with st.container():
        for kind, text in st.session_state.pop("notices", []):
            (st.success if kind == "success" else st.error)(text)

    st.subheader("Your notes")
    notes = {name: count for name, count in all_notes.items() if scope in (None, get_collection(name))}
    if not notes:
        st.write("No notes yet. Add a file above to start.")
        return scope
    for name, count in notes.items():
        st.text(f"{name} ({count})", help="The number of passages this file was split into")

    with st.popover("Summarize a note"):
        chosen = st.selectbox("Note to summarize", list(notes), index=None, placeholder="Choose a note")
        st.caption("Reads the whole file. About 10 seconds for a short one, and several minutes for a long one.")
        if st.button("Summarize", disabled=chosen is None):
            st.session_state["asked"] = f"Summarize {chosen}"
            st.rerun()

    with st.popover("Move a note"):
        name = st.selectbox("Note to move", list(notes), index=None, placeholder="Choose a note")
        target = choose_collection("Move it to", collections, NO_COLLECTION, "move_to")
        if st.button("Move", disabled=name is None):
            try:
                moved = move_document(get_vector_store(), name, target)
                place = name_collection(get_collection(moved))
                st.session_state["notices"] = [("success", f"{moved.split('/')[-1]} is now in: {place}.")]
            except Exception as error:
                logger.exception("Failed to move %s", name)
                st.session_state["notices"] = [("error", explain_error(error))]
            reload_notes()
            st.rerun()

    with st.popover("Remove a note"):
        name = st.selectbox("Note to remove", list(notes), index=None, placeholder="Choose a note")
        st.caption("The file moves to data/removed, so you can get it back.")
        if st.button("Remove", disabled=name is None):
            try:
                remove_document(get_vector_store(), name)
                st.session_state["notices"] = [("success", f"Removed {name}.")]
            except Exception as error:
                logger.exception("Failed to remove %s", name)
                st.session_state["notices"] = [("error", explain_error(error))]
            reload_notes()
            st.rerun()
    return scope


def get_reply(question: str, earlier: list[dict], collection: str | None) -> dict:
    bar = st.empty()

    def show_progress(done: int, total: int) -> None:
        bar.progress(done / total, f"Reading the whole document: {done} of {total} parts done. Keep this page open.")

    try:
        result = answer_question(question, load_retriever(), earlier, show_progress, collection)
        return {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "kind": result["kind"],
        }
    except Exception as error:
        logger.exception("Failed to answer a question")
        return {"role": "assistant", "content": explain_error(error), "error": True}


st.set_page_config(page_title="Second Brain", page_icon="🧠")
st.title("🧠 Second Brain")
st.caption("Ask a question about your notes. Follow-up questions work too.")

if "messages" not in st.session_state:
    st.session_state["messages"] = load_chat(settings.chat_file)
messages = st.session_state["messages"]

with st.sidebar:
    scope = show_notes_sidebar()
    if st.button("Reload notes", help="Use this after running python -m src.ingestion.store"):
        reload_notes()
        st.rerun()
    if st.button("Clear chat", disabled=not messages, help="Also makes the app forget this conversation"):
        messages.clear()
        delete_chat(settings.chat_file)
        st.rerun()
    st.caption("Search runs on this computer. Your question, the recent chat and the matching passages are sent to Groq to write the answer. For a summary, the whole file is sent.")

for message in messages:
    show_message(message)

clicked = None
if not messages:
    examples = st.empty()
    with examples.container():
        st.write("Try one of these:")
        for example in EXAMPLES:
            if st.button(example):
                clicked = example

question = st.chat_input("Ask about your notes" if scope is None else f"Ask about: {name_collection(scope)}") or clicked or st.session_state.pop("asked", None)
if question and question.strip():
    if not messages:
        examples.empty()
    messages.append({"role": "user", "content": question.strip(), "collection": scope})
    show_message(messages[-1])
    with st.spinner("Searching your notes..."):
        messages.append({**get_reply(question.strip(), messages[:-1], scope), "collection": scope})
    save_chat(settings.chat_file, messages)
    st.rerun()  # redraw so the sidebar and history match
