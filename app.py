"""Second Brain chat page.

Run from the project root:
    python -m streamlit run app.py
"""

import logging

import groq
import httpx
import streamlit as st

from src.config import settings
from src.generation.rag import NOT_FOUND, answer_question
from src.ingestion.documents import DocumentError, add_document, list_documents, remove_document
from src.ingestion.loader import LOADERS
from src.ingestion.store import get_vector_store
from src.retrieval.retriever import get_retriever

logger = logging.getLogger(__name__)

EXAMPLES = [
    "What is hybrid search?",
    "What goes wrong if chunk overlap is too large?",
    "How do I stop the retriever from returning near-identical passages?",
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


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        st.markdown(as_safe_markdown(message["content"]))
        if message["role"] == "user":
            return

        for source in message["sources"]:
            title = " > ".join(filter(None, [source["file_name"], source["section"]]))
            with st.expander(f"Source {source['number']}: {title}"):
                st.text(source["text"])
        if not message["sources"] and message["content"] != NOT_FOUND:
            st.warning("This answer cites no source, so check it before relying on it.")


def add_uploads(files: list, replace: bool) -> list[tuple[str, str]]:
    """Add each file and return (kind, message) notices. One bad file doesn't stop the rest."""
    notices = []
    for file in files:
        try:
            count = add_document(get_vector_store(), file.name, file.getvalue(), replace)
            notices.append(("success", f"Added {file.name} ({count} passage{'s' if count != 1 else ''})."))
        except Exception as error:
            if not isinstance(error, DocumentError):
                logger.exception("Failed to add %s", file.name)
            notices.append(("error", f"{file.name}: {explain_error(error)}"))
    reload_notes()
    return notices


def show_notes_sidebar() -> None:
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Add notes", type=[s.lstrip(".") for s in sorted(LOADERS)], accept_multiple_files=True
        )
        replace = st.checkbox("Replace files that have the same name")
        submitted = st.form_submit_button("Add to my notes")
    if submitted and files:
        with st.spinner("Reading and indexing. Long files can take a few minutes."):
            st.session_state["notices"] = add_uploads(files, replace)
        st.rerun()

    # The container is always there, so the panel below stays open when a notice disappears.
    with st.container():
        for kind, text in st.session_state.pop("notices", []):
            (st.success if kind == "success" else st.error)(text)

    st.subheader("Your notes")
    try:
        notes = list_notes()
    except Exception as error:
        logger.exception("Failed to list notes")
        st.error(explain_error(error))
        return
    if not notes:
        st.write("No notes yet. Add a file above to start.")
        return
    for name, count in notes.items():
        st.text(f"{name} ({count})", help="The number of passages this file was split into")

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


def get_reply(question: str) -> dict:
    try:
        result = answer_question(question, load_retriever())
        return {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
    except Exception as error:
        logger.exception("Failed to answer a question")
        return {"role": "assistant", "content": explain_error(error), "error": True}


st.set_page_config(page_title="Second Brain", page_icon="🧠")
st.title("🧠 Second Brain")
st.caption("Ask a question about your notes. Each question is answered on its own, so include the full context.")

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    show_notes_sidebar()
    if st.button("Reload notes", help="Use this after running python -m src.ingestion.store"):
        reload_notes()
        st.rerun()
    if st.button("Clear chat", disabled=not messages):
        messages.clear()
        st.rerun()
    st.caption("Search runs on this computer. Your question and the matching passages are sent to Groq to write the answer.")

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

question = st.chat_input("Ask about your notes") or clicked
if question and question.strip():
    if not messages:
        examples.empty()
    messages.append({"role": "user", "content": question.strip()})
    show_message(messages[-1])
    with st.spinner("Searching your notes..."):
        messages.append(get_reply(question.strip()))
    st.rerun()  # redraw so the sidebar and history match
