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

from src.briefing.briefing import Briefing, load_passages
from src.briefing.changes import describe_change
from src.briefing.view import mark_quotes, show_briefing
from src.config import settings
from src.generation.charts import Chart, split_charts
from src.generation.chat_store import (
    adopt_old_chat,
    delete_chat,
    get_chat_path,
    list_chats,
    load_chat,
    new_chat_id,
    save_chat,
)
from src.generation.events import Listener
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
from src.ingestion.loader import LOADERS, load_file
from src.ingestion.pdf_view import draw_page, find_pdf
from src.ingestion.store import get_vector_store, upgrade_index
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


@st.cache_resource(show_spinner=False)
def prepare_index() -> None:
    """Once per start: index the notes again if the search model changed."""
    bar = st.empty()

    def show(done: int, total: int) -> None:
        bar.progress(done / total, f"Upgrading your search index: {done} of {total} files done. This happens once.")

    if upgrade_index(get_vector_store(), show):
        load_retriever.clear()
        list_notes.clear()
    bar.empty()


@st.cache_data(show_spinner=False)
def list_notes() -> dict[str, int]:
    return list_documents(get_vector_store())


@st.cache_data(show_spinner=False)
def list_passages() -> dict:
    return load_passages(get_vector_store())


def reload_notes() -> None:
    """Forget the cached search index, so the next question sees the current notes."""
    load_retriever.clear()
    list_notes.clear()
    list_passages.clear()


def read_saved_text(file_name: str) -> str:
    """The text of a document that is already in the notes, or "" if there is none."""
    path = next((p for p in settings.raw_data_dir.rglob("*") if p.is_file() and p.name.lower() == file_name.lower()), None)
    try:
        return "\n\n".join(doc.page_content for doc in load_file(path)) if path else ""
    except Exception:
        logger.exception("The old version couldn't be read, so it isn't compared with the new one")
        return ""


def as_safe_markdown(text: str) -> str:
    """Stop '$' becoming maths, and stop an answer from loading images off the web."""
    return text.replace("$", r"\$").replace("![", "[")


def explain_error(error: Exception) -> str:
    """Turn a technical error into something the user can act on."""
    if isinstance(error, groq.AuthenticationError):
        return "Groq rejected your API key. Check GROQ_API_KEY in the .env file, then restart the app."
    if isinstance(error, groq.RateLimitError):
        if "per day" in str(error):
            return "You've used all of today's free Groq requests. About one comes back every 15 minutes."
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


@st.dialog("Source page", width="large")
def show_pdf_page(source: dict) -> None:
    st.caption(f"{source['file_name']}, page {source['page']}")
    try:
        quotes = source.get("quotes", [])
        image, marked = draw_page(find_pdf(source["id"]), source["page"], source["text"], quotes)
    except Exception as error:
        if not isinstance(error, DocumentError):
            logger.exception("Failed to draw a page")
        st.error(explain_error(error))
        return
    if not marked:
        st.info("The answer comes from this page, but the exact words couldn't be found, so nothing is marked.")
    st.image(image, width="stretch")


def show_message(message: dict, key: str) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        if message["role"] == "user":
            st.markdown(as_safe_markdown(message["content"]))
            notes = [f"Asked in: {name_collection(message['collection'])}"] if message.get("collection") is not None else []
            notes += ["Deep search"] if message.get("deep") else []
            if notes:
                st.caption(" · ".join(notes))
            return
        for part in split_charts(message["content"]):
            if isinstance(part, Chart):
                show_chart(part)
            else:
                st.markdown(as_safe_markdown(part))

        show_work(message)
        for source in message.get("sources", []):
            title = " > ".join(filter(None, [source["file_name"], source["section"]]))
            with st.expander(f"Source {source['number']}: {title}"):
                if source.get("page") and st.button(
                    f"Show page {source['page']}", key=f"page_{key}_{source['number']}", icon=":material/picture_as_pdf:"
                ):
                    show_pdf_page(source)
                st.html(mark_quotes(source))
        if not message.get("sources") and message["content"] != NOT_FOUND and message.get("kind") != WHICH_NOTE:
            st.warning("This answer cites no source. It may come from earlier in this chat, so check it.")


def show_work(message: dict) -> None:
    """What was searched and calculated, so the answer can be checked."""
    if message.get("spare_model"):
        st.caption("Answered by the spare model, because the better ones are at their limit. Check any calculations.")
    if searches := message.get("searches"):
        with st.expander(f"Searches: {1 + len(searches['planned']) + len(searches['extra'])}"):
            st.text("\n".join(["Your question", *searches["planned"]]))
            if searches["extra"]:
                st.caption("Then, to fill gaps:")
                st.text("\n".join(searches["extra"]))
    if calculations := message.get("calculations"):
        with st.expander("Calculated with Python"):
            for item in calculations:
                st.code(item["code"], language="python")
                st.text(item["output"])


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
            before = read_saved_text(file.name) if replace else ""
            count = add_document(get_vector_store(), file.name, file.getvalue(), replace, collection)
            # Look up where it is, because a replaced file stays in its old collection.
            saved = [n for n in list_documents(get_vector_store()) if n.split("/")[-1].lower() == file.name.lower()]
            place = get_collection(saved[0]) if saved else NO_COLLECTION
            if before and saved:
                name = saved[0].split("/")[-1]
                Briefing().add_change(describe_change(name, before, read_saved_text(name), settings.chats_dir))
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
                Briefing().sync(load_passages(get_vector_store()))  # forget its facts too
                st.session_state["notices"] = [("success", f"Removed {name}.")]
            except Exception as error:
                logger.exception("Failed to remove %s", name)
                st.session_state["notices"] = [("error", explain_error(error))]
            reload_notes()
            st.rerun()
    return scope


@st.cache_resource(show_spinner=False)
def opened_chats() -> set[str]:
    """The chats opened since the app was launched. Empty again after every launch."""
    adopt_old_chat(settings.chat_file, settings.chats_dir)
    return set()


def open_chat(chat_id: str | None) -> None:
    """Show an earlier chat, or start a new one."""
    st.session_state["messages"] = load_chat(get_chat_path(settings.chats_dir, chat_id)) if chat_id else []
    st.session_state["chat_id"] = chat_id or new_chat_id()
    opened_chats().add(st.session_state["chat_id"])
    st.query_params["chat"] = st.session_state["chat_id"]


def show_chat_picker() -> None:
    if st.button("New chat", icon=":material/add:", disabled=not st.session_state["messages"]):
        open_chat(None)
        st.rerun()
    earlier = {i: title for i, title in list_chats(settings.chats_dir).items() if i != st.session_state["chat_id"]}
    if earlier:
        with st.popover("Earlier chats", key=f"earlier-{st.session_state['chat_id']}"):
            chosen = st.selectbox(
                "Chat to open",
                list(earlier),
                index=None,
                placeholder="Choose a chat",
                format_func=lambda i: f"{i[6:8]}/{i[4:6]} {i[9:11]}:{i[11:13]}  {earlier.get(i, '')[:60]}",
            )
            if st.button("Open", disabled=chosen is None):
                open_chat(chosen)
                st.rerun()


class PageListener(Listener):
    """Shows the current step, then the answer while it is being written."""

    def __init__(self) -> None:
        self.status = st.status("Starting")
        self.bar = st.empty()
        self.answer = st.empty()

    def step(self, text: str) -> None:
        self.status.update(label=text)
        self.status.text(text)

    def text(self, so_far: str) -> None:
        before, chart, rest = so_far.rpartition("```chart")
        if chart and "```" not in rest:  # its data is still arriving
            so_far = before + "*Drawing a chart...*"
        self.answer.markdown(as_safe_markdown(so_far))

    def progress(self, done: int, total: int) -> None:
        self.bar.progress(done / total, f"Reading the whole document: {done} of {total} parts done. Keep this page open.")


def get_reply(question: str, earlier: list[dict], collection: str | None, deep: bool) -> dict:
    try:
        with st.chat_message("assistant"):
            listener = PageListener()
            result = answer_question(question, load_retriever(), earlier, listener, collection, deep)
        return {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "kind": result["kind"],
            "searches": result.get("searches"),
            "calculations": result.get("calculations"),
            "spare_model": bool(settings.llm_spare_model) and result.get("model") == settings.llm_spare_model,
        }
    except Exception as error:
        logger.exception("Failed to answer a question")
        return {"role": "assistant", "content": explain_error(error), "error": True}


st.set_page_config(page_title="Second Brain", page_icon="🧠")
st.title("🧠 Second Brain")
st.caption("Ask a question about your notes. Follow-up questions work too.")

try:
    prepare_index()
except Exception as error:
    logger.exception("Failed to upgrade the index")
    st.error(f"Your notes couldn't be prepared for search. {explain_error(error)}")
    if st.button("Try again"):
        st.rerun()
    st.stop()

if "messages" not in st.session_state:
    # A refresh keeps the chat, because its id is in the page address. A new launch starts a new
    # chat, also in a tab that was left open: only chats opened since the launch are accepted.
    chat_id = st.query_params.get("chat")
    open_chat(chat_id if chat_id in opened_chats() else None)
messages = st.session_state["messages"]

with st.sidebar:
    show_chat_picker()
    deep = st.toggle(
        "Deep search",
        key="deep",
        help="For hard questions: plans several searches, checks for gaps and searches again. "
        "Slower, and uses about 3 of your 100 free requests a day per model.",
    )
    scope = show_notes_sidebar()
    if st.button("Reload notes", help="Use this after running python -m src.ingestion.store"):
        reload_notes()
        st.rerun()
    if st.button("Delete this chat", disabled=not messages, help="Deletes it from this computer for good"):
        delete_chat(get_chat_path(settings.chats_dir, st.session_state["chat_id"]))
        open_chat(None)
        st.rerun()
    st.caption("Search runs on this computer. Your question, the recent chat and the matching passages are sent to Groq to write the answer. For a summary or the briefing, the whole file is sent.")

for number, message in enumerate(messages):
    show_message(message, str(number))

def ask(text: str) -> None:
    """Ask a question on the next run, as if it had been typed."""
    st.session_state["asked"] = text
    st.rerun()


hint = "Ask about your notes" if scope is None else f"Ask about: {name_collection(scope)}"
question_box, start_page = st.empty(), st.empty()
if messages:
    question = st.chat_input(hint)
else:
    # A box at the bottom of the window makes the page open at its end, but the briefing starts at the top.
    with question_box.container():
        question = st.chat_input(hint, key="first_question")
question = question or st.session_state.pop("asked", None)

if not messages and not question:
    with start_page.container():
        try:
            passages = list_passages()
            in_scope = {n.split("/")[-1] for n in list_notes() if scope in (None, get_collection(n))}
            if passages:
                show_briefing(Briefing(), passages, in_scope, ask, explain_error)
        except Exception as error:
            logger.exception("Failed to show the briefing")
            st.error(f"The briefing couldn't be shown. {explain_error(error)}")
        st.write("Or try one of these:")
        for example in EXAMPLES:
            if st.button(example):
                ask(example)

if question and question.strip():
    question_box.empty()
    messages.append({"role": "user", "content": question.strip(), "collection": scope, "deep": deep})
    show_message(messages[-1], str(len(messages) - 1))
    messages.append({**get_reply(question.strip(), messages[:-1], scope, deep), "collection": scope})
    save_chat(get_chat_path(settings.chats_dir, st.session_state["chat_id"]), messages)
    st.rerun()  # redraw so the sidebar and history match
