"""Streamlit chat UI for the RMIT Course Assistant.

Run (with the API already running on port 8000), from the project root:
    streamlit run frontend/streamlit_app.py

How Streamlit works (the one idea to understand):
    Every click or message RE-RUNS THIS WHOLE SCRIPT from top to bottom.
    Normal variables are reset each run; `st.session_state` is a dict that
    survives between runs, so that's where we keep the current conversation.

The UI never touches the database. It only calls the FastAPI backend over
HTTP, the same way any other client (a mobile app, curl) would.

Colours, font, corner radius and the 20 MB upload limit come from
.streamlit/config.toml.
"""

import os
import re
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

USER_AVATAR = "🧑‍🎓"
BOT_AVATAR = "📚"

# Shown on the welcome screen; clicking one asks it.
EXAMPLE_QUESTIONS = [
    ("📅", "When is Assessment 2 due?"),
    ("⏰", "What is the late penalty?"),
    ("🤖", "Can I use generative AI tools?"),
    ("🎓", "What mark do I need for an HD?"),
]

st.set_page_config(page_title="RMIT Course Assistant", page_icon="📚", layout="wide")


# ------------------------------------------------------------------ API calls
@st.cache_resource  # one shared HTTP client for all reruns (reuses connections)
def get_client() -> httpx.Client:
    # Long timeout: embedding a big PDF or waiting for the LLM can take a while.
    return httpx.Client(base_url=API_URL, timeout=180)


def api(method: str, path: str, **kwargs: Any) -> Any:
    """Call the backend.

    Returns the parsed JSON ({} for empty 204 responses), or None if the call
    failed, in which case an error box is already shown to the user. The
    HTTP status of the last failure is kept in session_state["last_status"].
    """
    st.session_state.last_status = None
    try:
        response = get_client().request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API_URL}. Is it running? ({exc})")
        return None
    if response.is_error:
        st.session_state.last_status = response.status_code
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:  # body wasn't JSON
            detail = response.text
        if isinstance(detail, list):  # validation errors come as a list
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        # Users see the message, not "Error 422"; server problems say so.
        prefix = "Something went wrong on the server: " if response.status_code >= 500 else ""
        st.error(f"{prefix}{detail}", icon="⚠️")
        return None
    return response.json() if response.content else {}


# One health check first: if the API is down, show ONE error and stop here,
# instead of a separate error box for every call below.
if api("GET", "/health") is None:
    st.info("Start it with:  `uvicorn app.main:app --reload`  then refresh this page.")
    st.stop()


# ------------------------------------------------------------ text helpers
def escape_markdown(text: str) -> str:
    """Show text literally: Streamlit renders markdown in most places, so a
    filename like `**notes**_v2.pdf` would turn bold, and "$500 or $200"
    would be read as a LaTeX formula. A backslash makes each symbol literal."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|$~])", r"\\\1", text)


def plural(count: int, word: str) -> str:
    """plural(1, "page") -> "1 page", plural(3, "page") -> "3 pages"."""
    return f"{count} {word}{'' if count == 1 else 's'}"


def short_title(title: str, limit: int = 40) -> str:
    """Cut a chat title at a word boundary and add "…" (not mid-word)."""
    title = " ".join(title.split())  # also collapses newlines/tabs
    if len(title) <= limit:
        return title or "Untitled chat"
    return title[:limit].rsplit(" ", 1)[0] + "…"


def source_badges(sources: list[dict]) -> str:
    """Citations as coloured badges, e.g. `📄 guide.pdf · p.3`.

    `:blue-badge[...]` is Streamlit's markdown syntax for a badge.
    """
    return " ".join(
        f":blue-badge[📄 {escape_markdown(s['filename'])} · p.{s['page']}]" for s in sources
    )


# -------------------------------------------------------------- session state
# setdefault only sets the value on the FIRST run of a browser session.
st.session_state.setdefault("conversation_id", None)
st.session_state.setdefault("messages", [])


def new_chat() -> None:
    st.session_state.conversation_id = None
    st.session_state.messages = []


def load_conversation(conversation_id: int) -> None:
    data = api("GET", f"/conversations/{conversation_id}")
    if data is not None:
        st.session_state.conversation_id = data["id"]
        st.session_state.messages = data["messages"]
    elif st.session_state.last_status == 404:
        new_chat()  # it was deleted elsewhere: don't stay stuck on it


def delete_current_chat() -> None:
    cid = st.session_state.conversation_id
    if cid is not None and api("DELETE", f"/conversations/{cid}") is not None:
        st.toast("Chat deleted.", icon="🗑️")
    new_chat()


def ask_example(question: str) -> None:
    """Button callback: remember the question; the chat code below sends it."""
    st.session_state.pending_question = question


def send_feedback(message_id: int, widget_key: str) -> None:
    """Called when a thumbs button is clicked (an `on_change` callback).

    Callbacks run BEFORE the script reruns, so the new value is already in
    session_state under the widget's key.
    """
    value = st.session_state[widget_key]  # 1 = 👍, 0 = 👎, None = un-clicked
    if value is None:
        # Clicking the selected thumb again removes the rating on the server too.
        api("DELETE", f"/feedback/{message_id}")
        return
    if api("POST", "/feedback", json={"message_id": message_id, "rating": 1 if value == 1 else -1}) is not None:
        st.toast("Thanks for the feedback!", icon="🙏")


def delete_document(doc_id: int) -> None:
    if api("DELETE", f"/documents/{doc_id}") is not None:
        st.toast("Document deleted.", icon="🗑️")


# Load once per run; used by the sidebar, header and welcome screen.
documents = api("GET", "/documents") or []
conversations = api("GET", "/conversations") or []
stats = api("GET", "/stats") or {}


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 📚 Course Assistant")
    st.caption("Answers from your course PDFs, with page citations")
    st.button("New chat", icon="✏️", on_click=new_chat, type="primary", width="stretch")

    # ---- Documents
    st.markdown(f"#### Documents :gray-badge[{len(documents)}]")
    # Open the uploader automatically when there's nothing uploaded yet.
    with st.expander("Upload PDFs", icon="⬆️", expanded=not documents):
        # A form groups widgets: nothing is sent until the button is pressed,
        # and clear_on_submit empties the uploader afterwards.
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader(
                "Course guides, slides, policies", type="pdf", accept_multiple_files=True
            )
            submitted = st.form_submit_button("Upload", type="primary", width="stretch")
        if submitted and files:
            uploaded = 0
            for f in files:
                with st.spinner(f"Reading and indexing {f.name}…"):
                    doc = api("POST", "/documents", files={"file": (f.name, f.getvalue(), "application/pdf")})
                if doc:  # on failure, api() has already shown the reason
                    uploaded += 1
                    st.toast(f"{doc['filename']}: {plural(doc['num_pages'], 'page')}, "
                             f"{plural(doc['num_chunks'], 'chunk')}", icon="✅")
            # Refresh the list and stats only if every file worked: a rerun
            # would wipe the error boxes before the user can read them.
            if uploaded == len(files):
                st.rerun()

    for doc in documents:
        with st.container(border=True):
            info_col, delete_col = st.columns([5, 1], vertical_alignment="center")
            info_col.markdown(f"**{escape_markdown(doc['filename'])}**")
            info_col.caption(f"📄 {plural(doc['num_pages'], 'page')} · {plural(doc['num_chunks'], 'chunk')}")
            if not doc.get("searchable", True):
                info_col.caption("⚠️ Indexed with another embedding model, so it's not searched. "
                                 "Delete it and upload it again.")
            # A popover asks for confirmation, because deleting can't be undone.
            with delete_col.popover("", icon=":material/delete:", help="Delete this document"):
                st.markdown(f"Delete **{escape_markdown(doc['filename'])}**? This can't be undone.")
                st.button("Delete", key=f"delete_{doc['id']}", type="primary",
                          on_click=delete_document, args=(doc["id"],))

    # ---- Chat history
    st.markdown("#### Recent chats")
    if not conversations:
        st.caption("Your conversations will appear here.")
    for conv in conversations:
        is_current = conv["id"] == st.session_state.conversation_id
        st.button(
            escape_markdown(short_title(conv["title"])),
            key=f"conv_{conv['id']}",
            help=conv["title"],  # full title on hover
            icon=":material/chat_bubble:" if is_current else ":material/chat_bubble_outline:",
            on_click=load_conversation,
            args=(conv["id"],),
            # "tertiary" = no border/background, so the list looks calm;
            # the open chat gets a normal button so it stands out.
            type="secondary" if is_current else "tertiary",
            width="stretch",
        )


# --------------------------------------------------------------------- header
st.title("RMIT Course Assistant")
st.caption("Ask about your course documents. Every answer cites the file and page it came from.")
# Stats as one line of small badges: stays readable on narrow screens.
pct = stats.get("positive_feedback_pct")
st.markdown(
    f":gray-badge[📄 {plural(stats.get('num_documents', 0), 'document')}] "
    f":gray-badge[💬 {plural(stats.get('questions_asked', 0), 'question')}] "
    f":gray-badge[👍 {'—' if pct is None else f'{pct:.0f}%'} positive feedback]"
)


# ------------------------------------------------------------- chat messages
def render_message(msg: dict) -> None:
    is_user = msg["role"] == "user"
    with st.chat_message(msg["role"], avatar=USER_AVATAR if is_user else BOT_AVATAR):
        # Questions are shown literally; answers may use markdown (bullets),
        # so only "$" is escaped there.
        st.markdown(escape_markdown(msg["content"]) if is_user else msg["content"].replace("$", r"\$"))
        if is_user:
            return
        if msg["sources"]:
            st.markdown(source_badges(msg["sources"]))
        key = f"feedback_{msg['id']}"
        # Show feedback given earlier (e.g. when reopening an old chat).
        # Must be set before the widget is created.
        if key not in st.session_state and msg.get("rating") is not None:
            st.session_state[key] = 1 if msg["rating"] == 1 else 0
        st.feedback("thumbs", key=key, on_change=send_feedback, args=(msg["id"], key))


def render_welcome() -> None:
    """Shown in an empty chat: how it works + example questions."""
    with st.container(border=True):
        st.markdown("#### 👋 Hi! What would you like to know about your course?")
        step1, step2, step3 = st.columns(3)
        step1.markdown("**1 · Upload**  \nAdd course guides, slides or policies (PDF) in the sidebar.")
        step2.markdown("**2 · Ask**  \nType your question in plain English.")
        step3.markdown("**3 · Check**  \nEvery answer shows the file and page it came from.")

    if not documents:
        st.info("Start by uploading a PDF in the sidebar.", icon="⬅️")
        return

    st.markdown("##### Try asking")
    columns = st.columns(2)
    for i, (icon, question) in enumerate(EXAMPLE_QUESTIONS):
        columns[i % 2].button(
            question, key=f"example_{i}", icon=icon, width="stretch",
            on_click=ask_example, args=(question,),
        )


# A question comes from the input box OR from an example button.
# pop() reads the pending question and removes it, so it's only sent once.
# Read it BEFORE drawing the page, so the welcome screen can be hidden
# while the answer is loading.
typed = st.chat_input("Ask a question about your course…")
question = typed or st.session_state.pop("pending_question", None)

if st.session_state.messages:
    _, delete_col = st.columns([3, 1])  # wide enough that the label isn't cut off
    delete_col.button("Delete chat", icon=":material/delete:", type="tertiary",
                      on_click=delete_current_chat, width="stretch")
    for message in st.session_state.messages:
        render_message(message)
elif not question:
    render_welcome()


# ------------------------------------------------------------------ send it
if question:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(escape_markdown(question))
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        with st.spinner("Searching your documents…"):
            result = api("POST", "/chat", json={
                "question": question,
                "conversation_id": st.session_state.conversation_id,
            })
    if result:
        # Reload from the API so we have real message ids (needed for feedback).
        load_conversation(result["conversation_id"])
        st.rerun()
    elif st.session_state.last_status == 404 and st.session_state.conversation_id:
        # The open chat was deleted elsewhere (another tab, the API): start fresh.
        new_chat()
        st.warning("That chat no longer exists, so a new one was started. Please ask again.")
