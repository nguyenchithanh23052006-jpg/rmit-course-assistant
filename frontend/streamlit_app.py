"""Streamlit chat UI for the RMIT Course Assistant.

Run (with the API already running on port 8000), from the project root:
    streamlit run frontend/streamlit_app.py

How Streamlit works (the one idea to understand):
    Every click or message RE-RUNS THIS WHOLE SCRIPT from top to bottom.
    Normal variables are reset each run; `st.session_state` is a dict that
    survives between runs, so that's where we keep the current conversation.

The UI never touches the database. It only calls the FastAPI backend over
HTTP, the same way any other client (a mobile app, curl) would.

Colours, font and corner radius come from .streamlit/config.toml.
"""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

USER_AVATAR = "🧑‍🎓"
BOT_AVATAR = "📚"

# Shown on the welcome screen; clicking one asks it.
EXAMPLE_QUESTIONS = [
    ("📅", "When is Assessment 2 due?"),
    ("⏰", "Nộp bài trễ bị trừ mấy điểm?"),
    ("🤖", "Can I use generative AI tools?"),
    ("🎓", "Điểm HD là từ bao nhiêu điểm?"),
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
    failed, in which case an error box is already shown to the user.
    """
    try:
        response = get_client().request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {API_URL}. Is it running? ({exc})")
        return None
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:  # body wasn't JSON
            detail = response.text
        st.error(f"Error {response.status_code}: {detail}", icon="⚠️")
        return None
    return response.json() if response.content else {}


# One health check first: if the API is down, show ONE error and stop here,
# instead of a separate error box for every call below.
if api("GET", "/health") is None:
    st.info("Start it with:  `uvicorn app.main:app --reload`  then refresh this page.")
    st.stop()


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
        return
    if api("POST", "/feedback", json={"message_id": message_id, "rating": 1 if value == 1 else -1}) is not None:
        st.toast("Thanks for the feedback!", icon="🙏")


def delete_document(doc_id: int) -> None:
    if api("DELETE", f"/documents/{doc_id}") is not None:
        st.toast("Document deleted.", icon="🗑️")


def escape_markdown(text: str) -> str:
    """Streamlit's markdown treats $...$ as LaTeX math; escape it so
    "fee is $500 or $200" isn't rendered as a formula."""
    return text.replace("$", r"\$")


def source_badges(sources: list[dict]) -> str:
    """Citations as coloured badges, e.g. `📄 guide.pdf · p.3`.

    `:blue-badge[...]` is Streamlit's markdown syntax for a badge. Square
    brackets in a filename would end the badge early, so swap them out.
    """
    badges = []
    for s in sources:
        name = s["filename"].replace("[", "(").replace("]", ")")
        badges.append(f":blue-badge[📄 {name} · p.{s['page']}]")
    return " ".join(badges)


# Load once per run; used by the sidebar, header and welcome screen.
documents = api("GET", "/documents") or []
conversations = api("GET", "/conversations") or []
stats = api("GET", "/stats") or {}


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 📚 Course Assistant")
    st.caption("Answers from your course PDFs · English & Tiếng Việt")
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
            for f in files:
                with st.spinner(f"Reading and indexing {f.name}…"):
                    doc = api("POST", "/documents", files={"file": (f.name, f.getvalue(), "application/pdf")})
                if doc:
                    st.toast(f"{doc['filename']}: {doc['num_pages']} pages, {doc['num_chunks']} chunks", icon="✅")
            st.rerun()  # refresh the document list and stats

    for doc in documents:
        with st.container(border=True):
            info_col, delete_col = st.columns([5, 1], vertical_alignment="center")
            info_col.markdown(f"**{doc['filename']}**")
            info_col.caption(f"📄 {doc['num_pages']} pages · {doc['num_chunks']} chunks")
            if not doc.get("searchable", True):
                info_col.caption("⚠️ Indexed with another embedding model, so it's not searched. "
                                 "Delete it and upload it again.")
            # A popover asks for confirmation, because deleting can't be undone.
            with delete_col.popover("", icon=":material/delete:", help="Delete this document"):
                st.write(f"Delete **{doc['filename']}**? This can't be undone.")
                st.button("Delete", key=f"delete_{doc['id']}", type="primary",
                          on_click=delete_document, args=(doc["id"],))

    # ---- Chat history
    st.markdown("#### Recent chats")
    if not conversations:
        st.caption("Your conversations will appear here.")
    for conv in conversations:
        is_current = conv["id"] == st.session_state.conversation_id
        st.button(
            conv["title"],
            key=f"conv_{conv['id']}",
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
st.caption("Ask about your course documents in English or Vietnamese. "
           "Every answer cites the file and page it came from.")
# Stats as one line of small badges: stays readable on narrow screens,
# where three metric cards would get squeezed.
pct = stats.get("positive_feedback_pct")
st.markdown(
    f":gray-badge[📄 {stats.get('num_documents', 0)} documents] "
    f":gray-badge[💬 {stats.get('questions_asked', 0)} questions] "
    f":gray-badge[👍 {'—' if pct is None else f'{pct:.0f}%'} positive feedback]"
)


# ------------------------------------------------------------- chat messages
def render_message(msg: dict) -> None:
    is_user = msg["role"] == "user"
    with st.chat_message(msg["role"], avatar=USER_AVATAR if is_user else BOT_AVATAR):
        st.markdown(escape_markdown(msg["content"]))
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
        step2.markdown("**2 · Ask**  \nType a question in English or Tiếng Việt.")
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


if st.session_state.messages:
    for message in st.session_state.messages:
        render_message(message)
else:
    render_welcome()


# ------------------------------------------------------------------ chat input
# A question comes from the input box OR from an example button.
# pop() reads the pending question and removes it, so it's only sent once.
typed = st.chat_input("Ask a question… / Đặt câu hỏi…")
question = typed or st.session_state.pop("pending_question", None)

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
