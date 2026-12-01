"""Streamlit chat UI for the RMIT Course Assistant.

Run (with the API already running on port 8000):
    streamlit run frontend/streamlit_app.py

How Streamlit works (the one idea to understand):
    Every click or message RE-RUNS THIS WHOLE SCRIPT from top to bottom.
    Normal variables are reset each run; `st.session_state` is a dict that
    survives between runs, so that's where we keep the current conversation.

The UI never touches the database. It only calls the FastAPI backend over
HTTP, the same way any other client (a mobile app, curl) would.
"""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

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
        st.error(f"Error {response.status_code}: {detail}")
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


def send_feedback(message_id: int, widget_key: str) -> None:
    """Called when a thumbs button is clicked (an `on_change` callback).

    Callbacks run BEFORE the script reruns, so the new value is already in
    session_state under the widget's key.
    """
    value = st.session_state[widget_key]  # 1 = 👍, 0 = 👎, None = un-clicked
    if value is None:
        return
    if api("POST", "/feedback", json={"message_id": message_id, "rating": 1 if value == 1 else -1}) is not None:
        st.toast("Thanks for the feedback!")


def delete_document(doc_id: int) -> None:
    if api("DELETE", f"/documents/{doc_id}") is not None:
        st.toast("Document deleted.")


# -------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📄 Documents")

    # A form groups widgets: nothing is sent until the button is pressed,
    # and clear_on_submit empties the uploader afterwards.
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("Course PDFs", type="pdf", accept_multiple_files=True)
        submitted = st.form_submit_button("Upload", width="stretch")
    if submitted and files:
        for f in files:
            with st.spinner(f"Reading and indexing {f.name}…"):
                doc = api("POST", "/documents", files={"file": (f.name, f.getvalue(), "application/pdf")})
            if doc:
                st.toast(f"✅ {doc['filename']}: {doc['num_pages']} pages, {doc['num_chunks']} chunks")

    documents = api("GET", "/documents") or []
    if not documents:
        st.caption("No documents yet. Upload a PDF to start.")
    for doc in documents:
        name_col, delete_col = st.columns([3, 1], vertical_alignment="center")
        name_col.markdown(f"**{doc['filename']}**  \n{doc['num_pages']} pages · {doc['num_chunks']} chunks")
        if not doc.get("searchable", True):
            name_col.caption("⚠️ Indexed with a different embedding model, so it's not searched. "
                             "Delete it and upload it again.")
        # A popover asks for confirmation, because deleting can't be undone.
        # Empty label + icon keeps the button small enough for the sidebar.
        with delete_col.popover("", icon=":material/delete:", help="Delete this document"):
            st.write(f"Delete **{doc['filename']}**? This can't be undone.")
            st.button("Delete", key=f"delete_{doc['id']}", type="primary",
                      on_click=delete_document, args=(doc["id"],))

    st.divider()
    st.header("💬 Chats")
    st.button("➕ New chat", on_click=new_chat, width="stretch")
    for conv in api("GET", "/conversations") or []:
        is_current = conv["id"] == st.session_state.conversation_id
        st.button(
            conv["title"],
            key=f"conv_{conv['id']}",
            on_click=load_conversation,
            args=(conv["id"],),
            type="primary" if is_current else "secondary",
            width="stretch",
        )

    st.divider()
    with st.expander("📊 Stats"):
        stats = api("GET", "/stats")
        if stats:
            st.metric("Documents", stats["num_documents"])
            st.metric("Questions asked", stats["questions_asked"])
            pct = stats["positive_feedback_pct"]
            st.metric("Positive feedback", "—" if pct is None else f"{pct}%")


# ----------------------------------------------------------------- chat area
def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        # Streamlit's markdown treats $...$ as LaTeX math; escape it so
        # "fee is $500 or $200" isn't rendered as a formula.
        st.markdown(msg["content"].replace("$", r"\$"))
        if msg["role"] != "assistant":
            return
        if msg["sources"]:
            st.caption("Sources: " + " · ".join(
                f"📄 {s['filename']}, p.{s['page']}" for s in msg["sources"]
            ))
        key = f"feedback_{msg['id']}"
        # Show feedback given earlier (e.g. when reopening an old chat).
        # Must be set before the widget is created.
        if key not in st.session_state and msg.get("rating") is not None:
            st.session_state[key] = 1 if msg["rating"] == 1 else 0
        st.feedback("thumbs", key=key, on_change=send_feedback, args=(msg["id"], key))


st.title("📚 RMIT Course Assistant")
st.caption(
    "Ask about your uploaded course documents in English or Vietnamese. "
    "Answers come only from your PDFs and cite [file, page]."
)

for message in st.session_state.messages:
    render_message(message)

# The walrus operator (:=) assigns AND tests: the block runs only when the
# user has just sent a message.
if question := st.chat_input("Ask a question… / Đặt câu hỏi…"):
    with st.chat_message("user"):
        st.markdown(question.replace("$", r"\$"))
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents…"):
            result = api("POST", "/chat", json={
                "question": question,
                "conversation_id": st.session_state.conversation_id,
            })
    if result:
        # Reload from the API so we have real message ids (needed for feedback).
        load_conversation(result["conversation_id"])
        st.rerun()
