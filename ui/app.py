"""Streamlit demo UI. Talks to the FastAPI backend over HTTP only, like any other client."""

import json
import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = httpx.Timeout(180.0, connect=5.0)

AGENT_ICONS = {
    "upload": "📥",
    "rag": "🔎",
    "edit": "✏️",
    "respond": "💬",
    "orchestrator": "🧭",
}

st.set_page_config(page_title="Multi-Agent PDF Assistant", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- API helpers


class ApiError(Exception):
    pass


def api(method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = httpx.request(method, f"{API_BASE_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as exc:
        raise ApiError(
            f"Cannot reach the API at {API_BASE_URL} ({exc.__class__.__name__})."
        ) from exc
    if response.is_error:
        try:
            message = response.json()["error"]["message"]
        except (ValueError, KeyError):
            message = f"API error {response.status_code}: {response.text[:200]}"
        raise ApiError(message)
    if response.headers.get("content-type", "").startswith("application/json"):
        return response.json()
    return response.content


def run(method: str, path: str, **kwargs: Any) -> Any | None:
    """Call the API and show errors in the UI instead of crashing the page."""
    try:
        return api(method, path, **kwargs)
    except ApiError as exc:
        st.session_state.flash_error = str(exc)
        return None


# --------------------------------------------------------------------------- state

st.session_state.setdefault("conversation_id", None)
st.session_state.setdefault("processed_uploads", set())
st.session_state.setdefault("flash_error", None)


def select_conversation(conversation_id: str) -> None:
    st.session_state.conversation_id = conversation_id


# --------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("📄 PDF Assistant")

    health = None
    try:
        health = api("GET", "/health")
    except ApiError:
        pass
    if health and health.get("database"):
        st.caption(f"🟢 API connected · `{API_BASE_URL}`")
    else:
        st.error(f"API unavailable at {API_BASE_URL}. Start it with `docker compose up`.")
        st.stop()

    if st.button("➕ New conversation", use_container_width=True):
        created = run("POST", "/conversations", json={})
        if created:
            select_conversation(created["id"])
            st.rerun()

    conversations = run("GET", "/conversations") or []
    if conversations:
        ids = [c["id"] for c in conversations]
        labels = {c["id"]: f"{c['title'][:40]} · {c['created_at'][:16].replace('T', ' ')}"
                  for c in conversations}
        if st.session_state.conversation_id not in ids:
            st.session_state.conversation_id = ids[0]
        st.selectbox(
            "Conversation",
            ids,
            index=ids.index(st.session_state.conversation_id),
            format_func=labels.get,
            key="conversation_picker",
            on_change=lambda: select_conversation(st.session_state.conversation_picker),
        )
    show_tools = st.toggle("Show tool calls", value=True)

cid = st.session_state.conversation_id

if cid is None:
    st.header("Multi-Agent PDF Assistant")
    st.info("Create a conversation in the sidebar to get started.")
    st.stop()

# --------------------------------------------------------------------------- documents panel

with st.sidebar:
    st.divider()
    st.subheader("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=None, key=f"uploader-{cid}")
    if uploaded is not None and uploaded.file_id not in st.session_state.processed_uploads:
        st.session_state.processed_uploads.add(uploaded.file_id)
        with st.spinner(f"Processing {uploaded.name}…"):
            run(
                "POST",
                f"/conversations/{cid}/documents",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
            )
        st.rerun()

    documents = run("GET", f"/conversations/{cid}/documents") or []
    if not documents:
        st.caption("No documents yet.")
    for doc in documents:
        with st.expander(f"📄 {doc['filename']} ({doc['page_count']} p.)", expanded=True):
            if doc["security_flags"]:
                st.warning(f"{len(doc['security_flags'])} security flag(s) found while screening")
                st.json(doc["security_flags"], expanded=False)
            for version in reversed(doc["versions"]):
                label = "Original" if version["version"] == 1 else f"v{version['version']}"
                ops = ", ".join(op.get("op", "?") for op in version["operations"])
                cols = st.columns([3, 2])
                cols[0].markdown(f"**{label}** · {version['page_count']} p." +
                                 (f"  \n<small>{ops}</small>" if ops else ""),
                                 unsafe_allow_html=True)
                data = run("GET", version["download_url"])
                if isinstance(data, bytes):
                    stem = doc["filename"].rsplit(".", 1)[0]
                    suffix = "" if version["version"] == 1 else f"_v{version['version']}"
                    name = f"{stem}{suffix}.pdf"
                    cols[1].download_button(
                        "⬇️ Download",
                        data,
                        file_name=name,
                        mime="application/pdf",
                        key=f"dl-{doc['id']}-{version['version']}",
                    )

# --------------------------------------------------------------------------- chat


def render_message(message: dict[str, Any]) -> None:
    meta = message.get("metadata") or {}
    if message["role"] == "tool":
        if show_tools:
            with st.chat_message("tool", avatar="🔧"):
                with st.expander(f"Tool call · {message['content']}"):
                    st.code(json.dumps(meta, indent=2, ensure_ascii=False), language="json")
        return

    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
        return

    agent = message.get("agent") or "agent"
    with st.chat_message("assistant", avatar=AGENT_ICONS.get(agent, "🤖")):
        route_reason = meta.get("route_reason")
        st.caption(f"{agent} agent" + (f" · {route_reason}" if route_reason else ""))
        if meta.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        citations = meta.get("citations") or []
        if citations:
            with st.expander(f"📚 {len(citations)} citation(s)"):
                for c in citations:
                    source = f"{c.get('filename', '')} — page {c.get('page')}"
                    st.markdown(f"**[{c.get('id', '•')}] {source}**")
                    if c.get("quote"):
                        st.markdown(f"> {c['quote']}")


st.header(next((c["title"] for c in conversations if c["id"] == cid), "Conversation"))

for message in run("GET", f"/conversations/{cid}/messages") or []:
    render_message(message)

if st.session_state.flash_error:
    st.error(st.session_state.flash_error)
    st.session_state.flash_error = None

prompt = st.chat_input("Ask about your documents, or ask for an edit…")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Agents working…"):
        run("POST", f"/conversations/{cid}/messages", json={"content": prompt})
    st.rerun()
