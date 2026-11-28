"""API flow tests against the real Postgres, with fake embeddings and a failing LLM."""

import pymupdf
import pytest

from app.agents import graph
from app.db.session import SessionLocal
from app.services.documents import get_document
from app.services.pdf_editing import EditSession

pytestmark = pytest.mark.usefixtures("fake_embeddings", "llm_down")


def new_conversation(client) -> str:
    response = client.post("/conversations", json={"title": "test"})
    assert response.status_code == 201
    return response.json()["id"]


def upload(client, cid: str, data: bytes, name: str = "doc.pdf"):
    return client.post(f"/conversations/{cid}/documents", files={"file": (name, data)})


def test_conversation_errors(client):
    assert client.get("/conversations/00000000-0000-0000-0000-000000000000").status_code == 404
    response = client.get("/conversations/not-a-uuid")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_upload_list_and_download(client, make_pdf):
    cid = new_conversation(client)
    data = make_pdf(["Project Phoenix budget is $50,000.", "Second page."])

    response = upload(client, cid, data, "phoenix.pdf")
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "upload"
    assert [m["role"] for m in body["messages"]] == ["user", "tool", "agent"]
    assert "2 pages" in body["messages"][-1]["content"]  # summary skipped: LLM is down

    documents = client.get(f"/conversations/{cid}/documents").json()
    assert len(documents) == 1 and documents[0]["page_count"] == 2
    download = client.get(documents[0]["versions"][0]["download_url"])
    assert download.status_code == 200
    assert download.content == data

    duplicate = upload(client, cid, data, "again.pdf").json()
    assert "already in this conversation" in duplicate["messages"][-1]["content"]


def test_bad_upload_returns_error_and_is_kept_in_history(client):
    cid = new_conversation(client)
    response = upload(client, cid, b"MZ not a pdf", "evil.pdf")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"

    history = client.get(f"/conversations/{cid}/messages").json()
    assert [m["role"] for m in history] == ["user", "agent"]
    assert history[-1]["metadata"]["error"]["status"] == 415


def test_llm_failure_is_graceful(client):
    cid = new_conversation(client)
    response = client.post(f"/conversations/{cid}/messages", json={"content": "hello"})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "llm_error"

    history = client.get(f"/conversations/{cid}/messages").json()
    assert [m["role"] for m in history] == ["user", "agent"]
    assert "unavailable" in history[-1]["content"]


def test_conversation_state_survives_restart(client, make_pdf):
    cid = new_conversation(client)
    upload(client, cid, make_pdf(["Some content to remember."]))
    config = {"configurable": {"thread_id": cid}}

    graph.close_graph()  # simulate a process restart: drop the pool and compiled graph
    restored = graph.init_graph().get_state(config).values

    assert [m.type for m in restored["messages"]] == ["human", "ai"]
    assert len(client.get(f"/conversations/{cid}/messages").json()) == 3


def test_edit_creates_new_version_and_preserves_original(client, make_pdf):
    cid = new_conversation(client)
    data = make_pdf(["Budget: $50,000.", "Remove me."])
    upload(client, cid, data)
    document_id = client.get(f"/conversations/{cid}/documents").json()[0]["id"]

    with SessionLocal() as db:
        session = EditSession.open(get_document(db, document_id))
        session.replace_text("$50,000", "$65,000")
        session.delete_pages([2])
        session.commit(db)
        session.close()

    versions = client.get(f"/documents/{document_id}").json()["versions"]
    assert [(v["version"], v["page_count"]) for v in versions] == [(1, 2), (2, 1)]
    assert [op["op"] for op in versions[1]["operations"]] == ["replace_text", "delete_pages"]

    original = client.get(versions[0]["download_url"]).content
    edited = pymupdf.open(stream=client.get(versions[1]["download_url"]).content, filetype="pdf")
    assert original == data
    assert "$65,000" in edited[0].get_text()
    assert "_v2.pdf" in client.get(versions[1]["download_url"]).headers["content-disposition"]
