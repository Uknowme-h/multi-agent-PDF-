# Multi-Agent PDF Assistant — Implementation Plan

Assessment: Associate AI Engineer — build a multi-agent system where users upload PDFs
and chat with them (Q&A with page citations + natural-language PDF edits).

## 1. Scope principle

This is a time-boxed job assessment, not a product. The goal is to **hit every stated
requirement cleanly and visibly**, then stop. Graders look at: agent design, RAG quality,
state & persistence, code architecture, error handling, plus the deliverables (repo,
README, Streamlit, Docker, `.env.example`, video).

Rule of thumb: if a feature isn't in the PDF and doesn't make one of the five evaluation
criteria obviously better, it goes in "Future work" in the README instead of the code.

## 2. Stack (decided)

| Concern | Choice | Why |
|---|---|---|
| Package mgmt | `uv` | Already installed, fast, lockfile |
| API | FastAPI + Pydantic v2 | Preferred in brief |
| Orchestration | LangGraph (supervisor pattern) | Explicit graph = clear agent design |
| LLM | Hosted API behind a small factory (Gemini or OpenAI) | Ollama isn't installed; a local model in Docker is slow and makes the demo worse |
| Embeddings | Same provider's embedding model | One API key, one dependency |
| DB | PostgreSQL 16 + pgvector (Docker image `pgvector/pgvector:pg16`) | Required; no local psql needed |
| ORM | SQLAlchemy 2 (sync) + psycopg3 | Simple; FastAPI runs sync routes in a threadpool |
| Graph persistence | `langgraph-checkpoint-postgres` (`PostgresSaver`) | Conversations survive restarts |
| PDF | PyMuPDF (`fitz`) | Only mature lib that does real redaction + text insert + page ops |
| UI | Streamlit, calling the FastAPI over HTTP | Shows the API actually works |
| Runtime | `docker compose`: `db`, `api`, `ui` | Required |

## 3. Architecture (target)

```
Streamlit ──HTTP──▶ FastAPI ──▶ LangGraph graph (PostgresSaver, thread_id = conversation_id)
                                   │
                    START ─▶ orchestrator ─┬─▶ upload_agent ──▶ END
                                           ├─▶ rag_agent ─────▶ END
                                           ├─▶ edit_agent ────▶ END
                                           └─▶ respond ───────▶ END  (chit-chat / clarify)
                                   │
                              PostgreSQL: conversations, messages, documents,
                                          document_versions, chunks(vector), checkpoints
```

- **Orchestrator**: LLM with structured output → `Literal["upload","rag","edit","respond"]`.
  Deterministic shortcut: a request that carries a file always routes to `upload`.
- **Upload agent**: deterministic pipeline (validate → extract per page → sanitize/flag
  injection → chunk → embed → store). The LLM only writes the short confirmation/summary.
- **RAG agent**: retrieve top-k chunks for the conversation's documents → answer with
  structured citations `{document, page, quote}` → verify each quote exists in the
  cited chunk; drop citations that don't. Documents are wrapped as untrusted data.
- **Edit agent**: tool-calling agent with deterministic PDF tools, modeled on coding-agent
  edit tools (exact match, unique-or-fail, `replace_all` flag). Every edit writes a **new
  version**; the original is never modified.
- **State**: one `AgentState` TypedDict shared by all nodes (messages, conversation_id,
  document ids, route, retrieved chunks, citations, last edited version).

## 4. Data model

- `conversations(id, title, created_at)`
- `messages(id, conversation_id, role[user|agent|tool], agent, content, metadata jsonb, created_at)`
- `documents(id, conversation_id, filename, sha256, page_count, status, injection_flags jsonb, created_at)`
- `document_versions(id, document_id, version, path, parent_version, operation jsonb, created_at)` — v1 = original
- `chunks(id, document_id, page, chunk_index, text, embedding vector(N))`
- LangGraph checkpoint tables (created by `PostgresSaver.setup()`)

`messages` is the source of truth for the history API; checkpoints hold graph state.

## 5. API

| Method | Path | Purpose |
|---|---|---|
| POST | `/conversations` | Create conversation |
| GET | `/conversations` / `/conversations/{id}` | List / get |
| POST | `/conversations/{id}/documents` | Upload PDF (multipart) — runs through the graph |
| GET | `/conversations/{id}/documents` | List documents + versions |
| POST | `/conversations/{id}/messages` | Send chat message → agent reply |
| GET | `/conversations/{id}/messages` | Message history (user, agent, tool) |
| GET | `/documents/{id}/versions/{v}/download` | Download original or edited PDF |
| GET | `/health` | Liveness + DB check |

Errors: one consistent JSON shape `{error: {code, message}}`; 400/404/413/415/422/502/503.

## 6. Work breakdown → commits

Each line is one commit (conventional-commit style). Estimates assume focused work.

### Phase A — Foundation (~1.5 h)
1. `chore: initialize project with uv, gitignore, env example` — pyproject, folder skeleton, README stub
2. `chore: add docker compose with postgres + pgvector and api Dockerfile`
3. `feat(core): add settings, logging and error handling primitives` — pydantic-settings, app factory, exception handlers, `/health`
4. `feat(db): add SQLAlchemy models and database bootstrap` — models above, `CREATE EXTENSION vector`, `create_all` on startup
5. `feat(llm): add LLM and embedding provider factory with retries and timeouts`

### Phase B — Upload & retrieval (~1.5 h)
6. `feat(api): add conversation and message history endpoints`
7. `feat(upload): add PDF validation, text extraction and injection screening` — magic bytes, size/page limits, encrypted/corrupt/empty rejection, zero-width/control-char stripping, heuristic instruction-pattern flags
8. `feat(upload): add page-aware chunking and pgvector indexing`

### Phase C — Agents & graph (~2.5 h)
9. `feat(graph): add shared agent state, orchestrator router and graph wiring` — structured routing, `PostgresSaver`, `respond` node
10. `feat(rag): add RAG agent with page citations and citation verification`
11. `feat(edit): add deterministic PDF edit tools with versioning` — `search_text`, `replace_text`, `redact`, `delete_pages`; exact-match semantics; copy-on-write versions
12. `feat(edit): add file edit agent and document download endpoint`
13. `feat(api): wire chat and upload endpoints through the agent graph` — persist user/agent/tool messages

### Phase D — UI, tests, docs (~2 h)
14. `feat(ui): add Streamlit app for conversations, uploads, chat and downloads`
15. `test: add tests for PDF validation, edit tools and API flows` — focused, not exhaustive
16. `chore(docker): add ui service and finalize compose setup`
17. `docs: add README with setup, architecture and design decisions`

Then (not a commit): record the demo video, push, share links.

**Total: ~7.5 h of build** + ~30–45 min for video and submission.

### Demo script (also used as the manual test checklist)
1. `docker compose up` from a clean clone.
2. Create conversation → upload a real PDF → see confirmation with page count.
3. Upload a non-PDF / encrypted PDF → clean error.
4. Ask a question → answer with page citations.
5. Ask something not in the doc → "not found in the document".
6. "Replace X with Y" → download edited PDF, show original still downloadable.
7. "Redact all email addresses" / "remove page 2" → download, show text really gone.
8. Restart the `api` container → reopen the conversation → history intact, follow-up question uses context.
9. Kill the LLM key (or simulate) → graceful error message, no 500 stack trace.

## 7. Deliberate simplifications (caveats to state in the README)

These are conscious trade-offs for an assessment; each one is listed in the README under
"Limitations & future work" so it reads as judgment, not omission.

- **No auth / multi-tenancy.** Single user. Conversations are isolated by id only.
- **No Alembic migrations.** Tables are created on startup with `create_all`. Fine for a
  greenfield demo; production would use migrations.
- **Prompt-injection defense is heuristic + structural**, not a trained classifier:
  sanitize text, flag suspicious patterns, wrap documents as untrusted data, and give the
  RAG agent no write tools. No defense is complete (OWASP says so too).
- **Text replacement in PDFs is approximate.** PyMuPDF redacts the old text and inserts
  new text in a standard font at a similar size. Layout/font fidelity isn't guaranteed,
  and replacement text longer than the original box may shrink or clip.
- **Scanned PDFs (no text layer) are rejected** with a clear message; no OCR.
- **No hybrid search or reranking.** Pure vector top-k, filtered to the conversation's
  documents. Good enough for single-document Q&A.
- **No human-in-the-loop confirmation** for destructive edits. Safe anyway because edits
  never touch the original (copy-on-write versions). Listed as future work.
- **Synchronous processing.** Upload + embedding happen in the request. Large PDFs make the
  request slow; production would use a background job queue.
- **Embedding dimension is fixed in the schema.** Switching embedding models means
  re-indexing.
- **Files stored on a Docker volume**, not object storage.
- **PyMuPDF is AGPL-licensed.** Fine for an assessment; a commercial product would need a
  license or a different library. Worth one line in the README.
- **Tests are targeted**, covering the deterministic parts (validation, edit tools, API
  contract). LLM behavior is checked through the demo script, not an eval suite.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Deadline (48 h from receipt) | Phases A–C are the must-haves; D is trimmed first (fewer tests) if short on time — never skip README, Docker or video |
| LLM rate limits / free-tier quotas during demo | Retries with backoff; keep `top_k` and prompts small; have a second key ready |
| Docker on Windows networking / volume quirks | Use service names (`db`) inside compose, named volumes, test a clean `docker compose up` early (commit 2) |
| PyMuPDF text replace looks bad on complex PDFs | Demo with a simple, text-based PDF; mention the limitation |
| "Clean commit history" | Commit genuinely at each step above; don't backdate or squash everything into one commit |

## 9. Open decisions

- LLM provider: **Gemini** (free tier, one key for chat + embeddings) vs **OpenAI** (paid, very reliable tool calling).
- Repo name / GitHub visibility (public vs private + share access).
