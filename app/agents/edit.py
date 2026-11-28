"""File Edit agent: a tool-calling loop over deterministic PDF edit tools.

Like a coding agent's edit tool: the model reads, then proposes exact edits; the tools
verify and apply them, and their errors (no match, ambiguous match, doesn't fit) go back
to the model so it can correct itself. All successful edits of a request are committed as
one new version per document; the original upload is never modified.
"""

import json
import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langsmith import traceable
from sqlalchemy.orm import Session

from app.agents.common import conversation_uuid, guarded, latest_user_text, recent_history
from app.agents.state import AgentState
from app.core.errors import AppError, EditFailedError
from app.db.models import Document
from app.db.session import SessionLocal
from app.llm.provider import get_chat_model, llm_call
from app.services.documents import get_version, list_documents
from app.services.pdf_editing import EditSession
from app.services.security import UNTRUSTED_CONTENT_RULE, wrap_untrusted

logger = logging.getLogger(__name__)

DESCRIPTION = (
    "Edits PDFs from natural-language instructions: replace text, redact text or patterns "
    "(emails, phone numbers...), delete pages, or undo/revert to an earlier version."
)

MAX_STEPS = 10

PROMPT = """You are the File Edit agent. You change PDF documents only by calling tools.

Documents in this conversation (use the exact filename in tool calls):
{documents}

How to work:
1. If you don't know the exact wording to change, call read_page or search_text first.
2. Edit tools need the exact text: case-sensitive and on a single line.
3. If a tool returns an error, read it and fix the call (add a page number, use
   replace_all, use the exact wording, or choose a shorter replacement). Retry at most twice
   per change, then explain the problem to the user.
4. To redact a category of information (emails, phone numbers, names), read the pages or use
   redact with a regular expression.
5. Pages are numbered from 1. Deleting pages renumbers the pages after them.
6. Never claim a change was made unless a tool confirmed it.
7. If the request is ambiguous (which document, what new text), ask one short question
   instead of editing.
8. Finish with one or two sentences describing what you changed. Do not add a separate
   summary or result list; one is appended automatically from the tool results.

The original file is always preserved automatically; each request creates a new version.
{untrusted}"""


@guarded("edit")
def edit_agent(state: AgentState) -> dict[str, Any]:
    with SessionLocal() as db:
        documents = list_documents(db, conversation_uuid(state))
        if not documents:
            return {
                "messages": [
                    AIMessage(content="There are no documents to edit yet.", name="edit")
                ]
            }
        workspace = _Workspace(db, documents)
        try:
            final_text, steps_exhausted = _run_loop(state, workspace)
            versions = workspace.commit()
        finally:
            workspace.close()

    reply = final_text or ""
    if versions:
        lines = [
            f"- **{name}** → new version **v{v.version}** ({_describe_ops(v.operations)})"
            for name, v in versions
        ]
        reply += "\n\n**Result** (originals preserved, download from the documents panel):\n"
        reply += "\n".join(lines)
    else:
        reply += "\n\nNo changes were made to any document."
    if steps_exhausted:
        reply += "\n\n⚠️ I stopped after reaching the step limit for one request."
    return {
        "messages": [AIMessage(content=reply.strip(), name="edit")],
        "tool_events": workspace.events,
    }


def _run_loop(state: AgentState, workspace: "_Workspace") -> tuple[str, bool]:
    tools = workspace.tools()
    by_name = {t.name: t for t in tools}
    model = get_chat_model().bind_tools(tools)
    messages = [
        SystemMessage(
            PROMPT.format(documents=workspace.describe(), untrusted=UNTRUSTED_CONTENT_RULE)
        ),
        *recent_history(state, 7)[:-1],
        HumanMessage(latest_user_text(state)),
    ]

    for _ in range(MAX_STEPS):
        with llm_call("planning the edit"):
            ai = model.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return ai.text, False
        for call in ai.tool_calls:
            output = workspace.run(by_name.get(call["name"]), call["name"], call["args"])
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
    return "", True


class _Workspace:
    """Per-request edit sessions (one per touched document) plus the tool definitions."""

    def __init__(self, db: Session, documents: list[Document]) -> None:
        self.db = db
        self.documents = documents
        self.sessions: dict[str, EditSession] = {}
        self.events: list[dict[str, Any]] = []

    def describe(self) -> str:
        return "\n".join(
            f"- {d.filename}: {d.latest_version.page_count} pages, "
            f"latest version v{d.latest_version.version}"
            for d in self.documents
        )

    def session(self, filename: str) -> EditSession:
        doc = self._resolve(filename)
        key = str(doc.id)
        if key not in self.sessions:
            self.sessions[key] = EditSession.open(doc)
        return self.sessions[key]

    def _resolve(self, filename: str) -> Document:
        wanted = filename.strip().lower()
        matches = [d for d in self.documents if d.filename.lower() == wanted]
        if not matches:
            names = ", ".join(d.filename for d in self.documents)
            raise EditFailedError(f"No document named '{filename}'. Available: {names}.")
        return matches[-1]

    def run(self, tool: StructuredTool | None, name: str, args: dict[str, Any]) -> str:
        event: dict[str, Any] = {"tool": name, "agent": "edit", "args": args}
        try:
            if tool is None:
                raise EditFailedError(f"Unknown tool '{name}'.")
            # Traced as a tool span in LangSmith (no-op when tracing is off).
            result = traceable(run_type="tool", name=name)(tool.func)(**args)
            event["result"] = result
            output = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except AppError as exc:
            event["error"] = exc.message
            output = f"ERROR: {exc.message}"
            if exc.details:
                output += f"\nDetails: {json.dumps(exc.details, ensure_ascii=False)}"
        except TypeError as exc:  # bad/missing arguments from the model
            event["error"] = str(exc)
            output = f"ERROR: invalid arguments for {name}: {exc}"
        except Exception:
            logger.exception("Edit tool %s crashed", name)
            event["error"] = "internal error"
            output = "ERROR: the tool failed unexpectedly."
        self.events.append(event)
        return output

    def commit(self) -> list[tuple[str, Any]]:
        created = []
        for session in self.sessions.values():
            version = session.commit(self.db)
            if version is not None:
                created.append((session.document.filename, version))
        return created

    def close(self) -> None:
        for session in self.sessions.values():
            session.close()

    def tools(self) -> list[StructuredTool]:
        def read_page(filename: str, page: int) -> str:
            """Read the text of one page (1-based) of a document."""
            text = self.session(filename).read_page(page)
            return wrap_untrusted(text or "(no text on this page)", label=f"{filename} p{page}")

        def search_text(filename: str, text: str, page: int | None = None) -> dict:
            """Find exact (case-sensitive) occurrences of text, optionally on one page."""
            matches = self.session(filename).search_text(text, page)
            return {"matches": matches, "count": len(matches)}

        def replace_text(
            filename: str,
            old_text: str,
            new_text: str,
            page: int | None = None,
            replace_all: bool = False,
        ) -> dict:
            """Replace exact text with new text. Fails if not found, or if found more than
            once unless `page` narrows it to one match or replace_all is true. Use an empty
            new_text to delete the text."""
            return self.session(filename).replace_text(
                old_text, new_text, page=page, replace_all=replace_all
            )

        def redact(
            filename: str, text: str, is_regex: bool = False, page: int | None = None
        ) -> dict:
            """Permanently black out every occurrence of text (or of a regex pattern when
            is_regex is true, e.g. emails), optionally limited to one page."""
            return self.session(filename).redact(text, page=page, is_regex=is_regex)

        def delete_pages(filename: str, pages: list[int]) -> dict:
            """Delete the given pages (1-based) from a document."""
            return self.session(filename).delete_pages(pages)

        def revert_to_version(filename: str, version: int) -> dict:
            """Undo: make the new version a copy of an earlier version (1 = original)."""
            session = self.session(filename)
            return session.revert_to(get_version(self.db, session.document.id, version))

        return [
            StructuredTool.from_function(fn)
            for fn in (read_page, search_text, replace_text, redact, delete_pages,
                       revert_to_version)
        ]


def _describe_ops(operations: list[dict[str, Any]]) -> str:
    parts = []
    for op in operations:
        kind = op["op"]
        if kind == "replace_text":
            parts.append(f"replaced '{op['old']}' → '{op['new']}' ×{op['occurrences']}")
        elif kind == "redact":
            parts.append(f"redacted {op['occurrences']} occurrence(s)")
        elif kind == "delete_pages":
            parts.append(f"deleted page(s) {', '.join(map(str, op['pages']))}")
        elif kind == "revert":
            parts.append(f"reverted to v{op['to_version']}")
    return "; ".join(parts)
