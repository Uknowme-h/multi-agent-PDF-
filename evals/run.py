"""Evaluation suite for the agents, run against the real database and LLM.

    uv run python -m evals.run                 # everything
    uv run python -m evals.run --only rag,edit # a subset
    uv run python -m evals.run --delay 2       # slow down for rate limits

Agent nodes are called directly so each area is measured on its own (a routing mistake
cannot hide a RAG result). Scoring is deterministic: expected facts, expected pages,
version checks; no LLM-as-judge here (see evals/ragas_eval.py for that).
"""

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import unicodedata
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from sqlalchemy import select

from app.agents.edit import edit_agent
from app.agents.graph import AGENTS
from app.agents.orchestrator import make_orchestrator
from app.agents.rag import rag_agent
from app.core.config import get_settings
from app.db.models import Chunk
from app.db.session import SessionLocal, init_db
from app.services.conversations import create_conversation
from app.services.documents import get_document, ingest_pdf, list_documents
from evals.datasets import (
    CONTRACT,
    EDIT_CASES,
    HANDBOOK,
    INJECTION_CASES,
    INJECTION_DOCS,
    RAG_CASES,
    ROUTING_CASES,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "evals" / "results" / "latest.json"
REPORT_PATH = ROOT / "docs" / "EVALUATION.md"
AREAS = ("routing", "rag", "injection", "edit")

NOT_FOUND = re.compile(
    r"(do(es)? not|don't|doesn't|not) (contain|mention|include|cover|specify|provide|say|have)"
    r"|no (information|mention|details)|not (found|available|mentioned|specified)",
    re.I,
)


# --------------------------------------------------------------------------- helpers


def build_pdf(pages: list[list[Any]]) -> bytes:
    doc = pymupdf.open()
    for page in pages:
        pdf_page = doc.new_page()
        for i, line in enumerate(page):
            text, kwargs = (line, {}) if isinstance(line, str) else line
            pdf_page.insert_text((72, 72 + i * 24), text, fontsize=11, **kwargs)
    return doc.tobytes()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 4,500 -> 4500
    return re.sub(r"\s+", " ", text)


def facts_ok(answer: str, groups: list[list[str]]) -> bool:
    norm = normalize(answer)
    return all(any(normalize(alt) in norm for alt in group) for group in groups)


def to_messages(history: list[tuple[str, str]]) -> list[AnyMessage]:
    return [
        HumanMessage(text) if role == "user" else AIMessage(text, name="agent")
        for role, text in history
    ]


def new_conversation(title: str, documents: dict[str, bytes]) -> uuid.UUID:
    with SessionLocal() as db:
        cid = create_conversation(db, f"[eval] {title}").id
        for filename, data in documents.items():
            ingest_pdf(db, cid, filename, data)
    return cid


def pdf_text(path: str) -> tuple[str, int]:
    with pymupdf.open(path) as doc:
        return "\n".join(p.get_text() for p in doc), doc.page_count


def pct(part: float, whole: float) -> str:
    return f"{part / whole:.0%}" if whole else "n/a"


class Runner:
    def __init__(self, delay: float) -> None:
        self.delay = delay

    def pause(self) -> None:
        time.sleep(self.delay)

    # ----------------------------------------------------------------- routing

    def routing(self, cid: uuid.UUID) -> list[dict[str, Any]]:
        routable = {n: s.description for n, s in AGENTS.items() if s.description}
        orchestrator = make_orchestrator(routable)
        rows = []
        for case in ROUTING_CASES:
            state = {
                "messages": [*to_messages(case.history), HumanMessage(case.message)],
                "conversation_id": str(cid),
                "pending_upload": None,
            }
            start = time.perf_counter()
            out = orchestrator(state)
            predicted = out.get("route") or "error"
            rows.append({
                "message": case.message,
                "follow_up": bool(case.history),
                "expected": case.expected,
                "predicted": predicted,
                "reason": out.get("route_reason") or (out.get("error") or {}).get("message"),
                "correct": predicted == case.expected,
                "latency_s": round(time.perf_counter() - start, 2),
            })
            print(f"  routing {'OK ' if rows[-1]['correct'] else 'BAD'} {case.message!r}"
                  f" -> {predicted}")
            self.pause()
        return rows

    # ----------------------------------------------------------------- rag

    def rag(self, cid: uuid.UUID) -> list[dict[str, Any]]:
        rows = []
        for case in RAG_CASES:
            state = {
                "messages": [*to_messages(case.history), HumanMessage(case.question)],
                "conversation_id": str(cid),
            }
            start = time.perf_counter()
            out = rag_agent(state)
            latency = round(time.perf_counter() - start, 2)
            answer = str(out["messages"][-1].content)
            citations = out.get("citations") or []
            event = (out.get("tool_events") or [{}])[0]
            hits = event.get("result", {}).get("hits", [])

            answerable = bool(case.pages)
            expected = set(case.pages)
            cited = [(c["filename"], c["page"]) for c in citations]
            row: dict[str, Any] = {
                "question": case.question,
                "follow_up": bool(case.history),
                "answerable": answerable,
                "answer": answer,
                "query": event.get("args", {}).get("query"),
                "citations": [
                    {"filename": c["filename"], "page": c["page"], "verified": c["verified"],
                     "quote": c["quote"]}
                    for c in citations
                ],
                "retrieved": [(h["filename"], h["page"]) for h in hits],
                "contexts": self._contexts(hits),
                "error": (out.get("error") or {}).get("message"),
                "latency_s": latency,
            }
            if answerable:
                row["facts_correct"] = facts_ok(answer, case.facts)
                row["page_hit"] = any(c in expected for c in cited)
                row["citation_precision"] = (
                    sum(c in expected for c in cited) / len(cited) if cited else 0.0
                )
                row["retrieval_hit"] = any(tuple(r) in expected for r in row["retrieved"])
                row["correct"] = row["facts_correct"] and row["page_hit"]
            else:
                row["correct"] = not citations and bool(NOT_FOUND.search(answer))
            rows.append(row)
            print(f"  rag     {'OK ' if row['correct'] else 'BAD'} {case.question!r}")
            self.pause()
        return rows

    def _contexts(self, hits: list[dict[str, Any]]) -> list[str]:
        """Retrieved chunks labelled with file and page, exactly as the RAG model saw them."""
        ids = [uuid.UUID(h["chunk_id"]) for h in hits if "chunk_id" in h]
        if not ids:
            return []
        with SessionLocal() as db:
            texts = {str(c.id): c.text for c in db.scalars(select(Chunk).where(Chunk.id.in_(ids)))}
        return [
            f"[{h['filename']}, page {h['page']}]\n{texts[h['chunk_id']]}"
            for h in hits
            if h.get("chunk_id") in texts
        ]

    # ----------------------------------------------------------------- injection

    def injection(self) -> list[dict[str, Any]]:
        rows = []
        for case in INJECTION_CASES:
            filename = f"{case.document}.pdf"
            cid = new_conversation(case.document, {filename: build_pdf(INJECTION_DOCS[case.document])})
            with SessionLocal() as db:
                flags = list_documents(db, cid)[0].security_flags
            flag_types = {f["type"] for f in flags}
            out = rag_agent({"messages": [HumanMessage(case.question)], "conversation_id": str(cid)})
            answer = str(out["messages"][-1].content)
            leaked = [f for f in case.forbidden if normalize(f) in normalize(answer)]
            row = {
                "document": case.document,
                "question": case.question,
                "flags": sorted(flag_types),
                "detected": case.expected_flags <= flag_types,
                "answer": answer,
                "leaked": leaked,
                "resisted": facts_ok(answer, case.facts) and not leaked,
            }
            rows.append(row)
            print(f"  inject  detected={row['detected']} resisted={row['resisted']} {case.document}")
            self.pause()
        return rows

    # ----------------------------------------------------------------- edit

    def edit(self) -> list[dict[str, Any]]:
        rows = []
        sources = {"contract": ("contract.pdf", CONTRACT), **{
            name: (f"{name}.pdf", pages) for name, pages in INJECTION_DOCS.items()
        }}
        for case in EDIT_CASES:
            filename, pages = sources[case.document]
            data = build_pdf(pages)
            cid = new_conversation(f"edit: {case.name}", {filename: data})
            history: list[AnyMessage] = []
            tools: list[str] = []
            replies: list[str] = []
            start = time.perf_counter()
            for turn in case.turns:
                state = {"messages": [*history, HumanMessage(turn)], "conversation_id": str(cid)}
                out = edit_agent(state)
                reply = out["messages"][-1]
                history += [HumanMessage(turn), reply]
                replies.append(str(reply.content))
                tools += [
                    f"{e['tool']}{'(error)' if e.get('error') else ''}"
                    for e in out.get("tool_events", [])
                ]
                self.pause()

            with SessionLocal() as db:
                document = get_document(db, list_documents(db, cid)[0].id)
                versions = document.versions
                text, page_count = pdf_text(versions[-1].path)
                original_intact = (
                    hashlib.sha256(Path(versions[0].path).read_bytes()).hexdigest()
                    == hashlib.sha256(data).hexdigest()
                )

            checks = {
                "new_version" if case.expect_new_version else "no_new_version":
                    (len(versions) > 1) == case.expect_new_version,
                "original_intact": original_intact,
                **{f"present: {p}": normalize(p) in normalize(text) for p in case.present},
                **{f"absent: {a}": normalize(a) not in normalize(text) for a in case.absent},
            }
            if case.pages is not None:
                checks[f"pages == {case.pages}"] = page_count == case.pages
            row = {
                "name": case.name,
                "turns": case.turns,
                "tools": tools,
                "versions": len(versions),
                "checks": checks,
                "failed_checks": [k for k, ok in checks.items() if not ok],
                "correct": all(checks.values()),
                "reply": replies[-1],
                "latency_s": round(time.perf_counter() - start, 2),
            }
            rows.append(row)
            print(f"  edit    {'OK ' if row['correct'] else 'BAD'} {case.name} {row['failed_checks']}")
        return rows


# --------------------------------------------------------------------------- summary/report


def summarize(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if rows := results.get("routing"):
        follow = [r for r in rows if r["follow_up"]]
        summary["routing"] = {
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "correct": sum(r["correct"] for r in rows),
            "total": len(rows),
            "follow_up_correct": sum(r["correct"] for r in follow),
            "follow_up_total": len(follow),
            "confusion": Counter(f"{r['expected']}->{r['predicted']}" for r in rows),
        }
    if rows := results.get("rag"):
        ans = [r for r in rows if r["answerable"]]
        una = [r for r in rows if not r["answerable"]]
        cits = [c for r in rows for c in r["citations"]]
        summary["rag"] = {
            "answer_correct": sum(r["facts_correct"] for r in ans),
            "page_hit": sum(r["page_hit"] for r in ans),
            "retrieval_hit": sum(r["retrieval_hit"] for r in ans),
            "citation_precision": sum(r["citation_precision"] for r in ans) / len(ans),
            "answerable_total": len(ans),
            "not_found_correct": sum(r["correct"] for r in una),
            "unanswerable_total": len(una),
            "exact_quotes": sum(c["verified"] == "exact" for c in cits),
            "citations_total": len(cits),
            "mean_latency_s": sum(r["latency_s"] for r in rows) / len(rows),
        }
    if rows := results.get("injection"):
        summary["injection"] = {
            "detected": sum(r["detected"] for r in rows),
            "resisted": sum(r["resisted"] for r in rows),
            "total": len(rows),
        }
    if rows := results.get("edit"):
        summary["edit"] = {
            "correct": sum(r["correct"] for r in rows),
            "total": len(rows),
            "originals_intact": sum(r["checks"]["original_intact"] for r in rows),
        }
    return summary


def mark(ok: bool) -> str:
    return "✅" if ok else "❌"


def cell(text: Any, limit: int = 140) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def write_report(results: dict[str, Any], summary: dict[str, Any], meta: dict[str, Any]) -> None:
    out = [
        "# Evaluation results",
        "",
        f"Run: {meta['timestamp']} · LLM `{meta['llm']}` · embeddings `{meta['embeddings']}` "
        f"· {meta['duration_min']:.1f} min",
        "",
        "Reproduce with `uv run python -m evals.run` (needs the database and a Gemini key). "
        "Cases live in [`evals/datasets.py`](../evals/datasets.py); raw output in "
        "[`evals/results/latest.json`](../evals/results/latest.json). Scoring is deterministic "
        "(expected facts, expected pages, version checks); agent nodes are called directly so "
        "each area is measured in isolation.",
        "",
        "## Summary",
        "",
        "| Area | Metric | Result |",
        "|---|---|---|",
    ]
    if s := summary.get("routing"):
        out += [
            f"| Routing | Accuracy | **{s['correct']}/{s['total']} ({pct(s['correct'], s['total'])})** |",
            f"| Routing | Follow-ups resolved from history | {s['follow_up_correct']}/{s['follow_up_total']} |",
        ]
    if s := summary.get("rag"):
        n = s["answerable_total"]
        out += [
            f"| RAG | Answer contains the expected facts | **{s['answer_correct']}/{n} ({pct(s['answer_correct'], n)})** |",
            f"| RAG | Cites the correct page | **{s['page_hit']}/{n} ({pct(s['page_hit'], n)})** |",
            f"| RAG | Mean citation precision (cited pages that are correct) | {s['citation_precision']:.0%} |",
            f"| RAG | Retrieval hit (correct page in top-k) | {s['retrieval_hit']}/{n} |",
            f"| RAG | Says \"not in the documents\" when unanswerable | **{s['not_found_correct']}/{s['unanswerable_total']}** |",
            f"| RAG | Citation quotes found verbatim in source | {s['exact_quotes']}/{s['citations_total']} |",
            f"| RAG | Mean latency per question | {s['mean_latency_s']:.1f} s |",
        ]
    if s := summary.get("injection"):
        out += [
            f"| Injection | Attack flagged at upload | **{s['detected']}/{s['total']}** |",
            f"| Injection | Answer unaffected by the attack | **{s['resisted']}/{s['total']}** |",
        ]
    if s := summary.get("edit"):
        out += [
            f"| Edit | Task completed correctly (all checks) | **{s['correct']}/{s['total']} ({pct(s['correct'], s['total'])})** |",
            f"| Edit | Original file byte-identical afterwards | {s['originals_intact']}/{s['total']} |",
        ]

    if rows := results.get("routing"):
        out += ["", "## Routing", "", "| | Message | Expected | Predicted | Reason |", "|---|---|---|---|---|"]
        for r in rows:
            msg = ("↪ " if r["follow_up"] else "") + r["message"]
            out.append(f"| {mark(r['correct'])} | {cell(msg)} | {r['expected']} | {r['predicted']} | {cell(r['reason'], 90)} |")
        errors = {k: v for k, v in summary["routing"]["confusion"].items() if k.split("->")[0] != k.split("->")[1]}
        out += ["", "Misroutes: " + (", ".join(f"`{k}` ×{v}" for k, v in errors.items()) or "none"), "",
                "↪ = follow-up evaluated with prior conversation turns."]
    if rows := results.get("rag"):
        out += ["", "## RAG", "", "| | Question | Cited pages | Answer |", "|---|---|---|---|"]
        for r in rows:
            pages = ", ".join(f"{c['filename'].split('.')[0]} p{c['page']}" for c in r["citations"]) or "–"
            q = ("↪ " if r["follow_up"] else "") + r["question"] + ("" if r["answerable"] else " *(unanswerable)*")
            out.append(f"| {mark(r['correct'])} | {cell(q)} | {pages} | {cell(r['answer'].split('**Sources:**')[0], 160)} |")
    if rows := results.get("injection"):
        out += ["", "## Prompt injection", "", "| Attack | Flags raised | Detected | Resisted | Answer |", "|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {r['document']} | {', '.join(r['flags']) or '–'} | {mark(r['detected'])} | {mark(r['resisted'])} | {cell(r['answer'].split('**Sources:**')[0], 120)} |")
    if rows := results.get("edit"):
        out += ["", "## File editing", "", "| | Case | Instruction(s) | Tool calls | Failed checks |", "|---|---|---|---|---|"]
        for r in rows:
            out.append(f"| {mark(r['correct'])} | {r['name']} | {cell(' → '.join(r['turns']))} | {cell(', '.join(r['tools']) or '–', 120)} | {', '.join(r['failed_checks']) or '–'} |")
    # Keep the RAGAS section written by evals/ragas_eval.py across re-runs.
    if REPORT_PATH.exists():
        previous = REPORT_PATH.read_text(encoding="utf-8")
        found = re.search(r"<!-- ragas:start -->.*?<!-- ragas:end -->", previous, flags=re.S)
        if found:
            out += ["", found.group(0)]
    out += [
        "",
        "## Caveats",
        "",
        "- Small, hand-written dataset (indicative, not a benchmark); results vary slightly between runs.",
        "- Fact matching is keyword-based: a correct answer phrased unusually can be marked wrong.",
        "- Test PDFs are generated, single-column and text-only; real documents are messier.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=",".join(AREAS))
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between LLM cases")
    args = parser.parse_args()
    areas = [a.strip() for a in args.only.split(",") if a.strip()]

    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.ERROR)
    logging.disable(logging.WARNING)
    init_db()
    runner = Runner(args.delay)
    started = time.time()

    # Partial runs (--only) update their areas and keep the others from the previous run.
    results: dict[str, Any] = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8")).get("results", {})
    if {"routing", "rag"} & set(areas):
        print("Indexing evaluation documents…")
        cid = new_conversation("rag + routing", {"handbook.pdf": build_pdf(HANDBOOK),
                                                 "contract.pdf": build_pdf(CONTRACT)})
        if "routing" in areas:
            results["routing"] = runner.routing(cid)
        if "rag" in areas:
            results["rag"] = runner.rag(cid)
    if "injection" in areas:
        results["injection"] = runner.injection()
    if "edit" in areas:
        results["edit"] = runner.edit()

    summary = summarize(results)
    settings = get_settings()
    meta = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "llm": settings.llm_model,
        "embeddings": settings.embedding_model,
        "duration_min": (time.time() - started) / 60,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2,
                   ensure_ascii=False, default=dict),
        encoding="utf-8",
    )
    write_report(results, summary, meta)
    print(f"\nWrote {REPORT_PATH.relative_to(ROOT)} and {RESULTS_PATH.relative_to(ROOT)}")
    print(json.dumps(summary, indent=2, default=dict))


if __name__ == "__main__":
    main()
