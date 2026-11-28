"""RAGAS (LLM-as-judge) metrics for the RAG answers produced by `evals.run`.

    uv run python -m evals.run --only rag      # produce answers + retrieved contexts
    uv run --group eval python -m evals.ragas_eval

Scores the answerable RAG cases from evals/results/latest.json with:
- faithfulness: are the answer's claims supported by the retrieved contexts?
- answer relevancy: does the answer address the question?
- context precision (without reference): are the retrieved chunks useful for the answer?

Caveat: the judge is the same model family as the generator, which can inflate scores;
treat these as a complement to the deterministic checks in evals/run.py.
"""

import asyncio
import json
import re
import sys
from datetime import UTC, datetime
from statistics import mean
from typing import Any

from google import genai
from ragas.embeddings import GoogleEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    Faithfulness,
)

from app.core.config import get_settings
from evals.run import REPORT_PATH, RESULTS_PATH, ROOT, cell

RAGAS_PATH = ROOT / "evals" / "results" / "ragas.json"
START, END = "<!-- ragas:start -->", "<!-- ragas:end -->"
CONCURRENCY = 2


def build_metrics() -> dict[str, Any]:
    settings = get_settings()
    client = genai.Client(api_key=settings.google_api_key)
    llm = llm_factory(settings.llm_model, provider="google", client=client)
    embeddings = GoogleEmbeddings(client=client, model=settings.embedding_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithoutReference(llm=llm),
    }


def clean_answer(answer: str) -> str:
    """Drop the appended source list and citation markers; judge the prose only."""
    answer = answer.split("**Sources:**")[0]
    return re.sub(r"\[\d+\]", "", answer).strip()


async def score_row(row: dict[str, Any], metrics: dict[str, Any], gate: asyncio.Semaphore):
    sample = {
        "user_input": row["question"],
        "response": clean_answer(row["answer"]),
        "retrieved_contexts": row["contexts"],
    }
    scores: dict[str, float | None] = {}
    async with gate:
        for name, metric in metrics.items():
            kwargs = sample if name != "answer_relevancy" else {
                k: sample[k] for k in ("user_input", "response")
            }
            try:
                scores[name] = round(float((await metric.ascore(**kwargs)).value), 3)
            except Exception as exc:  # one failed judgement shouldn't sink the run
                print(f"  {name} failed for {row['question']!r}: {exc}", file=sys.stderr)
                scores[name] = None
    print(f"  ragas {row['question'][:60]!r}: {scores}")
    return {"question": row["question"], **scores}


def write_section(rows: list[dict[str, Any]], averages: dict[str, float | None], meta: dict) -> None:
    lines = [
        START,
        "## RAGAS (LLM-as-judge)",
        "",
        f"Run: {meta['timestamp']} · judge `{meta['judge']}` · {len(rows)} answerable RAG cases · "
        "reproduce with `uv run --group eval python -m evals.ragas_eval`",
        "",
        "| Metric | Mean score |",
        "|---|---|",
        *[f"| {name.replace('_', ' ').capitalize()} | **{avg:.2f}** |" if avg is not None
          else f"| {name} | n/a |" for name, avg in averages.items()],
        "",
        "| Question | Faithfulness | Answer relevancy | Context precision |",
        "|---|---|---|---|",
        *[f"| {cell(r['question'], 90)} | {r['faithfulness']} | {r['answer_relevancy']} | "
          f"{r['context_precision']} |" for r in rows],
        "",
        "The judge is the same model family as the generator, which can inflate scores; these "
        "complement, not replace, the deterministic checks above. Context precision is "
        "naturally lower when top-k retrieval returns extra chunks the answer didn't need.",
        END,
    ]
    report = REPORT_PATH.read_text(encoding="utf-8")
    section = "\n".join(lines)
    if START in report:
        report = re.sub(f"{START}.*?{END}", lambda _: section, report, flags=re.S)
    else:
        report = report.replace("## Caveats", f"{section}\n\n## Caveats")
    REPORT_PATH.write_text(report, encoding="utf-8")


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    rows = [r for r in data["results"].get("rag", []) if r["answerable"] and r["contexts"]]
    if not rows:
        raise SystemExit("No RAG results found; run `python -m evals.run --only rag` first.")

    metrics = build_metrics()
    gate = asyncio.Semaphore(CONCURRENCY)
    scored = await asyncio.gather(*(score_row(r, metrics, gate) for r in rows))

    averages = {
        name: round(mean(v for r in scored if (v := r[name]) is not None), 3)
        if any(r[name] is not None for r in scored) else None
        for name in metrics
    }
    meta = {
        "timestamp": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "judge": get_settings().llm_model,
    }
    RAGAS_PATH.write_text(
        json.dumps({"meta": meta, "averages": averages, "results": scored}, indent=2),
        encoding="utf-8",
    )
    write_section(scored, averages, meta)
    print(f"\nAverages: {averages}\nUpdated {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
