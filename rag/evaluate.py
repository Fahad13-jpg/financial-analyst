"""EVALUATE: give the RAG an exam, with separate marks for retrieval and generation."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rag import gemini
from rag.answer import REFUSAL
from rag.chunk import Chunk
from rag.pipeline import DATA, Pipeline

LLM_CACHE = DATA / "index" / "llm_cache"

JUDGE = """You grade a student's answer about a company filing against a reference answer.
Mark it CORRECT if it agrees with the reference on the facts the question asks for.
Different wording, rounding and extra detail are fine. Mark it WRONG if a key fact is
missing or different, or if it refuses to answer.
Reply with CORRECT or WRONG on the first line, then one short sentence explaining why."""


def cached_generate(
    system: str,
    prompt: str,
    model: str = gemini.CHAT_MODEL,
    accept: Callable[[str], bool] = lambda text: True,
) -> str:
    """Reuse the saved reply when nothing changed: the free tier allows few calls per day."""
    key = hashlib.sha256(json.dumps([model, system, prompt]).encode()).hexdigest()
    file = LLM_CACHE / f"{key}.txt"
    if file.exists():
        return file.read_text(encoding="utf-8")
    text = gemini.generate(system, prompt, model)
    if accept(text):
        LLM_CACHE.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return text


def read_verdict(text: str) -> tuple[str, str]:
    word, _, reason = text.strip().partition("\n")
    return word.strip(" *.").upper(), reason.strip()


def is_verdict(text: str) -> bool:
    return read_verdict(text)[0] in ("CORRECT", "WRONG")


@dataclass
class Result:
    question: dict
    rank: int | None  # how many chunks we must read to have all the evidence; None = missed
    answer: str | None = None
    correct: bool | None = None  # None = not graded
    note: str = ""


def load_questions(folder: Path) -> list[dict]:
    return [
        json.loads(line)
        for file in sorted(folder.glob("*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def evidence_rank(chunks: list[Chunk], doc: str, evidence: list[list[int]]) -> int | None:
    """`evidence` is a list of needs; each need is met by any one of its pages.

    [[43, 48]] = page 43 or 48 is enough. [[62], [64]] = pages 62 and 64 are both required.
    """
    needs = [set(pages) for pages in evidence]
    for rank, chunk in enumerate(chunks, start=1):
        if chunk.doc == doc:
            needs = [pages for pages in needs if chunk.page not in pages]
        if not needs:
            return rank
    return None


def hit_rate(ranks: list[int | None]) -> float:
    return sum(rank is not None for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    return sum(1 / rank if rank else 0 for rank in ranks) / len(ranks)


def grade(question: dict, answer: str) -> tuple[bool, str]:
    refused = REFUSAL in answer
    if question["answer"] is None:  # the reports cannot answer this one: refusing is right
        return refused, "refused" if refused else "should have refused"
    if refused:
        return False, "refused, but the report has the answer"
    verdict = cached_generate(
        JUDGE,
        f"Question: {question['question']}\nReference: {question['answer']}\nStudent: {answer}",
        gemini.JUDGE_MODEL,
        accept=is_verdict,
    )
    if not is_verdict(verdict):
        raise ValueError(f"unreadable verdict: {verdict[:80]}")
    word, reason = read_verdict(verdict)
    return word == "CORRECT", reason


def retrieval_ranks(pipeline: Pipeline, questions: list[dict], mode: str) -> list[int | None]:
    k = 5 if mode == "planned" else 10  # planned searches bring their own extra chunks
    return [
        evidence_rank(
            pipeline.search(q["question"], k, mode, generate=cached_generate)[:10], q["doc"], q["evidence"]
        )
        for q in questions
        if q["answer"] is not None
    ]


def compare_modes(pipeline: Pipeline, questions: list[dict], modes: tuple[str, ...]) -> str:
    """The table that shows what each technique adds."""
    lines = [f"{'search':<9} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'hit@10':>7} {'MRR@10':>7}"]
    for mode in modes:
        ranks = retrieval_ranks(pipeline, questions, mode)
        hits = [hit_rate([rank if rank and rank <= k else None for rank in ranks]) for k in (1, 3, 5, 10)]
        lines.append(
            f"{mode:<9} {hits[0]:>6.0%} {hits[1]:>6.0%} {hits[2]:>6.0%} {hits[3]:>7.0%} "
            f"{mean_reciprocal_rank(ranks):>7.2f}"
        )
    lines.append(f"({len(ranks)} answerable questions)")
    return "\n".join(lines)


def check(question: dict, pipeline: Pipeline, k: int, mode: str) -> Result:
    result = Result(question, None)
    try:
        reply = pipeline.ask(question["question"], k, mode, generate=cached_generate)
        result.answer = reply.text
        if question["answer"] is not None:
            result.rank = evidence_rank(reply.chunks, question["doc"], question["evidence"])
        result.correct, result.note = grade(question, reply.text)
        if reply.unsupported:
            result.note += f" [cites pages not retrieved: {reply.unsupported}]"
    except (gemini.GeminiUnavailable, ValueError) as error:
        result.note = f"NOT GRADED: {str(error)[:120]}"
    return result


def run(questions: list[dict], pipeline: Pipeline, k: int, mode: str) -> list[Result]:
    gemini.client()  # create it once, before several threads need it
    with ThreadPoolExecutor(max_workers=2) as pool:  # most of the time is waiting for Gemini
        return list(pool.map(lambda q: check(q, pipeline, k, mode), questions))


def save_answers(results: list[Result], path: Path) -> None:
    """Keep the full answers, because reading them is how you learn why one failed."""
    rows = [
        {
            "id": r.question["id"],
            "question": r.question["question"],
            "reference": r.question["answer"],
            "answer": r.answer,
            "evidence_rank": r.rank,
            "correct": r.correct,
            "note": r.note,
        }
        for r in results
    ]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def report(results: list[Result]) -> str:
    lines = []
    for r in results:
        place = "unanswerable" if r.question["answer"] is None else f"rank {r.rank}" if r.rank else "MISSED"
        mark = {True: "ok", False: "FAIL", None: "-"}[r.correct]
        lines.append(f"{r.question['id']:<16} {place:<13} {mark:<5} {r.note}")
    lines.append("")
    answerable = [r for r in results if r.question["answer"] is not None]
    unanswerable = [r for r in results if r.question["answer"] is None]
    for label, group in (("Correct answers", answerable), ("Correct refusals", unanswerable)):
        graded = [r for r in group if r.correct is not None]
        if graded:
            lines.append(f"{label}: {sum(r.correct for r in graded)}/{len(graded)}")
    ungraded = sum(r.note.startswith("NOT GRADED") for r in results)
    if ungraded:
        lines.append(f"WARNING: {ungraded} not graded, so the answer scores are incomplete")
    return "\n".join(lines)
