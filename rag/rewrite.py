"""Turn a question into better searches.

"What is the quick ratio?" shares no words with the balance sheet that answers it. The model
knows which statement to look in, so it suggests what to search for. It never answers here.
"""
import re
from typing import Callable

SYSTEM = """You plan searches in a company's annual report (Form 10-K).
Write up to 3 short search queries that would find the pages needed to answer the question.
- Use the words the report itself would use: statement names, line items, section headings.
- If the answer must be calculated, write one query for each statement that holds the numbers.
- Do not answer the question, and do not include the company name or the year.
Reply with one query per line and nothing else."""


def search_queries(question: str, generate: Callable[[str, str], str]) -> list[str]:
    lines = [line.strip(" -*\"'") for line in generate(SYSTEM, question).splitlines()]
    return [line for line in lines if line][:3]


def named_reports(question: str, documents: list[dict]) -> list[str]:
    """The reports whose company is mentioned in the question."""
    text = question.lower()
    return [
        document["id"]
        for document in documents
        if any(re.search(rf"\b{re.escape(name)}\b", text) for name in document["names"])
    ]
