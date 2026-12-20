import pytest

from rag import evaluate, gemini
from rag.answer import REFUSAL
from rag.chunk import Chunk
from rag.evaluate import Result, evidence_rank, grade, hit_rate, mean_reciprocal_rank, report


@pytest.fixture(autouse=True)
def temporary_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "LLM_CACHE", tmp_path)


def test_evidence_rank():
    chunks = [Chunk("BA", 43, ""), Chunk("AMD", 48, ""), Chunk("AMD", 64, "")]
    assert evidence_rank(chunks, "AMD", [[43, 48]]) == 2  # Boeing's page 43 does not count
    assert evidence_rank(chunks, "AMD", [[48], [64]]) == 3  # needs both pages
    assert evidence_rank(chunks, "AMD", [[48], [99]]) is None


def test_scores():
    ranks = [1, 2, None, 4]
    assert hit_rate(ranks) == 0.75
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_refusals_are_graded_without_the_judge(monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda *a: pytest.fail("judge should not be called"))
    assert grade({"answer": None}, REFUSAL)[0] is True
    assert grade({"answer": None}, "Pizza")[0] is False
    assert grade({"answer": "1970"}, REFUSAL)[0] is False


@pytest.mark.parametrize("verdict, expected", [("CORRECT\nMatches.", True), ("**WRONG**\nNo.", False)])
def test_judge_verdicts(monkeypatch, verdict, expected):
    monkeypatch.setattr(gemini, "generate", lambda *a: verdict)
    assert grade({"question": "q", "answer": "a"}, "b")[0] is expected


def test_replies_are_reused_but_unreadable_verdicts_are_not(monkeypatch):
    replies = iter(["Maybe?", "CORRECT\nYes."])
    monkeypatch.setattr(gemini, "generate", lambda *a: next(replies))
    question = {"question": "q", "answer": "a"}
    with pytest.raises(ValueError):
        grade(question, "b")
    assert grade(question, "b") == (True, "Yes.")
    assert grade(question, "b") == (True, "Yes.")  # a third call would raise StopIteration


def test_report_shows_ungraded_questions():
    question = {"id": "x", "answer": "a"}
    text = report([Result(question, 1, "a", True), Result(question, None, note="NOT GRADED: 429")])
    assert "1/1" in text and "WARNING: 1 not graded" in text
