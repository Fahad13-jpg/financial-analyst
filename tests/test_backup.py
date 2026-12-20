import httpx2
import pytest

from rag import backup, gemini


def answer(text="Groq says hi", finish="stop"):
    return httpx2.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}]})


@pytest.fixture
def groq(monkeypatch):
    """Gemini's daily limit is reached, and Groq gives the replies listed by the test."""
    def used_up(system, prompt):
        raise gemini.DailyLimitReached("used up")

    replies, asked, slept = [], [], []

    def post(body):
        asked.append(body["model"])
        return replies.pop(0)

    monkeypatch.setattr(gemini, "generate", used_up)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setattr(backup, "_post", post)
    monkeypatch.setattr(backup.time, "sleep", slept.append)
    return replies, asked, slept


def test_gemini_is_used_while_it_works(groq, monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda system, prompt: "Gemini says hi")
    assert backup.generate("s", "p") == "Gemini says hi" and groq[1] == []


def test_groq_answers_when_gemini_cannot(groq):
    groq[0].append(answer())
    assert backup.generate("s", "p") == "Groq says hi"


@pytest.mark.parametrize("bad", [httpx2.Response(429), httpx2.Response(500), answer("cut of", "length")])
def test_second_model_helps_the_first(groq, bad):
    groq[0].extend([bad, answer()])
    assert backup.generate("s", "p") == "Groq says hi" and groq[1] == list(backup.MODELS)


def test_waits_for_the_limit_per_minute(groq):
    groq[0].extend([httpx2.Response(429, headers={"retry-after": "9"}), httpx2.Response(429, headers={"retry-after": "5"}), answer()])
    assert backup.generate("s", "p") == "Groq says hi" and groq[2] == [5]


def test_visitors_see_the_daily_limit_when_both_are_used_up(groq):
    groq[0].extend([httpx2.Response(429, headers={"retry-after": "800"})] * 2)
    with pytest.raises(gemini.DailyLimitReached):
        backup.generate("s", "p")


def test_works_without_a_groq_key(groq, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(gemini.DailyLimitReached):
        backup.generate("s", "p")


def test_special_characters_do_not_break_citations(groq):
    groq[0].append(answer("**66\u202f%** \u3010AMD\u202f2022, p.\u00a050\u3011"))
    assert backup.generate("s", "p") == "66 % [AMD 2022, p. 50]"
