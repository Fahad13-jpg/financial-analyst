import time
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest
from google.genai import errors

from rag import gemini


def test_threads_share_one_client(monkeypatch):
    made = []

    def slow_client(api_key, http_options):
        time.sleep(0.05)
        made.append(api_key)
        return object()

    monkeypatch.setattr(gemini, "_client", None)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(gemini.genai, "Client", slow_client)
    with ThreadPoolExecutor(4) as pool:
        clients = set(pool.map(lambda _: gemini.client(), range(4)))
    assert len(made) == len(clients) == 1


@pytest.mark.parametrize(
    "error, tries, raised",
    [
        (httpx2.RemoteProtocolError("dropped"), 3, "GeminiUnavailable"),
        (errors.APIError(503, {"error": {"message": "busy"}}), 3, "GeminiUnavailable"),
        (errors.APIError(400, {"error": {"message": "bad"}}), 1, "GeminiUnavailable"),
        (errors.APIError(429, {"error": {"message": "PerDay limit"}}), 1, "DailyLimitReached"),
    ],
)
def test_only_temporary_problems_are_retried(monkeypatch, error, tries, raised):
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    calls = []

    def fail():
        calls.append(1)
        raise error

    with pytest.raises(gemini.GeminiUnavailable) as caught:
        gemini._retry(fail, attempts=3)
    assert len(calls) == tries and type(caught.value).__name__ == raised


def test_missing_key_does_not_stop_the_server(monkeypatch):
    monkeypatch.setattr(gemini, "_client", None)
    monkeypatch.setattr(gemini, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gemini.GeminiUnavailable):
        gemini.client()
