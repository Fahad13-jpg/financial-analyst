import pytest
from fastapi.testclient import TestClient

import app as web
from rag.chunk import Chunk
from rag.gemini import DailyLimitReached, GeminiUnavailable
from rag.pipeline import Answer


class FakePipeline:
    documents = [{"id": "AMD", "label": "AMD 2022", "title": "t"}]
    labels = {"AMD": "AMD 2022"}
    error = None

    def ask(self, question, doc=None):
        if self.error:
            raise self.error
        chunks = [Chunk("AMD", 12, "a"), Chunk("AMD", 13, "b")]
        return Answer("Up [AMD 2022, p. 12].", chunks, [])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "Pipeline", FakePipeline)
    web.recent.clear()
    with TestClient(web.app) as client:
        yield client


def test_answer_marks_cited_sources(client):
    body = client.post("/api/ask", json={"question": "What happened?"}).json()
    assert [source["cited"] for source in body["sources"]] == [True, False]


def test_bad_requests(client):
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422
    assert client.post("/api/ask", json={"question": "hello", "doc": "nope"}).status_code == 404


def test_visitor_limit(client):
    codes = [client.post("/api/ask", json={"question": "hello"}).status_code for _ in range(9)]
    assert codes == [200] * 8 + [429]


def test_quota_message_is_friendly(client, monkeypatch):
    monkeypatch.setattr(FakePipeline, "error", DailyLimitReached("secret detail"))
    reply = client.post("/api/ask", json={"question": "hello"})
    assert reply.status_code == 503 and "secret" not in reply.text


def test_page_and_documents(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/documents").json() == [{"id": "AMD", "label": "AMD 2022"}]


def test_lost_connection_is_not_a_crash(client, monkeypatch):
    monkeypatch.setattr(FakePipeline, "error", GeminiUnavailable("connection lost"))
    assert client.post("/api/ask", json={"question": "hello"}).status_code == 502


@pytest.mark.parametrize("on_vercel, last", [(True, 200), (False, 429)])
def test_limit_is_per_visitor_behind_the_proxy(client, monkeypatch, on_vercel, last):
    monkeypatch.setenv("VERCEL", "1" if on_vercel else "")
    for _ in range(8):
        client.post("/api/ask", json={"question": "hello"}, headers={"x-real-ip": "1.1.1.1"})
    other = client.post("/api/ask", json={"question": "hello"}, headers={"x-real-ip": "2.2.2.2"})
    assert other.status_code == last
