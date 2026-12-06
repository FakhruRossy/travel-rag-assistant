import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag import pipeline
from app.rag.errors import LLMQuotaError, LLMUnavailableError, RetrievalDBError

client = TestClient(app)


@pytest.fixture
def answer(monkeypatch):
    monkeypatch.setattr(pipeline, "ask", lambda q: pipeline.RagResult(answer="ok"))


def post(headers=None, question="harga bali"):
    return client.post("/chat", json={"question": question}, headers=headers or {})


def test_chat_ok_and_validation(answer):
    assert post().json() == {"answer": "ok", "sources": [], "model": None, "cached": False}
    assert post(question="   ").status_code == 422


@pytest.mark.parametrize("error,status", [(RetrievalDBError, 503), (LLMQuotaError, 429), (LLMUnavailableError, 502)])
def test_error_codes(monkeypatch, error, status):
    def boom(q):
        raise error("x")

    monkeypatch.setattr(pipeline, "ask", boom)
    assert post().status_code == status


def test_per_ip_limit_ignores_forged_xff(answer, settings):
    settings(RATE_LIMIT_PER_MINUTE=1, TRUSTED_PROXY_HOPS=1)
    assert post({"x-forwarded-for": "1.1.1.1, 9.9.9.9"}).status_code == 200
    assert post({"x-forwarded-for": "2.2.2.2, 9.9.9.9"}).status_code == 429
    assert post({"x-forwarded-for": "2.2.2.2, 8.8.8.8"}).status_code == 200


def test_platform_ip_header(answer, settings):
    settings(RATE_LIMIT_PER_MINUTE=1, CLIENT_IP_HEADER="x-real-ip")
    assert post({"x-real-ip": "1.1.1.1"}).status_code == 200
    assert post({"x-real-ip": "2.2.2.2"}).status_code == 200
    assert post({"x-real-ip": "1.1.1.1"}).status_code == 429


def test_daily_limit_is_global(answer, settings):
    settings(RATE_LIMIT_PER_DAY=1, CLIENT_IP_HEADER="x-real-ip")
    assert post({"x-real-ip": "1.1.1.1"}).status_code == 200
    r = post({"x-real-ip": "2.2.2.2"})
    assert r.status_code == 429 and "harian" in r.json()["detail"]
