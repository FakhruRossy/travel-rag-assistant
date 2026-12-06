import httpx
import pytest

from app.rag import llm
from app.rag.errors import LLMQuotaError, LLMUnavailableError


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok(text="halo"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": {"total_tokens": 5}})


def test_falls_back_to_next_model(settings):
    cfg = settings(LLM_MODEL="a", LLM_FALLBACK_MODELS="b")
    res = llm.generate([], client(lambda r: ok() if b'"b"' in r.content else httpx.Response(500)))
    assert res.model == cfg.fallback_models[0] and res.text == "halo"


def test_all_rate_limited():
    with pytest.raises(LLMQuotaError):
        llm.generate([], client(lambda r: httpx.Response(429, headers={"retry-after": "60"})))


def test_all_failing():
    with pytest.raises(LLMUnavailableError):
        llm.generate([], client(lambda r: httpx.Response(401)))
