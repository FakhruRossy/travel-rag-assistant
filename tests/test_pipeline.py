import pytest

from app.rag import llm, pipeline, retriever
from app.rag.prompt import NOT_FOUND_ANSWER
from tests.helpers import chunk


@pytest.fixture
def stub(monkeypatch):
    calls = []

    def setup(chunks, reply):
        monkeypatch.setattr(retriever, "retrieve", lambda q: chunks)

        def generate(messages):
            calls.append(messages)
            return llm.LLMResult(reply, "stub-model", 10)

        monkeypatch.setattr(llm, "generate", generate)
        return calls

    return setup


def test_empty_retrieval_skips_llm(stub):
    calls = stub([], "tidak dipakai")
    res = pipeline.ask("paket eropa?")
    assert res.answer == NOT_FOUND_ANSWER and res.sources == [] and calls == []


def test_answer_has_only_used_sources(stub):
    stub([chunk(1, page=1), chunk(2, page=2)], "DP 30%.\nSUMBER_ID: 2")
    res = pipeline.ask("dp bali?")
    assert [s.page for s in res.sources] == [2]
    assert res.answer.endswith("Sumber: Paket Bali, hlm. 2")


def test_refusal_has_no_sources(stub):
    stub([chunk()], "Maaf, saya tidak memiliki informasi itu.\nSUMBER_ID: -")
    res = pipeline.ask("diskon maldives?")
    assert res.sources == [] and "Sumber:" not in res.answer


def test_marker_only_reply_becomes_not_found(stub):
    stub([chunk()], "SUMBER_ID: 1")
    res = pipeline.ask("apa?")
    assert res.answer == NOT_FOUND_ANSWER and res.sources == []


def test_second_identical_question_is_cached(stub):
    calls = stub([chunk()], "Ya.\nSUMBER_ID: 1")
    pipeline.ask("Harga Bali?")
    assert pipeline.ask("  harga   bali ").cached and len(calls) == 1
