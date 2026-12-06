from contextlib import contextmanager

import pytest

from app import db
from app.ingest import embedder
from app.rag import ambiguity, llm, pipeline, retriever
from app.rag.prompt import NOT_FOUND_ANSWER
from scripts.eval_ambiguous import CASES as NEW_CASES
from scripts.eval_holdout import CASES as HOLDOUT, handles_ambiguity

DOCS = [{"id": 1, "filename": "faq_umum_agen.pdf", "title": "FAQ Umum"},
        {"id": 2, "filename": "paket_bali_4d3n.pdf", "title": "Paket Bali"},
        {"id": 3, "filename": "paket_labuan_bajo.pdf", "title": "Paket Labuan Bajo"},
        {"id": 4, "filename": "paket_jepang.pdf", "title": "Paket Jepang"}]
QUESTION = "Kapan paling lambat pelunasan?"


def row(i, doc, content, score, sim=0.7):
    return {"id": i, "document_id": doc, "content": content, "metadata": {"page": 1},
            "similarity": sim, "rrf_score": score}


# The rule chunks rank below other chunks of the same document (FAQ first, 2 per document)
ROWS = [row(1, 1, "jam kantor", .040), row(2, 1, "kartu kredit", .039),
        row(3, 2, "harga paket", .038), row(4, 2, "itinerary", .037),
        row(5, 3, "harga paket", .036), row(6, 3, "itinerary", .035),
        row(7, 2, "Pelunasan H-14", .010), row(8, 3, "Pelunasan H-21", .009),
        row(9, 4, "Wajib lunas H-30", .008)]


@pytest.fixture
def fake_db(monkeypatch):
    monkeypatch.setattr(embedder, "embed_query", lambda text: [0.0] * 384)

    class Pool:
        @contextmanager
        def connection(self, timeout=None):
            self.results = [DOCS, [dict(r) for r in ROWS]]
            yield self

        @contextmanager
        def cursor(self, row_factory=None):
            yield self

        def execute(self, *_):
            self.current = self.results.pop(0)

        def fetchall(self):
            return self.current

    monkeypatch.setattr(db, "get_pool", Pool)


def test_old_path_blocks_and_misses_the_rule(fake_db, settings):
    settings(AMBIGUITY_FIX="false", RETRIEVAL_MIN_SIMILARITY=0.8)
    assert retriever.retrieve(QUESTION) == []  # cause 1: threshold
    assert not any("lunas" in c.content.lower() for c in retriever.search(QUESTION))  # cause 2: ranking


def test_fix_covers_every_package(fake_db):
    chunks = retriever.retrieve(QUESTION)
    assert [c.chunk_id for c in chunks[:3]] == ["7", "9", "8"]
    assert "pelunasan bisa berbeda" in chunks[0].content
    assert "Paket Bali, Paket Jepang, atau Paket Labuan Bajo?" in chunks[0].clarify


@pytest.mark.parametrize("question", [
    "Kapan pelunasan paket Bali?", "Kapan pelunasan paket umroh?", "Berapa DP untuk tur ke Korea?",
    "Jam kantor sampai jam berapa?",
])
def test_fix_stays_out_of_other_questions(fake_db, question):
    assert all(c.clarify is None for c in retriever.retrieve(question))


def test_refusal_is_replaced_by_clarification(fake_db, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda m: llm.LLMResult(
        "Maaf, saya tidak memiliki informasi itu.\nSUMBER_ID: -", "stub", 1))
    res = pipeline.ask(QUESTION, use_cache=False)
    assert "Paket mana" in res.answer and res.sources == [] and res.answer != NOT_FOUND_ANSWER
    assert handles_ambiguity(res.answer)


def test_per_package_answer_is_kept(fake_db, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda m: llm.LLMResult(
        "Bali H-14, Jepang H-30.\nSUMBER_ID: 1,2", "stub", 1))
    res = pipeline.ask(QUESTION, use_cache=False)
    assert res.answer.startswith("Bali H-14") and len(res.sources) == 2


def test_judge_and_new_cases():
    assert not handles_ambiguity(NOT_FOUND_ANSWER)
    assert handles_ambiguity("Paket mana yang Anda maksud?")
    assert not {q.casefold() for _, q in NEW_CASES} & {c.question.casefold() for c in HOLDOUT}
    for group, question in NEW_CASES:
        found = ambiguity.detect_topic(question)
        if group in ("topik", "umum"):
            assert found, question
        if group == "luar":
            assert not found, question
