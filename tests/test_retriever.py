from contextlib import contextmanager

import psycopg
import pytest

from app import db
from app.ingest import embedder
from app.rag import query, retriever
from app.rag.errors import RetrievalDBError
from scripts.ask import debug_lines
from tests.helpers import chunk

DOCS = [{"id": 1, "filename": "paket_bali_4d3n.pdf", "title": "Paket Bali"},
        {"id": 2, "filename": "faq_umum_agen.pdf", "title": "FAQ Umum"}]


class FakePool:
    def __init__(self, results=None, error=None):
        self.results, self.error = list(results or []), error

    @contextmanager
    def connection(self, timeout=None):
        if self.error:
            raise self.error
        yield self

    @contextmanager
    def cursor(self, row_factory=None):
        yield self

    def execute(self, *_):
        self.current = self.results.pop(0)

    def fetchall(self):
        return self.current


def row(i, doc, sim):
    return {"id": i, "document_id": doc, "content": f"c{i}", "metadata": {"page": 1},
            "similarity": sim, "rrf_score": 0.03}


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(embedder, "embed_query", lambda text: [0.0] * 384)

    def setup(**kwargs):
        monkeypatch.setattr(db, "get_pool", lambda: FakePool(**kwargs))

    return setup


def test_threshold_gates_question_but_keeps_low_chunks(fake, settings):
    settings(RETRIEVAL_MIN_SIMILARITY=0.8)
    fake(results=[DOCS, [row(1, 1, 0.9), row(2, 1, 0.5)]])
    assert len(retriever.retrieve("harga bali")) == 2
    fake(results=[DOCS, [row(1, 1, 0.7)]])
    assert retriever.retrieve("kurs bitcoin") == []


def test_db_error_is_mapped(fake):
    fake(error=psycopg.OperationalError("down"))
    with pytest.raises(RetrievalDBError):
        retriever.search("harga")


def test_debug_flags(settings):
    settings(RETRIEVAL_MIN_SIMILARITY=0.8, CONTEXT_TOKEN_BUDGET=2800)
    lines = debug_lines("harga bali", [chunk(1, 0.9), chunk(2, 0.5)])
    assert "[CTX ]" in lines[1] and "[CTX ]" in lines[2] and "cos < ambang" in lines[2]
    assert "[GATE]" in debug_lines("x", [chunk(1, 0.5)])[1]


def test_query_helpers():
    assert query.asked_days("itinerary hari ke-2") == [2]
    assert "pembatalan" in query.build_tsquery("kalau batal?")
    assert query.detect_packages("brp hrga paket bali", DOCS) == {1}


def test_e5_prefix():
    assert embedder.add_prefix(["a"], "query", "intfloat/multilingual-e5-small") == ["query: a"]
    assert embedder.add_prefix(["a"], "query", "paraphrase-multilingual-MiniLM-L12-v2") == ["a"]
