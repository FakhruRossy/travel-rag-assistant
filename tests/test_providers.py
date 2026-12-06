from pathlib import Path

import pytest

from app.ingest import embedder, env, gemini
from app.rag.errors import EmbeddingQuotaError, EmbeddingUnavailableError

ROOT = Path(__file__).resolve().parents[1]


class Resp:
    def __init__(self, status=200, data=None, headers=None, text=""):
        self.status_code, self.data, self.headers, self.text = status, data, headers or {}, text

    def json(self):
        return self.data


class Client:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, headers, json):
        self.calls.append((url, headers, json))
        return self.responses.pop(0)


def ok(n=None):
    item = {"values": [2.0] * 768}
    return Resp(data={"embedding": item} if n is None else {"embeddings": [item] * n})


@pytest.fixture(autouse=True)
def gemini_env(monkeypatch):
    sleeps = []
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)
    monkeypatch.setattr(gemini, "_policy", gemini.INTERACTIVE)
    return sleeps


def test_profiles_use_separate_tables(settings):
    local, remote = env.profile("local"), env.profile("gemini")
    assert (local.chunk_table, local.dim) == ("chunks_v2", 384)
    assert (remote.chunk_table, remote.dim) == ("chunks_gemini", 768)
    assert remote.model_id == "gemini-embedding-2@768"
    with pytest.raises(RuntimeError):
        env.profile("openai")


def test_thresholds_are_per_provider(settings):
    assert settings(EMBEDDING_PROVIDER="local").min_similarity == 0.80
    assert settings(EMBEDDING_PROVIDER="gemini", RETRIEVAL_MIN_SIMILARITY_GEMINI=0.6).min_similarity == 0.6


def test_gemini_schema_never_touches_other_tables():
    ddl = (ROOT / "scripts" / "schema_gemini.sql").read_text(encoding="utf-8")
    statements = "\n".join(line for line in ddl.splitlines() if not line.startswith("--"))
    assert "vector(768)" in statements and "vector(384)" not in statements
    assert "_v2" not in statements and "DROP " not in statements.upper()


def test_query_request_format_and_normalization():
    client = Client(ok())
    vec = gemini.embed_query("harga bali", client=client)
    url, headers, body = client.calls[0]
    assert url.endswith("/models/gemini-embedding-2:embedContent") and "dummy" not in url
    assert headers["x-goog-api-key"] == "dummy"
    assert body["content"]["parts"][0]["text"] == "task: search result | query: harga bali"
    assert body["output_dimensionality"] == 768 and "taskType" not in body
    assert sum(v * v for v in vec) == pytest.approx(1.0)


def test_documents_are_batched_one_request_per_text():
    client = Client(ok(20), ok(5))
    assert len(gemini.embed_documents(["x"] * 25, client=client)) == 25
    assert [len(c[2]["requests"]) for c in client.calls] == [20, 5]
    assert client.calls[0][2]["requests"][0]["content"]["parts"][0]["text"] == "title: none | text: x"


def test_429_waits_as_told_then_succeeds(gemini_env):
    client = Client(Resp(429, text='{"retryDelay": "2s"}'), ok())
    gemini.embed_query("a", client=client)
    assert gemini_env == [2.0]


def test_429_long_wait_fails_fast_for_web_but_waits_in_scripts(gemini_env):
    with pytest.raises(EmbeddingQuotaError) as err:
        gemini.embed_query("a", client=Client(Resp(429, headers={"retry-after": "30"})))
    assert err.value.retry_after == 30 and gemini_env == []
    gemini.set_patient()
    gemini.embed_query("a", client=Client(Resp(429, headers={"retry-after": "30"}), ok()))
    assert gemini_env == [30.0]


def test_daily_quota_is_not_retried(gemini_env):
    client = Client(Resp(429, text='"quotaId": "EmbedContentRequestsPerDayPerProject"'))
    with pytest.raises(EmbeddingQuotaError):
        gemini.embed_query("a", client=client)
    assert len(client.calls) == 1


def test_bad_request_and_wrong_dimension():
    with pytest.raises(EmbeddingUnavailableError):
        gemini.embed_query("a", client=Client(Resp(400)))
    with pytest.raises(EmbeddingUnavailableError, match="3072"):
        gemini.embed_query("a", client=Client(Resp(data={"embedding": {"values": [0.1] * 3072}})))


def test_embedder_dispatches_to_gemini(monkeypatch, settings):
    settings(EMBEDDING_PROVIDER="gemini")
    monkeypatch.setattr(gemini, "embed_query", lambda text: ["remote"])
    assert embedder.embed_query("a") == ["remote"]


def test_deploy_requirements_have_no_heavy_libraries():
    text = (ROOT / "requirements-deploy.txt").read_text(encoding="utf-8")
    lines = [l for l in text.lower().splitlines() if l and not l.startswith("#")]
    assert not [l for l in lines if l.startswith(("torch", "sentence", "transformers", "numpy", "pypdf"))]
    full = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "-r requirements-deploy.txt" in full and "sentence-transformers" in full
