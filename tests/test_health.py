import os

# Dummy values so Settings can load without a real .env
os.environ.setdefault("DATABASE_URL", "postgresql://u:p@localhost:5432/db")
os.environ.setdefault("GROQ_API_KEY", "test")

from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_ok(monkeypatch):
    monkeypatch.setattr(db, "check_db", lambda: {"connected": True, "pgvector": True})
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_degraded(monkeypatch):
    monkeypatch.setattr(db, "check_db", lambda: {"connected": False, "pgvector": False})
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"
