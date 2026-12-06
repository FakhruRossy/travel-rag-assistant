"""FastAPI entrypoint."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app import db
from app.api.chat import router as chat_router
from app.config import get_settings
from app.ingest import embedder, env


@asynccontextmanager
async def lifespan(_: FastAPI):
    cfg = get_settings()
    prof = env.profile(cfg.provider)  # fails fast on an unknown provider
    if prof.provider == "gemini":
        env.gemini_api_key()  # fail at startup, not on the first question
    db.init_pool()
    if cfg.PRELOAD_MODEL and prof.provider == "local":
        embedder.get_model()
    yield
    db.close_pool()


app = FastAPI(title="Travel AI Assistant", version="0.1.0", lifespan=lifespan)
app.include_router(chat_router)


@app.get("/health")
def health():
    database = db.check_db()
    ok = database["connected"]
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "degraded", "database": database,
                 "embedding_provider": get_settings().provider},
    )
