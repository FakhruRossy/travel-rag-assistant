"""retrieve -> prompt -> LLM, with answer cache."""
from dataclasses import dataclass, field, replace

from app.config import get_settings
from app.rag import ambiguity, llm, retriever
from app.rag.cache import TTLCache, normalize
from app.rag.citations import source_line, split_answer
from app.rag.prompt import NOT_FOUND_ANSWER, build_messages


@dataclass(frozen=True)
class Source:
    filename: str | None
    page: int | None
    similarity: float


@dataclass(frozen=True)
class RagResult:
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str | None = None
    total_tokens: int | None = None
    cached: bool = False


_cache: TTLCache | None = None


def _get_cache() -> TTLCache:
    global _cache
    if _cache is None:
        cfg = get_settings()
        _cache = TTLCache(cfg.CACHE_TTL_SECONDS, cfg.CACHE_MAX_ITEMS)
    return _cache


def _sources(chunks) -> list[Source]:
    """One entry per (filename, page), keeping the best similarity."""
    best: dict[tuple, Source] = {}
    for c in chunks:
        key = (c.filename, c.page)
        if key not in best or c.similarity > best[key].similarity:
            best[key] = Source(c.filename, c.page, round(c.similarity, 4))
    return sorted(best.values(), key=lambda s: s.similarity, reverse=True)


def ask(question: str, use_cache: bool = True) -> RagResult:
    cfg = get_settings()
    key = normalize(question)
    if use_cache:
        hit = _get_cache().get(key)
        if hit is not None:
            return replace(hit, cached=True)

    chunks = retriever.retrieve(question)
    if not chunks:
        # No relevant context: skip the LLM entirely to save quota
        result = RagResult(answer=NOT_FOUND_ANSWER)
    elif chunks[0].ask_first and chunks[0].clarify:
        # Rule differs per package and the customer named none: ask, do not let the LLM guess
        result = RagResult(answer=chunks[0].clarify)
    else:
        messages, used = build_messages(question, chunks, cfg.CONTEXT_TOKEN_BUDGET)
        out = llm.generate(messages)
        text, cited = split_answer(out.text, used)
        clarify = chunks[0].clarify
        if clarify and ambiguity.is_refusal(text):
            text, cited = clarify, []  # the topic IS in the documents: ask which package
        line = source_line(cited)
        answer = text or NOT_FOUND_ANSWER
        result = RagResult(
            answer=f"{answer}\n\n{line}" if line else answer,
            sources=_sources(cited),
            model=out.model,
            total_tokens=out.total_tokens,
        )

    if use_cache:
        _get_cache().set(key, result)
    return result
