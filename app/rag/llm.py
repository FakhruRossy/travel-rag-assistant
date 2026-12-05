"""Groq client (OpenAI-compatible) with retry, backoff and model fallback."""
import logging
import re
import time
from dataclasses import dataclass

import httpx

from app.config import GROQ_BASE_URL, get_settings
from app.rag.errors import LLMQuotaError, LLMUnavailableError

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 2  # per model: first try + one retry
BACKOFF_SECONDS = 0.6  # doubled on each retry
MAX_RETRY_AFTER = 2.0  # longer Retry-After -> go straight to the next model
TIMEOUT = httpx.Timeout(30.0, connect=5.0)

_client: httpx.Client | None = None


@dataclass
class LLMResult:
    text: str
    model: str
    total_tokens: int | None = None


def _get_client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=TIMEOUT)
    return _client


def _payload(model: str, messages: list[dict], with_reasoning: bool) -> dict:
    cfg = get_settings()
    body = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": cfg.LLM_MAX_TOKENS,
        "temperature": 0.2,
    }
    effort = cfg.LLM_REASONING_EFFORT.strip().lower()
    # Only gpt-oss models take reasoning_effort here; others never get it
    if with_reasoning and model.startswith("openai/gpt-oss") and effort not in ("", "none", "off"):
        body["reasoning_effort"] = effort
    return body


def _clean(text: str | None) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    return text.strip()


def _retry_after(resp: httpx.Response) -> float:
    try:
        return float(resp.headers.get("retry-after", "0"))
    except ValueError:
        return 0.0


def generate(messages: list[dict], client: httpx.Client | None = None) -> LLMResult:
    """Try the main model, then fallbacks. Raises LLMQuotaError / LLMUnavailableError."""
    cfg = get_settings()
    http = client or _get_client()
    models = [cfg.LLM_MODEL, *[m for m in cfg.fallback_models if m != cfg.LLM_MODEL]]
    headers = {"Authorization": f"Bearer {cfg.GROQ_API_KEY}"}
    url = f"{GROQ_BASE_URL}/chat/completions"
    quota_models = 0

    for model in models:
        with_reasoning = True
        hit_quota = False
        attempt = 0
        while attempt < MAX_ATTEMPTS:
            attempt += 1
            try:
                resp = http.post(url, headers=headers, json=_payload(model, messages, with_reasoning))
            except httpx.HTTPError as exc:
                log.warning("LLM %s transport error: %s", model, type(exc).__name__)
                if attempt < MAX_ATTEMPTS:
                    time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
                continue

            if resp.status_code == 200:
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                text = _clean((choice.get("message") or {}).get("content"))
                if text:
                    usage = data.get("usage") or {}
                    return LLMResult(text, model, usage.get("total_tokens"))
                log.warning("LLM %s returned empty text (finish=%s)", model, choice.get("finish_reason"))
                break  # empty -> next model

            if resp.status_code == 429:
                hit_quota = True
                wait = _retry_after(resp)
                if attempt < MAX_ATTEMPTS and wait <= MAX_RETRY_AFTER:
                    time.sleep(max(wait, BACKOFF_SECONDS * 2 ** (attempt - 1)))
                    continue
                break
            if resp.status_code >= 500:
                log.warning("LLM %s server error %s", model, resp.status_code)
                if attempt < MAX_ATTEMPTS:
                    time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
                continue
            if resp.status_code == 400 and with_reasoning and "reasoning_effort" in _payload(model, messages, True):
                # Model rejected the optional parameter: retry once without it
                with_reasoning = False
                attempt -= 1
                continue
            log.warning("LLM %s rejected request: %s", model, resp.status_code)
            break  # 400/401/403/404...: not retryable, try next model

        if hit_quota:
            quota_models += 1

    if quota_models == len(models):
        raise LLMQuotaError("All models are rate limited")
    raise LLMUnavailableError("All models failed")
