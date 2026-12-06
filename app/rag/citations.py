"""Turn the model's raw answer into (clean text, chunks it really used).

The model ends its answer with "SUMBER_ID: 1,3" (or "-"). The visible "Sumber:" line is
built here from real chunk metadata, so the model cannot invent a document or page.
"""
import re

from app.rag.prompt import label
from app.rag.retriever import RetrievedChunk

_MARKER_RE = re.compile(r"[*_`\[(]*SUMBER[_ ]?ID\b(.*)$", re.IGNORECASE)
_SOURCE_LINE_RE = re.compile(r"^\s*(?:[-*>]\s*)?[*_]*sumber[*_]*\s*:(.*)$", re.IGNORECASE)
_PAGES_RE = re.compile(r"\b(?:hlm|hal|halaman)\b\.?\s*((?:\d+(?:\s*(?:,|-|dan|&)\s*)?)+)", re.IGNORECASE)
_BRACKETS_RE = re.compile(r"\u3010[^\u3011]*\u3011")  # gpt-oss style inline citations
_REFUSAL_RE = re.compile(
    r"^(?:mohon )?maaf\b[^.\n]{0,60}?\b(?:tidak (?:bisa|dapat) (?:membantu|memenuhi)|"
    r"tidak (?:memiliki|punya|menemukan) informasi)",
    re.IGNORECASE,
)


def _is_plain_refusal(text: str) -> bool:
    """Short apology with no figures: never show sources, even if the model listed some."""
    return len(text) <= 400 and not re.search(r"\d", text) and bool(_REFUSAL_RE.match(text))


def _match_source_line(payload: str, used: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Fallback when the marker is missing: match document name (and page) written by the model."""
    out = []
    for part in payload.split(";"):
        low = part.casefold()
        pages = {int(n) for group in _PAGES_RE.findall(part) for n in re.findall(r"\d+", group)}
        for c in used:
            names = [n.casefold() for n in (c.doc_title, c.filename) if n]
            if any(n in low for n in names) and (not pages or c.page in pages) and c not in out:
                out.append(c)
    return out


def split_answer(raw: str, used: list[RetrievedChunk]) -> tuple[str, list[RetrievedChunk]]:
    body: list[str] = []
    ids: list[int] | None = None
    source_lines: list[str] = []
    for line in _BRACKETS_RE.sub("", raw).splitlines():
        marker = _MARKER_RE.search(line)
        if marker:
            ids = (ids or []) + [int(n) for n in re.findall(r"\d+", marker.group(1))]
            line = line[: marker.start()].rstrip()
            if line:
                body.append(line)
            continue
        free = _SOURCE_LINE_RE.match(line)
        if free:
            source_lines.append(free.group(1))
            continue
        body.append(line)
    text = "\n".join(body).strip()
    if ids is not None:
        cited = [used[i - 1] for i in dict.fromkeys(ids) if 1 <= i <= len(used)]
    else:  # no marker: only trust what can be matched; otherwise show nothing
        cited = _match_source_line(";".join(source_lines), used)
    if not text or _is_plain_refusal(text):
        cited = []
    return text, cited


def source_line(cited: list[RetrievedChunk]) -> str:
    """"" if nothing was used, so no empty "Sumber:" line is ever printed."""
    names = list(dict.fromkeys(label(c) for c in cited))
    return f"Sumber: {'; '.join(names)}" if names else ""
