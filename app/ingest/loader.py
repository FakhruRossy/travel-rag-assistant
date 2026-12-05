"""PDF loader: extract text per page and clean it (spaces, headers/footers, hyphenation)."""
from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

log = logging.getLogger(__name__)

MIN_TOTAL_CHARS = 50   # below this the PDF is treated as scanned / image-only
EDGE_LINES = 3         # lines at top/bottom of a page checked for repeated headers/footers
MAX_EDGE_LEN = 100     # longer lines are never treated as header/footer

# Invisible chars that pypdf sometimes leaves behind.
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\ufeff\x00"), None)
_PAGE_NUM_RE = re.compile(
    r"^(?:-\s*)?(?:hal(?:aman)?\.?|page)?\s*\d{1,3}(?:\s*(?:/|dari|of)\s*\d{1,3})?(?:\s*-)?$",
    re.IGNORECASE,
)
_HYPHEN_END_RE = re.compile(r"[A-Za-z]-$")


_PAGE_LABEL_RE = re.compile(r"^(?:-\s*)?(?:halaman|hal\.?|page)\s*\d", re.IGNORECASE)


def _key(line: str) -> str:
    """Compare key for repeated-line detection. Digits are masked only on page-number
    labels ('Halaman 1 dari 3'), so content like 'Hari 1' / 'Hari 2' is never merged."""
    cf = line.casefold().strip()
    return re.sub(r"\d+", "#", cf) if _PAGE_LABEL_RE.match(cf) else cf


def _split_lines(raw: str) -> list[str]:
    text = unicodedata.normalize("NFKC", raw).translate(_INVISIBLE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]


def _join_hyphenated(lines: list[str]) -> list[str]:
    """Merge 'perja-' + 'lanan' into 'perjalanan' (only when next part is lowercase)."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if _HYPHEN_END_RE.search(ln) and i + 1 < len(lines) and lines[i + 1][:1].islower():
            lines[i + 1] = ln[:-1] + lines[i + 1]
        else:
            out.append(ln)
        i += 1
    return out


def _edge_positions(lines: list[str]) -> set[int]:
    idx = [i for i, ln in enumerate(lines) if ln]
    return set(idx[:EDGE_LINES]) | set(idx[-EDGE_LINES:])


def clean_pages(raw_pages: list[str]) -> list[dict]:
    """Clean raw page texts. Returns [{'page': n, 'text': str}] without empty pages."""
    pages_lines = [_join_hyphenated(_split_lines(t)) for t in raw_pages]
    n_pages = len(pages_lines)

    # Count how many pages share the same edge line (repeated header/footer).
    counts: Counter[str] = Counter()
    for lines in pages_lines:
        keys = {_key(lines[i]) for i in _edge_positions(lines) if len(lines[i]) <= MAX_EDGE_LEN}
        counts.update(keys)
    min_pages = max(2, math.ceil(0.5 * n_pages))
    repeated = {k for k, c in counts.items() if n_pages >= 2 and c >= min_pages}

    result: list[dict] = []
    for pno, lines in enumerate(pages_lines, start=1):
        edges = _edge_positions(lines)
        kept = []
        for i, ln in enumerate(lines):
            if ln and i in edges and (_key(ln) in repeated or _PAGE_NUM_RE.match(ln)):
                continue
            kept.append(ln)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        if text:
            result.append({"page": pno, "text": text})
    return result


def load_pdf(path: str | Path) -> list[dict]:
    """Read a PDF and return [{'page', 'text'}]. Returns [] (with a warning) if no text layer."""
    path = Path(path)
    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError(f"{path.name}: PDF is password-protected")

    raw: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw.append(page.extract_text() or "")
        except Exception as exc:  # one bad page must not kill the file
            log.warning("%s: page %d could not be read (%s)", path.name, i, exc)
            raw.append("")

    pages = clean_pages(raw)
    total = sum(len(p["text"]) for p in pages)
    if total < MIN_TOTAL_CHARS:
        log.warning(
            "%s: no extractable text (likely a scanned/image PDF). Skipped. OCR is not supported.",
            path.name,
        )
        return []
    empty = len(raw) - len(pages)
    if empty:
        log.warning("%s: %d of %d pages had no text", path.name, empty, len(raw))
    return pages
