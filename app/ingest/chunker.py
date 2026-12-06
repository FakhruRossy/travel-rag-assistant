"""Sentence-aware chunker: section tracking, token budget, sentence-level overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CountFn = Callable[[str], int]

MAX_CHUNK_SIZE = 450   # embedding window is 512 tokens; keep headroom for special tokens
MIN_CHUNK_SIZE = 100

_BULLET_RE = re.compile(r"^(?:[-*\u2022\u25aa]|\d{1,2}[.)])\s+")
_NUMBERED_RE = re.compile(r"^\d{1,2}[.)]\s+(.+)$")
_DAY_RE = re.compile(r"^(?:hari|day)\s*(?:ke-?)?\s*\d+\b", re.IGNORECASE)
_DAY_NUM = r"(?:hari|day)[ \t]*(?:ke[ \t]*-?[ \t]*)?(\d{1,2})(?:[-\u2013](\d{1,2}))?(?!\d)"
_DAY_INLINE_RE = re.compile(  # day marker followed by a separator and a description
    r"^((?:hari|day)\s*(?:ke\s*-?\s*)?\d{1,2})\s*[:\-\u2013\u2014|]\s*(?!\d)(.+)$", re.IGNORECASE)
_DAY_IN_BODY_RE = re.compile(  # at line start, or after a sentence end when followed by a separator
    rf"^{_DAY_NUM}(?![ \t]*(?:malam|sebelum|setelah))|(?<=[.!?] ){_DAY_NUM}(?=[ \t]*[:\u2013\u2014])",
    re.IGNORECASE | re.MULTILINE)
DAY_BREAK_MIN = 80     # tokens needed before splitting between itinerary and non-itinerary text
DEFAULT_SECTION = "Umum"
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\u201c(\[])")
_SMALL_WORDS = {"di", "ke", "dan", "yang", "untuk", "dari", "pada", "dengan", "atau", "per", "&", "of", "the", "and"}
_ABBREVIATIONS = {
    "rp", "no", "dll", "dsb", "dst", "tgl", "jl", "hal", "dr", "bpk", "sdr", "pt", "cv",
    "tbk", "yg", "dgn", "sbg", "spt", "cth", "min", "maks", "mr", "mrs",
}


@dataclass
class Chunk:
    chunk_index: int
    text: str                 # prefix ("Doc | Section") + body, this is what gets embedded
    body: str                 # body only
    filename: str
    page: int                 # first page whose text appears in the chunk
    page_end: int
    section: str | None       # section where the chunk starts
    sections: list[str]       # all sections touched by the chunk
    doc_title: str
    token_count: int
    days: list[int]           # itinerary day numbers found in the chunk

    def metadata(self) -> dict:
        return {
            "filename": self.filename,
            "page": self.page,
            "page_end": self.page_end,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "sections": self.sections,
            "doc_title": self.doc_title,
            "token_count": self.token_count,
            "days": self.days,
        }


@dataclass
class _Unit:
    text: str
    page: int
    newline: bool  # True if it starts a new line/paragraph, False if same paragraph


# ---------- heading detection ----------

def _is_title_case(words: list[str]) -> bool:
    sig = [w for w in words if w.casefold() not in _SMALL_WORDS]
    return bool(sig) and sum(w[:1].isupper() for w in sig) / len(sig) >= 0.75


def heading_level(line: str) -> int:
    """0 = not a heading, 1 = main section, 2 = sub-section (day, question, label)."""
    s = line.strip()
    if not s or len(s) > 120 or s.endswith((".", ";", ",")):
        return 0
    if _DAY_RE.match(s) and len(s) <= 90:
        return 2
    if s.endswith("?"):
        return 2
    letters = [c for c in s if c.isalpha()]
    if len(s) <= 70 and len(letters) >= 3 and s.upper() == s and not any(c.isdigit() for c in s):
        return 1
    m = _NUMBERED_RE.match(s)
    if m:
        words = m.group(1).split()
        return 1 if len(words) <= 7 and _is_title_case(words) else 0
    if s.endswith(":") and len(s) <= 50 and not any(c.isdigit() for c in s):
        return 2
    return 0


def _clean_heading(s: str) -> str:
    s = _NUMBERED_RE.sub(r"\1", s.strip()).rstrip(":").strip()
    return s.title() if s.isupper() else s


# ---------- sentence splitting ----------

def _ends_with_abbreviation(piece: str) -> bool:
    tok = piece.split()[-1] if piece.split() else ""
    if re.fullmatch(r"\d{1,2}[.)]", tok) or re.fullmatch(r"[A-Z]\.", tok):
        return True
    return tok.rstrip(".").casefold() in _ABBREVIATIONS and tok.endswith(".")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for part in _SENT_SPLIT_RE.split(text):
        if out and _ends_with_abbreviation(out[-1]):
            out[-1] += " " + part
        else:
            out.append(part)
    return [p.strip() for p in out if p.strip()]


def _continues(prev: str, line: str) -> bool:
    """True if `line` is the wrapped continuation of `prev` (same paragraph)."""
    if prev.endswith((".", "!", "?", ";")) or (prev.endswith(":") and len(prev) < 55):
        return False  # sentence end, or a short label like "Termasuk:"
    return line[:1].islower() or len(prev) >= 55


# ---------- parsing pages into sections ----------

def _doc_title(pages: list[dict], filename: str) -> str:
    first = pages[0]["text"].split("\n", 1)[0].strip() if pages else ""
    if first and len(first) <= 100 and not first.endswith("."):
        return first.title() if first.isupper() else first
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or filename


def _parse_sections(pages: list[dict], doc_title: str) -> list[tuple[str | None, list[_Unit]]]:
    sections: list[tuple[str | None, list[_Unit]]] = []
    units: list[_Unit] = []
    l1: str | None = None
    l2: str | None = None
    pending: list | None = None  # [text, page]
    skip_title = True

    def current_title() -> str | None:
        return " > ".join(p for p in (l1, l2) if p) or None

    def flush_pending() -> None:
        nonlocal pending
        if pending:
            for i, sent in enumerate(split_sentences(pending[0])):
                units.append(_Unit(sent, pending[1], newline=(i == 0)))
        pending = None

    def close_section() -> None:
        nonlocal units
        flush_pending()
        if units:
            sections.append((current_title(), units))
        units = []

    for p in pages:
        for raw in p["text"].split("\n"):
            line = raw.strip()
            if not line:
                flush_pending()
                continue
            if skip_title and line.casefold() == doc_title.casefold():
                skip_title = False  # document title lives in the chunk prefix
                continue
            level = heading_level(line)
            inline_day = None if level else _DAY_INLINE_RE.match(line)
            if inline_day:  # "Hari 2: long description." -> heading "Hari 2" + body line
                close_section()
                l2 = inline_day.group(1)
                pending = [line, p["page"]]
                continue
            if level:
                close_section()
                text = _clean_heading(line)
                if level == 1:
                    l1, l2 = text, None
                else:
                    l2 = text
                continue
            is_bullet = bool(_BULLET_RE.match(line))
            if pending and not is_bullet and _continues(pending[0], line):
                pending[0] += " " + line
                continue
            flush_pending()
            pending = [line, p["page"]]
    close_section()
    return sections


# ---------- itinerary labels ----------

def _leaf(sec: str | None) -> str:
    return sec.split(" > ")[-1] if sec else ""


def _parent(sec: str) -> str:
    return sec.rsplit(" > ", 1)[0] if " > " in sec else ""


def _is_day(sec: str | None) -> bool:
    return bool(_DAY_RE.match(_leaf(sec)))


def _day_numbers(sections: list[str], body: str) -> list[int]:
    if not any(_is_day(s) or re.search(r"itinerary|jadwal", s, re.IGNORECASE) for s in sections):
        return []
    found: set[int] = set()
    texts = [_leaf(s) for s in sections if _is_day(s)]
    matches = [m for t in texts for m in re.finditer("^" + _DAY_NUM, t, re.IGNORECASE)]
    matches += list(_DAY_IN_BODY_RE.finditer(body))
    for m in matches:
        nums = [int(g) for g in m.groups() if g]
        first, last = nums[0], nums[-1]
        found.update(range(first, last + 1) if first <= last <= first + 14 else [first])
    return sorted(found)


def _label_candidates(sections: list[str], days: list[int]) -> list[str]:
    """Section labels for one chunk, most descriptive first."""
    if not sections:
        return []
    day_secs = [s for s in sections if _is_day(s)]
    if days and (len(days) > 1 or len(sections) > 1):
        base = day_secs[0] if day_secs else sections[0]
        parent = _parent(base) if day_secs else base
        head = f"{parent} > " if parent else ""
        full = head + ", ".join(f"Hari {d}" for d in days)
        contiguous = days == list(range(days[0], days[-1] + 1))
        short = head + (f"Hari {days[0]}-{days[-1]}" if contiguous else f"Hari {days[0]} dst")
        others = [s for s in sections if not _is_day(s) and s not in (parent, base)]
        extra = "".join(f"; {_leaf(s)}" for s in others)
        return [full + extra, full, short]
    if len(sections) > 1:
        return ["; ".join([sections[0]] + [_leaf(s) for s in sections[1:]]), sections[0]]
    return [sections[0]]


# ---------- chunk assembly ----------

@dataclass
class _Item:
    unit: _Unit
    tok: int
    section: str | None


def _split_long(sentence: str, budget: int, count: CountFn) -> list[str]:
    """Fallback for a single sentence larger than the budget: split on words."""
    pieces: list[str] = []
    cur: list[str] = []
    for w in sentence.split():
        if cur and count(" ".join(cur + [w])) > budget:
            pieces.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _join(items: list[_Item]) -> str:
    """Rebuild text; a new section inside a chunk is marked with a '[Section]' line."""
    out = ""
    for i, it in enumerate(items):
        if i and it.section != items[i - 1].section and it.section:
            out += f"\n[{it.section}]\n" + it.unit.text
        elif i:
            out += ("\n" if it.unit.newline else " ") + it.unit.text
        else:
            out += it.unit.text
    return out


def chunk_pages(
    pages: list[dict],
    filename: str,
    count_tokens: CountFn,
    chunk_size: int = 350,
    overlap: int = 50,
    min_fill: float = 0.85,
) -> list[Chunk]:
    """Split cleaned pages into chunks of <= chunk_size tokens (prefix included).

    Small sections are packed together until the chunk holds >= min_fill * chunk_size
    tokens (0 = never merge sections). Overlap applies only inside one section.
    A section that fits in one chunk is never split across chunks.
    """
    if not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be {MIN_CHUNK_SIZE}-{MAX_CHUNK_SIZE}, got {chunk_size}")
    if not 0 <= overlap < chunk_size // 2:
        raise ValueError(f"overlap must be >= 0 and < chunk_size/2, got {overlap}")
    if not 0 <= min_fill <= 1:
        raise ValueError(f"min_fill must be between 0 and 1, got {min_fill}")

    cache: dict[str, int] = {}

    def tok(s: str) -> int:
        if s not in cache:
            cache[s] = count_tokens(s)
        return cache[s]

    doc_title = _doc_title(pages, filename)
    sections = _parse_sections(pages, doc_title)

    def prefix_for(sec: str | None) -> str:
        p = f"{doc_title} | {sec}" if sec else doc_title
        return p if tok(p + "\n") <= chunk_size // 4 else p[:80]

    # Reserve room for the longest prefix so every chunk fits chunk_size.
    reserve = max((tok(prefix_for(s) + "\n") for s, _ in sections), default=0)
    if any(_is_day(s) for s, _ in sections):  # room for combined "Hari 1, Hari 2, ..." labels
        reserve = max(reserve, min(tok(doc_title) + 30, chunk_size // 4))
    budget = max(chunk_size - reserve, chunk_size // 2)
    fill_target = int(min_fill * chunk_size) - reserve

    items: list[_Item] = []
    for sec, units in sections:
        for u in units:
            if tok(u.text) <= budget:
                items.append(_Item(u, tok(u.text), sec))
            else:  # oversized sentence: split on words
                for j, piece in enumerate(_split_long(u.text, budget, tok)):
                    items.append(_Item(_Unit(piece, u.page, u.newline and j == 0), tok(piece), sec))

    # Total tokens per section. A section that fits in one chunk is never cut in two
    # (a cancellation table must keep its heading and every row together).
    section_tok: dict[str | None, int] = {}
    for it in items:
        section_tok[it.section] = section_tok.get(it.section, 0) + it.tok

    chunks: list[Chunk] = []

    def emit(cur: list[_Item]) -> None:
        body = _join(cur)
        secs = list(dict.fromkeys(i.section for i in cur if i.section))
        days = _day_numbers(secs, body)
        labels = _label_candidates(secs, days)
        label = next((c for c in labels if tok(f"{doc_title} | {c}\n") <= reserve),
                     cur[0].section or (secs[0] if secs else None))
        text = f"{prefix_for(label)}\n{body}"
        chunks.append(Chunk(
            chunk_index=len(chunks), text=text, body=body, filename=filename,
            page=cur[0].unit.page, page_end=cur[-1].unit.page, section=label or DEFAULT_SECTION,
            sections=secs, doc_title=doc_title, token_count=tok(text), days=days,
        ))

    cur: list[_Item] = []
    cur_tok = 0
    has_new = False
    for it in items:
        if cur and it.section != cur[-1].section:
            before, after = cur[-1].section, it.section
            if _is_day(before) and _is_day(after) and _parent(before) == _parent(after):
                split = False  # keep consecutive itinerary days together up to the budget
            elif _is_day(before) != _is_day(after) and cur_tok >= DAY_BREAK_MIN:
                split = True
            else:
                split = cur_tok >= fill_target
                # The next section fits whole in a fresh chunk but not in the space left here:
                # start a new chunk now instead of letting it overflow halfway.
                if (not split and after and not _is_day(after) and section_tok[after] <= budget
                        and cur_tok + tok(f"[{after}]\n") + section_tok[after] > budget):
                    split = True
            if split:
                emit(cur)  # section boundary and chunk already full enough
                cur, cur_tok, has_new = [], 0, False
        extra = tok(f"[{it.section}]\n") if cur and it.section != cur[-1].section and it.section else 0
        if cur and cur_tok + it.tok + extra > budget and _is_day(it.section) and it.section == cur[-1].section:
            k = next(i for i, x in enumerate(cur) if x.section == it.section)
            run_tok = sum(x.tok for x in cur[k:])
            if k and sum(x.tok for x in cur[:k]) >= DAY_BREAK_MIN and run_tok + it.tok <= budget:
                emit(cur[:k])  # move the unfinished day as a whole to the next chunk
                cur, cur_tok = cur[k:], run_tok
        if cur and cur_tok + it.tok + extra > budget:
            emit(cur)
            tail: list[_Item] = []  # trailing whole sentences of the same section
            total = 0
            for prev in reversed(cur):
                if prev.section != it.section or total + prev.tok > overlap:
                    break
                tail.insert(0, prev)
                total += prev.tok
            while tail and total + it.tok > budget:
                total -= tail.pop(0).tok
            cur, cur_tok, has_new, extra = tail, total, False, 0
        cur.append(it)
        cur_tok += it.tok + extra
        has_new = True
    if cur and has_new:
        emit(cur)
    return chunks
