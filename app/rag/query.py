"""Pure helpers for retrieval: full-text query, package detection, ranking. No I/O."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

_STOPWORDS = set(
    "yang di ke dari dan atau untuk pada dengan apa apakah saja aja bagaimana gimana berapa itu ini ada adakah "
    "tidak gak nggak kah saya kami aku kita mau ingin bisa boleh dong ya kalau jika kalo sih nya per "
    "paket tour tur wisata trip the a an of is are".split()
)
_TYPOS = {"brp": "berapa", "hrga": "harga", "hr": "hari", "incl": "include", "japan": "jepang", "yg": "yang"}
_SYNONYMS = (
    ("batal", "pembatalan", "dibatalkan", "membatalkan", "cancel", "cancellation", "refund"),
    ("harga", "biaya", "tarif"),
    ("bayar", "pembayaran", "dibayar", "dp"),
    ("termasuk", "include", "included"),
    ("itinerary", "jadwal"),
    ("anak", "child", "children"),
)
_GENERIC_NAME = _STOPWORDS | set(
    "faq umum agen travel liburan holiday informasi info kebijakan hari malam pdf dokumen asisten "
    "open private jelajah explore pesona eksotis indah hemat premium".split()
)
_DAY_Q_RE = re.compile(r"(?<!\d)(?<!\d )\b(?:hari|day|hr)\s*(?:ke\s*-?\s*)?(\d{1,2})\b(?!\s*malam)")


def tokens(text: str) -> list[str]:
    return [_TYPOS.get(t, t) for t in re.findall(r"[a-z0-9]+", text.casefold())]


def asked_days(question: str) -> list[int]:
    return sorted({int(n) for n in _DAY_Q_RE.findall(question.casefold())})


def build_tsquery(question: str) -> str | None:
    """OR query for to_tsquery('simple', ...). Only [a-z0-9] terms, so always valid syntax."""
    days = asked_days(question)
    terms: list[str] = []
    for t in tokens(question):
        if t in _STOPWORDS or len(t) < 2 or (days and t in ("hari", "day")):
            continue
        group = next((g for g in _SYNONYMS if t in g), (t,))
        terms.extend(group)
    for d in days:
        terms += [f"(hari <-> {d})", f"(hari <-> ke <-> {d})", f"(day <-> {d})"]
    unique = list(dict.fromkeys(terms))
    return " | ".join(unique) if unique else None


def _name_tokens(doc: dict) -> set[str]:
    stem = Path(doc.get("filename") or "").stem
    return set(tokens(f"{stem} {doc.get('title') or ''}"))


def is_faq(doc: dict) -> bool:
    return any(t.startswith("faq") for t in _name_tokens(doc))


def detect_packages(question: str, docs: list[dict]) -> set:
    """Ids of package documents whose distinctive name (e.g. 'bali', 'bajo') is in the question."""
    names = {
        d["id"]: {t for t in _name_tokens(d) if t.isalpha() and len(t) >= 3 and t not in _GENERIC_NAME}
        for d in docs if not is_faq(d)
    }
    counts: dict[str, int] = {}
    for toks in names.values():
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
    q = set(tokens(question))

    def mentioned(name: str) -> bool:
        return name in q or (len(name) >= 5 and any(SequenceMatcher(None, name, w).ratio() >= 0.85 for w in q))

    return {doc_id for doc_id, toks in names.items() if any(counts[t] == 1 and mentioned(t) for t in toks)}


def rank(rows: list[dict], docs: list[dict], question: str, k: int, *,
         package_boost: float, day_boost: float, max_per_doc: int) -> list[dict]:
    """Add boosts to the RRF score and pick k rows. Without a named package, limit rows per document."""
    named = detect_packages(question, docs)
    faq_ids = {d["id"] for d in docs if is_faq(d)}
    days = set(asked_days(question))

    def score(r: dict) -> float:
        s = float(r["rrf_score"])
        if r["document_id"] in named:
            s += package_boost
        elif r["document_id"] in faq_ids:
            s += package_boost / 2 if named else package_boost  # generic question: FAQ first
        meta = r.get("metadata") or {}
        if days & set(meta.get("days") or []):
            s += day_boost
        return s

    ordered = sorted(rows, key=lambda r: (-score(r), r["id"]))
    if named or max_per_doc <= 0:
        return ordered[:k]
    picked: list[dict] = []
    skipped: list[dict] = []
    seen: dict = {}
    for r in ordered:
        if seen.get(r["document_id"], 0) < max_per_doc:
            picked.append(r)
            seen[r["document_id"]] = seen.get(r["document_id"], 0) + 1
        else:
            skipped.append(r)
    return (picked + skipped)[:k]
