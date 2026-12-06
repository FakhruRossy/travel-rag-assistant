"""Questions that name no package although the rule differs per package. Pure functions.

Possible causes of a wrong "not found" for these: the threshold blocks the question, or the
ranked top-k (FAQ first, 2 per document) misses the chunk that holds the rule.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag import query

MAX_CHUNKS_PER_DOC = 2


@dataclass(frozen=True)
class Topic:
    label: str
    asked: str     # regex on the normalized question
    content: str   # regex on chunk text
    # True = never let the LLM pick a package for the customer: ask which package first.
    # Used where a wrong guess costs money (cancellation fee) or is an easy wrong assumption (meals).
    ask_first: bool = False


_LUNAS = r"\b(?:pe|me|di)?lunas"
_DP = r"\bdp\b|uang muka"
_BATAL = r"\b(?:pem|di|mem)?batal|\bcancel|\brefund"
_HOTEL = r"\bhotel|penginapan|\bmenginap"
_MAKAN = r"\bmakan"
TOPICS = (
    Topic("pelunasan", _LUNAS, _LUNAS),
    Topic("DP", _DP, _DP),
    Topic("pembatalan", _BATAL, _BATAL, ask_first=True),
    Topic("harga anak", r"(?=.*\banak\b)(?=.*\b(?:harga|biaya|tarif|bayar))", r"(?=.*\banak\b)(?=.*(?:\brp|harga))"),
    Topic("hotel", _HOTEL, _HOTEL),
    Topic("makan", _MAKAN, _MAKAN, ask_first=True),
)

# Words that may follow "paket"/"ke" without naming a destination
_NOT_A_NAME = set(
    "saya aku kami kita ini itu tersebut nya yang mana apa saja wisata tour tur trip agen sana sini rekening "
    "kapan berapa ya dong sih kah harus bisa belum sudah mau akan semua umum liburan travel dan atau kalau kalo "
    "anak depan berapakah".split()
)
_REFUSAL_RE = re.compile(r"tidak (?:memiliki|punya|menemukan|ada) informasi|tidak (?:saya )?(?:temukan|ditemukan)", re.I)


@dataclass(frozen=True)
class Found:
    topic: str
    chunks: list
    note: str            # instruction placed above the context
    clarification: str   # deterministic reply if the model refuses anyway
    ask_first: bool = False   # True: send the clarification without calling the LLM


def names_other_destination(question: str) -> bool:
    """ "paket umroh", "ke Korea": a specific trip we do not recognise, so not ambiguous."""
    words = query.tokens(question)
    return any(
        w in ("paket", "tur", "tour", "trip", "ke") and not nxt.isdigit() and nxt not in _NOT_A_NAME
        for w, nxt in zip(words, words[1:])
    )


def detect_topic(question: str) -> Topic | None:
    text = " ".join(query.tokens(question))
    return next((t for t in TOPICS if re.search(t.asked, text)), None)


def find(question: str, pool: list, docs: list[dict]) -> Found | None:
    """pool = every candidate chunk, best first. None = handle the question as usual."""
    topic = detect_topic(question)
    if topic is None or query.detect_packages(question, docs) or names_other_destination(question):
        return None
    packages = [d for d in docs if not query.is_faq(d)]
    if len(packages) < 2:
        return None
    ordered_docs = [d for d in docs if query.is_faq(d)] + sorted(packages, key=lambda d: d["filename"])
    per_doc = []
    for d in ordered_docs:
        hits = [c for c in pool if c.filename == d["filename"] and re.search(topic.content, c.content, re.I | re.S)]
        per_doc.append(hits[:MAX_CHUNKS_PER_DOC])
    package_files = {d["filename"] for d in packages}
    if not any(hits and hits[0].filename in package_files for hits in per_doc):
        return None
    # Best chunk of every document first, so the token budget drops second choices, not a package
    chunks = [hits[i] for i in range(MAX_CHUNKS_PER_DOC) for hits in per_doc if i < len(hits)]
    names = [d.get("title") or d["filename"] for d in ordered_docs if d["filename"] in package_files]
    listed = f"{', '.join(names[:-1])}, atau {names[-1]}"
    note = (f"Catatan: pelanggan tidak menyebut nama paket, padahal ketentuan {topic.label} bisa berbeda "
            f"tiap paket. Sebutkan ketentuannya per paket sesuai konteks, atau tanyakan paket mana "
            f"(pilihan: {', '.join(names)}). Jika konteks memuatnya, jangan bilang informasinya tidak ada.")
    clarification = f"Ketentuan {topic.label} bisa berbeda untuk tiap paket. Paket mana yang Anda maksud: {listed}?"
    return Found(topic.label, chunks, note, clarification, topic.ask_first)


def is_refusal(text: str) -> bool:
    """Empty, or "no information" without any figure."""
    return not text.strip() or bool(_REFUSAL_RE.search(text) and not re.search(r"\d", text))
