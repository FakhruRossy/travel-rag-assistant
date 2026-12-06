"""Regression: a cancellation table must never be cut in half, and ambiguous
money/meal questions must ask for a package instead of letting the LLM guess.

No DB, no embedding model, no API key. Tokens are estimated from the character count
(the real tokenizer is not available in CI), so the chunk layout is tried with several
estimates; the rule under test must hold for all of them.
"""
import re
from pathlib import Path

import pytest

from app.ingest.chunker import chunk_pages
from app.ingest.loader import clean_pages
from app.rag import ambiguity, llm, pipeline, retriever
from app.rag.prompt import pack_context
from app.rag.retriever import RetrievedChunk

FIXTURE = Path(__file__).parent / "fixtures" / "jepang.txt"  # copy of data/jepang.txt (fictional data)
FILENAME = "paket_jepang_7d5n.pdf"
TITLE = "Paket Jepang Sakura Klasik 7 Hari 5 Malam"
HEADING = "Kebijakan Pembatalan"

# Every row of the Jepang cancellation table (the last two are the ones that cost real money)
ROWS = (
    "Lebih dari 60 hari",
    "45 sampai 60 hari",
    "30 sampai 44 hari",
    "15 sampai 29 hari",
    "Kurang dari 15 hari atau visa ditolak setelah tiket terbit: biaya pembatalan 100%",
    "Jika visa ditolak sebelum tiket terbit",
)

# characters per token: low = many small chunks, high = few big ones (Indonesian is ~4-5)
CHARS_PER_TOKEN = (2.6, 3.0, 3.6, 4.0, 4.8, 4.9, 5.5)


def _pages() -> list[str]:
    """Split the text file the way the PDF is paged: each page ends with its 'Halaman N dari M' footer."""
    parts = re.split(r"(?m)^(Halaman \d+ dari \d+)\n", FIXTURE.read_text(encoding="utf-8"))
    return [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]


def _chunks(chars_per_token: float):
    pages = clean_pages(_pages())
    return chunk_pages(pages, FILENAME, lambda s: int(len(s) / chars_per_token) + 1)


@pytest.mark.parametrize("chars_per_token", CHARS_PER_TOKEN)
def test_cancellation_table_is_never_split(chars_per_token):
    chunks = _chunks(chars_per_token)
    with_rows = [c for c in chunks if any(r in c.body for r in ROWS)]
    assert with_rows, "cancellation table not found in any chunk"
    for c in with_rows:
        missing = [r for r in ROWS if r not in c.body]
        assert not missing, f"chunk {c.chunk_index} holds only part of the table, missing: {missing}"
        assert HEADING in " ".join(c.sections)


@pytest.mark.parametrize("chars_per_token", CHARS_PER_TOKEN)
def test_whole_table_reaches_the_llm_in_one_context_block(chars_per_token):
    chunks = [
        RetrievedChunk(content=c.text, similarity=0.9, filename=FILENAME, page=c.page,
                       section=c.section, doc_title=TITLE)
        for c in _chunks(chars_per_token)
    ]
    context, used = pack_context(chunks, 2800)
    blocks = re.split(r"(?m)^\[\d+\] Dokumen: ", context)[1:]
    holders = [b for b in blocks if "Kurang dari 15 hari" in b]
    assert holders, "the 100% row did not reach the prompt"
    assert all(all(r in b for r in ROWS) for b in holders)


def test_section_that_fits_starts_a_new_chunk_instead_of_overflowing():
    """Synthetic: 'tabel' fits in one chunk but not in the space left after 'catatan'."""
    note = " ".join(["Catatan umum paket ini berlaku untuk semua peserta."] * 6)
    table = "\n".join(f"- Baris aturan nomor {i} berisi ketentuan biaya." for i in range(1, 7))
    page = {"page": 1, "text": f"DOKUMEN UJI\nCATATAN\n{note}\nTABEL ATURAN\n{table}"}
    chunks = chunk_pages([page], "uji.pdf", lambda s: len(s.split()), chunk_size=100, overlap=10)
    with_rows = [c for c in chunks if "Baris aturan" in c.body]
    assert with_rows
    for c in with_rows:
        assert all(f"nomor {i} " in c.body for i in range(1, 7)), c.body


# ---- ambiguity: no package named -> ask which package (cancellation and meals) ----

DOCS = [
    {"id": 1, "filename": "faq_umum_agen.pdf", "title": "FAQ Umum Agen"},
    {"id": 2, "filename": "paket_bali_4d3n.pdf", "title": "Paket Bali Pesona 4 Hari 3 Malam"},
    {"id": 3, "filename": FILENAME, "title": TITLE},
    {"id": 4, "filename": "paket_labuan_bajo_3d2n.pdf", "title": "Paket Labuan Bajo Eksotis 3 Hari 2 Malam"},
]


def _pool(text: str) -> list[RetrievedChunk]:
    return [RetrievedChunk(content=text, similarity=0.85, filename=d["filename"], page=1, doc_title=d["title"])
            for d in DOCS]


@pytest.mark.parametrize("question,label", [
    ("Kalau saya batal seminggu sebelum berangkat, kena potongan berapa?", "pembatalan"),
    ("Sudah termasuk makan belum?", "makan"),
])
def test_unnamed_package_question_asks_which_package(question, label):
    found = ambiguity.find(question, _pool("Pembatalan dan makan sesuai itinerary."), DOCS)
    assert found is not None and found.topic == label
    assert found.ask_first
    assert "Paket mana" in found.clarification and "Jepang" in found.clarification


@pytest.mark.parametrize("question", [
    "Kalau saya batal seminggu sebelum berangkat paket Jepang, kena potongan berapa?",
    "Sudah termasuk makan belum di paket Bali?",
])
def test_named_package_question_is_not_ambiguous(question):
    assert ambiguity.find(question, _pool("Pembatalan dan makan sesuai itinerary."), DOCS) is None


def _stub(monkeypatch, chunk):
    calls = []
    monkeypatch.setattr(retriever, "retrieve", lambda q: [chunk])
    monkeypatch.setattr(llm, "generate", lambda messages: calls.append(messages) or llm.LLMResult("Ya.\nSUMBER_ID: 1", "stub", 5))
    return calls


def test_ask_first_skips_the_llm(monkeypatch):
    chunk = RetrievedChunk(content="x", similarity=0.9, filename=FILENAME, clarify="Paket mana?", ask_first=True)
    calls = _stub(monkeypatch, chunk)
    res = pipeline.ask("Sudah termasuk makan belum?")
    assert res.answer == "Paket mana?" and res.sources == [] and res.model is None
    assert calls == []


def test_other_topics_still_use_the_llm(monkeypatch):
    chunk = RetrievedChunk(content="x", similarity=0.9, filename=FILENAME, doc_title=TITLE, page=1,
                           clarify="Paket mana?", ask_first=False)
    calls = _stub(monkeypatch, chunk)
    res = pipeline.ask("Kapan paling lambat pelunasan?")
    assert len(calls) == 1 and res.answer.startswith("Ya.")
