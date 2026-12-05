"""Unit tests for loader cleaning and chunker (no model, DB, or network needed)."""
import math
from pathlib import Path

import pytest

from app.ingest.chunker import chunk_pages, heading_level, split_sentences
from app.ingest.loader import clean_pages, load_pdf

count = lambda s: math.ceil(len(s) / 3.3)  # rough stand-in for the real tokenizer
SAMPLES = Path(__file__).resolve().parents[1] / "data" / "pdfs"


def test_clean_removes_repeated_header_footer_and_page_numbers():
    raw = [f"Header Agen\nIsi halaman {i}.\nHalaman {i} dari 3" for i in (1, 2, 3)]
    pages = clean_pages(raw)
    assert [p["text"] for p in pages] == ["Isi halaman 1.", "Isi halaman 2.", "Isi halaman 3."]


def test_clean_joins_hyphenation_and_collapses_spaces():
    pages = clean_pages(["Perja-\nlanan   ini   menyenangkan.\nBali-\nLombok tetap."])
    assert pages[0]["text"] == "Perjalanan ini menyenangkan.\nBali-\nLombok tetap."


def test_clean_empty_pages_are_dropped():
    assert clean_pages(["   \n ", "Ada teks di sini."]) == [{"page": 2, "text": "Ada teks di sini."}]


def test_heading_levels():
    assert heading_level("RINGKASAN PAKET") == 1
    assert heading_level("Hari 2: Kintamani") == 2
    assert heading_level("Apakah harga bisa berubah?") == 2
    assert heading_level("Dewasa: Rp 4.850.000 per orang.") == 0


def test_sentence_split_keeps_abbreviations_and_prices():
    s = split_sentences("Harga Rp. 4.850.000 per orang. Anak lebih murah. 1. Tiba di bandara.")
    assert s[0] == "Harga Rp. 4.850.000 per orang."
    assert "1. Tiba di bandara." in s


def _long_pages():
    sents = " ".join(f"Kalimat nomor {i} menjelaskan fasilitas paket wisata dengan detail." for i in range(60))
    return [{"page": 1, "text": f"PAKET UJI\nRINGKASAN\n{sents}"}]


def test_chunks_respect_size_overlap_and_sentence_boundaries():
    chunks = chunk_pages(_long_pages(), "uji.pdf", count, chunk_size=200, overlap=40)
    assert len(chunks) > 2
    assert all(c.token_count <= 200 for c in chunks)
    for c in chunks:
        assert c.body.endswith(".") and c.body.startswith("Kalimat")  # never cut mid-sentence
    # consecutive chunks share trailing/leading whole sentences
    assert chunks[0].body.split(". ")[-1] in chunks[1].body


def test_metadata_and_index():
    chunks = chunk_pages(_long_pages(), "uji.pdf", count, chunk_size=200, overlap=40)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    m = chunks[0].metadata()
    assert m["filename"] == "uji.pdf" and m["section"] == "Ringkasan" and m["page"] == 1


def test_small_sections_are_packed_but_min_fill_zero_keeps_them_apart():
    pages = [{"page": 1, "text": "JUDUL DOK\nSATU\nIsi satu pendek.\nDUA\nIsi dua pendek."}]
    assert len(chunk_pages(pages, "a.pdf", count, 300, 50)) == 1
    assert len(chunk_pages(pages, "a.pdf", count, 300, 50, min_fill=0)) == 2


def test_invalid_params():
    with pytest.raises(ValueError):
        chunk_pages(_long_pages(), "x.pdf", count, chunk_size=350, overlap=300)


@pytest.mark.skipif(not SAMPLES.exists(), reason="sample PDFs missing")
def test_sample_pdfs_load_clean_and_chunk():
    for pdf in SAMPLES.glob("*.pdf"):
        pages = load_pdf(pdf)
        assert pages and all("Halaman" not in p["text"] and "Agen Wisata Fiktif Demo |" not in p["text"] for p in pages)
        chunks = chunk_pages(pages, pdf.name, count)
        assert chunks and max(c.token_count for c in chunks) <= 350
