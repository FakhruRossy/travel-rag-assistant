from app.rag.citations import source_line, split_answer
from tests.helpers import chunk

USED = [chunk(1, page=1), chunk(2, page=2),
        chunk(3, filename="faq_umum.pdf", title="FAQ Umum", page=1)]


def test_only_cited_chunks_become_sources():
    text, cited = split_answer("Harga Rp 4.850.000.\nSUMBER_ID: 1", USED)
    assert text == "Harga Rp 4.850.000."
    assert cited == [USED[0]]
    assert source_line(cited) == "Sumber: Paket Bali, hlm. 1"


def test_refusal_marker_gives_no_source_line():
    text, cited = split_answer("Maaf, saya tidak memiliki informasi itu.\n**SUMBER_ID:** -", USED)
    assert cited == [] and source_line(cited) == ""
    assert "SUMBER" not in text.upper()


def test_plain_refusal_overrides_listed_ids():
    _, cited = split_answer("Maaf, saya tidak bisa membantu dengan itu.\nSUMBER_ID: 1,2", USED)
    assert cited == []


def test_marker_variants_and_invalid_ids():
    text, cited = split_answer("Bisa dicicil. \u3010x\u3011 SUMBER_ID: [3], [9], [0]", USED)
    assert text == "Bisa dicicil." and cited == [USED[2]]


def test_model_written_source_line_is_replaced():
    text, cited = split_answer("DP 30%.\nSumber: Dokumen Karangan, hlm. 7\nSUMBER_ID: 2", USED)
    assert "Karangan" not in text and cited == [USED[1]]


def test_fallback_matches_title_and_page_without_marker():
    _, cited = split_answer("DP 30%.\nSumber: Paket Bali, hlm. 2", USED)
    assert cited == [USED[1]]


def test_no_marker_and_no_match_means_no_sources():
    text, cited = split_answer("Jawaban tanpa penanda.\nSumber:", USED)
    assert text == "Jawaban tanpa penanda." and cited == []
