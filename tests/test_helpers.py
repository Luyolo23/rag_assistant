"""Unit tests for the pure helper functions (no database or API keys needed).

Run with:  pytest
"""

from app.services.ingestion import clean_text
from app.services.prompting import (
    extract_citation_numbers,
    format_context,
    normalize_citations,
)
from app.services.retrieval import RetrievedChunk


def make_chunk(text: str, page: int = 1, filename: str = "guide.pdf") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1, document_id=1, filename=filename, page_number=page, content=text, score=0.9
    )


# --- clean_text ---------------------------------------------------------------

def test_clean_text_removes_nul_bytes():
    assert clean_text("hello\x00 world") == "hello world"


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\t\tc\n\n\n\nd") == "a b c\n\nd"


# --- format_context -----------------------------------------------------------

def test_format_context_numbers_chunks_and_includes_source():
    context = format_context([make_chunk("First.", page=3), make_chunk("Second.", page=7)])
    assert "[1] (source: guide.pdf, page 3)\nFirst." in context
    assert "[2] (source: guide.pdf, page 7)\nSecond." in context


# --- extract_citation_numbers -------------------------------------------------

def test_extract_single_and_adjacent_citations():
    assert extract_citation_numbers("Fact one [1]. Fact two [2][3].", max_ref=3) == {1, 2, 3}


def test_extract_comma_separated_citations():
    assert extract_citation_numbers("Both agree [1, 2].", max_ref=5) == {1, 2}


def test_extract_ignores_out_of_range_numbers():
    # The model invented [9] and [0]; only [2] is a real excerpt.
    assert extract_citation_numbers("See [9], [0] and [2].", max_ref=3) == {2}


def test_extract_returns_empty_set_when_no_citations():
    assert extract_citation_numbers("No brackets here.", max_ref=3) == set()


def test_extract_fullwidth_bracket_citations():
    # Some models (e.g. gpt-oss) emit full-width brackets instead of [n].
    assert extract_citation_numbers("Fact one 【1】. Both 【2, 3】.", max_ref=4) == {1, 2, 3}


def test_extract_citations_with_line_range_suffix():
    answer = "Fact one 【1†L1-L4】. Fact two 【5†L13-L15】【9†L1-L2】."
    assert extract_citation_numbers(answer, max_ref=5) == {1, 5}


def test_normalize_citations_converts_all_markers():
    raw = "First 【1†L1-L4】 and 【2, 3】, then [4] and 【5】."
    assert normalize_citations(raw) == "First [1] and [2, 3], then [4] and [5]."


def test_normalize_citations_leaves_other_brackets_alone():
    assert normalize_citations("Array [a, b] and [1].") == "Array [a, b] and [1]."
