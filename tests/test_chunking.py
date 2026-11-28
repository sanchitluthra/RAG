"""
Unit tests for the text chunking logic.
Run with: pytest tests/test_chunking.py -v
"""

from ingestion.chunking.splitters import chunk_text, _split_oversized, _merge_parts


class TestChunkText:
    def test_empty_string_returns_empty(self):
        assert chunk_text("") == []

    def test_whitespace_only_returns_empty(self):
        assert chunk_text("   \n\n  ") == []

    def test_short_text_single_chunk(self):
        text = "Kubernetes is a container orchestration platform."
        chunks = chunk_text(text, chunk_size=1500, overlap=200)
        assert len(chunks) == 1
        assert "Kubernetes" in chunks[0]

    def test_long_text_produces_multiple_chunks(self):
        text = ("A" * 800 + "\n\n") * 5  # ~4000 chars with paragraph breaks
        chunks = chunk_text(text, chunk_size=1500, overlap=200)
        assert len(chunks) > 1

    def test_overlap_is_applied(self):
        # Two paragraphs that individually fit but together exceed chunk_size
        para1 = "First paragraph. " * 60   # ~1020 chars
        para2 = "Second paragraph. " * 60
        text = para1 + "\n\n" + para2
        chunks = chunk_text(text, chunk_size=1200, overlap=200)
        if len(chunks) > 1:
            # Second chunk should contain the tail of the first chunk as overlap
            assert chunks[0][-150:] in chunks[1]

    def test_no_chunk_exceeds_size_plus_overlap(self):
        text = "Word " * 2000  # ~10000 chars
        chunks = chunk_text(text, chunk_size=1500, overlap=200)
        # Each chunk can be at most chunk_size + overlap
        for chunk in chunks:
            assert len(chunk) <= 1500 + 200 + 10  # small buffer for newline joins


class TestSplitOversized:
    def test_small_text_returned_as_is(self):
        result = _split_oversized("short text", chunk_size=100)
        assert result == ["short text"]

    def test_oversized_text_is_split(self):
        text = "A" * 500
        result = _split_oversized(text, chunk_size=100)
        assert len(result) > 1
        assert all(len(r) <= 100 for r in result)


class TestMergeParts:
    def test_small_parts_are_merged(self):
        parts = ["a", "b", "c", "d"]
        result = _merge_parts(parts, chunk_size=10, sep=" ")
        assert len(result) < len(parts)

    def test_large_parts_stay_separate(self):
        parts = ["a" * 50, "b" * 50]
        result = _merge_parts(parts, chunk_size=60, sep=" ")
        assert len(result) == 2

