import re
from typing import List
import logfire


def _split_oversized(text: str, chunk_size: int) -> List[str]:
    """
    Break a single oversized block into pieces ≤ chunk_size.
    Tries: newline split → sentence split → hard character cut.
    """
    if len(text) <= chunk_size:
        return [text]

    # Try splitting on newlines
    parts = text.split("\n")
    if max(len(p) for p in parts) <= chunk_size:
        return _merge_parts(parts, chunk_size, sep="\n")

    # Try splitting on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if max(len(s) for s in sentences) <= chunk_size:
        return _merge_parts(sentences, chunk_size, sep=" ")

    # Hard character cut as last resort
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _merge_parts(parts: List[str], chunk_size: int, sep: str) -> List[str]:
    """Greedily merge small parts until they approach chunk_size."""
    chunks = []
    current = ""
    for p in parts:
        if current and len(current) + len(sep) + len(p) > chunk_size:
            chunks.append(current)
            current = p
        else:
            current = current + sep + p if current else p
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
    """
    Paragraph-aware chunker with overlap.

    1. Split on double-newlines (paragraph boundaries)
    2. Sub-split any oversized paragraphs
    3. Merge small paragraphs up to chunk_size
    4. Apply overlap between consecutive chunks
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")

        # Sub-split oversized paragraphs
        segments = []
        for p in paragraphs:
            if len(p) > chunk_size:
                segments.extend(_split_oversized(p, chunk_size))
            else:
                segments.append(p)

        # Merge small segments
        raw_chunks = _merge_parts(segments, chunk_size, sep="\n\n")

        # Apply overlap
        if overlap > 0 and len(raw_chunks) > 1:
            overlapped = [raw_chunks[0]]
            for i in range(1, len(raw_chunks)):
                prev_tail = raw_chunks[i - 1][-overlap:]
                overlapped.append(prev_tail + "\n\n" + raw_chunks[i])
            raw_chunks = overlapped

        valid_chunks = [c.strip() for c in raw_chunks if c.strip()]
        logfire.info(f"✅ Generated {len(valid_chunks)} chunks")
        return valid_chunks
