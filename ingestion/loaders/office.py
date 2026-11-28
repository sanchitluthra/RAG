import logfire
from unstructured.partition.auto import partition


def parse_office(file_path: str) -> str:
    """
    Parse Office documents (.docx, .pptx) using the Unstructured library.
    Automatically detects format and splits on structural boundaries
    (headings, paragraphs, list items, tables).
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        try:
            elements = partition(filename=file_path)
            full_text = "\n".join(str(el) for el in elements)

            if not full_text.strip():
                logfire.warning(f"⚠️ Unstructured returned empty text for {file_path}")
            else:
                logfire.info(f"✅ Parsed {len(full_text)} characters from {file_path}")

            return full_text
        except Exception as e:
            logfire.error(f"❌ Office Parse Failed: {e}")
            raise
