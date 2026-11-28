import time
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from service.config import settings

BATCH_SIZE = 10
GEMINI_DIM = 3072
MAX_ATTEMPTS = 6
BATCH_PAUSE = 1.5

_active_model = None


def _init():
    """Initialise Gemini embedding model once per process."""
    global _active_model
    if _active_model is not None:
        return

    try:
        _active_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        _active_model.embed_query("probe")
        logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
    except Exception as e:
        logfire.error(f"Gemini embedding init failed: {e}")
        raise


def get_embedding_dim() -> int:
    _init()
    return GEMINI_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed a batch with long backoff retry on rate limits."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _active_model.embed_documents(batch)
        except Exception as e:
            err = str(e).lower()
            is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
            if is_rate_limit and attempt < MAX_ATTEMPTS - 1:
                wait = 20 * (attempt + 1)  # 20, 40, 60, 80, 100 seconds
                logfire.warning(
                    f"Gemini rate limit — retrying in {wait}s (attempt {attempt + 1}/{MAX_ATTEMPTS})."
                )
                time.sleep(wait)
            else:
                logfire.error(f"Gemini embedding failed: {e}")
                raise
    raise RuntimeError(f"Gemini rate limit persisted after {MAX_ATTEMPTS} attempts.")


def embed_query(query: str) -> list[float]:
    _init()
    return _active_model.embed_query(query)


def embed_texts(texts: list[str]) -> list[list[float]]:
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
        time.sleep(BATCH_PAUSE)  # stay under the free-tier rate limit
    return all_embeddings