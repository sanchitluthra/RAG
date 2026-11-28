import os
import time
import logfire
from flashrank import Ranker, RerankRequest

_ranker = None
CACHE_DIR = os.path.expanduser("~/.cache/flashrank")


def _get_ranker() -> Ranker:
    """Lazy-init the FlashRank cross-encoder (ms-marco-MiniLM-L-6-v2, ONNX)."""
    global _ranker
    if _ranker is None:
        logfire.info("🧠 Initializing FlashRank reranker...")
        try:
            _ranker = Ranker(cache_dir=CACHE_DIR)
        except Exception:
            _ranker = Ranker()
    return _ranker


def rerank_documents(query: str, documents: list[str], top_n: int = 5) -> list[str]:
    """
    Re-score documents against the query using a cross-encoder and return
    the top_n most relevant chunks.
    """
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"📡 Reranking {len(documents)} docs via FlashRank cross-encoder...")

    try:
        ranker = _get_ranker()
        passages = [{"id": i, "text": doc} for i, doc in enumerate(documents)]
        results = ranker.rerank(RerankRequest(query=query, passages=passages))

        reranked_docs = [res["text"] for res in results[:top_n]]

        duration = time.time() - start_time
        top_score = results[0]["score"] if results else "N/A"
        logfire.info(f"✅ Reranked in {duration:.2f}s. Top score: {top_score}")
        return reranked_docs

    except Exception as e:
        logfire.error(f"❌ Reranking Failed: {e}")
        return documents[:top_n]
