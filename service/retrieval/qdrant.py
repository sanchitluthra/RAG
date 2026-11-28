import logfire
from qdrant_client import QdrantClient
from qdrant_client.http import models
from service.config import settings
from service.retrieval.embedding import embed_query

client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def search_enterprise_knowledge(query: str, limit: int = 8) -> list[dict]:
    """Embed a query and return the top-k nearest chunks from Qdrant."""
    try:
        query_vector = embed_query(query)

        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )

        return [
            {
                "content": res.payload.get("text", ""),
                "source": res.payload.get("source", "Unknown"),
                "score": res.score,
            }
            for res in response.points
        ]
    except Exception as e:
        logfire.error(f"❌ Qdrant Search Failed: {e}")
        return []
