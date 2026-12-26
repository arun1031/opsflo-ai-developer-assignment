"""Similarity search with scores."""
from config import SAFETY_K, TOP_K
from vector_store import get_store


def search(question, k=TOP_K, where=None):
    results = get_store().similarity_search_with_score(question, k=k, filter=where)
    return [
        {
            "text": doc.page_content,
            "source": doc.metadata["source"],
            "doc_type": doc.metadata["doc_type"],
            "score": round(1 - distance, 3),  # cosine distance -> similarity
        }
        for doc, distance in results
    ]


def search_safety(question):
    """Second search limited to safety documents (metadata filtering)."""
    return search(question, k=SAFETY_K, where={"doc_type": "safety"})
