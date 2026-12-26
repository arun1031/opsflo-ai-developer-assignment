"""Store and reload chunk embeddings in ChromaDB."""
from langchain_chroma import Chroma

from chunking import split_documents
from config import VECTOR_DB_DIR
from document_loader import load_documents
from embeddings import get_embeddings


def get_store():
    return Chroma(
        collection_name="maintenance_documents",
        embedding_function=get_embeddings(),
        persist_directory=str(VECTOR_DB_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index():
    """Rebuild the index without deleting the Chroma collection."""
    chunks = split_documents(load_documents())
    store = get_store()

    existing_ids = store.get()["ids"]

    if existing_ids:
        store.delete(ids=existing_ids)

    store.add_documents(chunks)
    return len(chunks)

def ensure_index():
    if not get_store().get(limit=1)["ids"]:
        build_index()
