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
    """Rebuild from scratch so re-running never creates duplicate chunks."""
    chunks = split_documents(load_documents())
    get_store().delete_collection()
    get_store().add_documents(chunks)
    return len(chunks)


def ensure_index():
    if not get_store().get(limit=1)["ids"]:
        build_index()
