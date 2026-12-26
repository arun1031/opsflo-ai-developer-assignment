"""Local embedding model. The same one is used for documents and questions."""
from functools import lru_cache

from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
