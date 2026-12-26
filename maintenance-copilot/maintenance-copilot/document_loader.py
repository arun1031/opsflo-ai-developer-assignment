"""Read every .txt file and keep its name and type as metadata."""
from langchain_core.documents import Document

from config import DOCUMENTS_DIR


def load_documents():
    documents = []
    for path in sorted(DOCUMENTS_DIR.glob("*.txt")):
        doc_type = "safety" if "safety" in path.stem else "maintenance"
        documents.append(Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": path.name, "doc_type": doc_type},
        ))
    if not documents:
        raise FileNotFoundError(f"No .txt files found in {DOCUMENTS_DIR}")
    return documents
