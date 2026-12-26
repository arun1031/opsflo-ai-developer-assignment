"""All settings in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
LOG_FILE = BASE_DIR / "logs" / "retrieval_logs.json"

# 500 characters holds about one procedure; 50 overlap keeps context across cuts.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3
SAFETY_K = 2
# Cosine similarity (1 = identical). Tune with test_questions.py.
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))
# Lower for safety text: showing an extra warning is better than missing one.
SAFETY_MIN_SCORE = float(os.getenv("SAFETY_MIN_SCORE", "0.25"))

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
