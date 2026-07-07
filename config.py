"""
config.py

Central configuration for the AI RAG Chatbot project.
Loads environment variables and exposes constants used across the app.

LLM Provider: Google Gemini (free tier via Google AI Studio API key).
Chat uses langchain-google-genai's ChatGoogleGenerativeAI.
Embeddings call google-generativeai's embed_content() directly
(see rag/embeddings.py for why).
"""

import os
from dotenv import load_dotenv

load_dotenv()


def _normalize_embedding_model(raw_model: str) -> str:
    """
    Google's embedding API requires model names in the form 'models/<name>'.
    This normalizer prevents format errors regardless of whether the user
    includes the prefix in .env.
    """
    raw_model = raw_model.strip()
    if raw_model.startswith("models/"):
        return raw_model
    return f"models/{raw_model}"


class Config:
    """Application-wide configuration."""

    # --- Google Gemini Settings ---
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
    GEMINI_EMBEDDING_MODEL: str = _normalize_embedding_model(
        os.getenv("GEMINI_EMBEDDING_MODEL", "embedding-001")
    )

    # --- Paths ---
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_DIR: str = os.path.join(BASE_DIR, "uploads")
    VECTOR_STORE_DIR: str = os.path.join(BASE_DIR, "vector_store")
    FAISS_INDEX_DIR: str = os.path.join(VECTOR_STORE_DIR, "faiss_index")
    DOCS_META_PATH: str = os.path.join(VECTOR_STORE_DIR, "documents_meta.json")
    DATABASE_DIR: str = os.path.join(BASE_DIR, "database")
    DATABASE_PATH: str = os.path.join(DATABASE_DIR, "chatbot.db")

    # --- RAG Settings ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 150))
    TOP_K: int = int(os.getenv("TOP_K", 4))

    # --- App Settings ---
    APP_TITLE: str = "AI RAG Chatbot"
    APP_DESCRIPTION: str = (
        "Upload a PDF and ask questions about it. "
        "Answers are generated only from the uploaded document using RAG."
    )

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required directories if they don't exist."""
        for path in [cls.UPLOAD_DIR, cls.VECTOR_STORE_DIR, cls.DATABASE_DIR]:
            os.makedirs(path, exist_ok=True)
