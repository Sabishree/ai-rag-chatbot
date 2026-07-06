"""
embeddings.py

Generates vector embeddings using Google's official generative-ai SDK
(google.generativeai.embed_content) directly, wrapped in a LangChain-
compatible Embeddings class so it plugs into FAISS unchanged.

ROOT CAUSE OF THE PREVIOUS 404s:
Chat worked but every embedding model name (text-embedding-004,
embedding-001, with or without 'models/' prefix) returned 404. That
ruled out model naming — the actual problem was the installed
langchain-google-genai package's GoogleGenerativeAIEmbeddings wrapper,
which in some versions builds requests against a stale/incorrect
endpoint for embedContent. ChatGoogleGenerativeAI uses a different
code path, which is why chat worked fine with the same API key.

FIX: call google.generativeai.embed_content() directly — this is
Google's current, supported method for embeddings — instead of routing
through LangChain's embedding wrapper.
"""

from typing import List

import google.generativeai as genai
from langchain_core.embeddings import Embeddings

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class GeminiEmbeddings(Embeddings):
    """
    Minimal LangChain-compatible Embeddings implementation backed directly
    by google.generativeai.embed_content(). Implements the two methods
    (embed_documents, embed_query) that FAISS and LangChain require.
    """

    def __init__(self, model: str, api_key: str) -> None:
        genai.configure(api_key=api_key)
        self.model = model  # must be in the form 'models/<name>'

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document chunks using the retrieval_document task type."""
        vectors: List[List[float]] = []
        for text in texts:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_document",
            )
            vectors.append(result["embedding"])
        return vectors

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string using the retrieval_query task type."""
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="retrieval_query",
        )
        return result["embedding"]


class EmbeddingService:
    """Wraps GeminiEmbeddings, using a model this API key actually supports."""

    def __init__(self) -> None:
        if not Config.GOOGLE_API_KEY:
            logger.error("GOOGLE_API_KEY is missing from .env")
            raise RuntimeError(
                "GOOGLE_API_KEY is missing. Get a free key from Google AI Studio "
                "(https://aistudio.google.com/app/apikey) and add it to your .env file."
            )
        genai.configure(api_key=Config.GOOGLE_API_KEY)
        preferred = self._normalize(Config.GEMINI_EMBEDDING_MODEL)
        self.model_name = self._discover_embedding_model(preferred)
        self.embeddings = self._build_client(self.model_name)

    @staticmethod
    def _normalize(raw_model: str) -> str:
        """Ensure the model name has the required 'models/' prefix."""
        raw_model = raw_model.strip()
        return raw_model if raw_model.startswith("models/") else f"models/{raw_model}"

    @staticmethod
    def _discover_embedding_model(preferred: str) -> str:
        """
        Ask Google directly which models THIS API key supports for embedContent,
        instead of guessing a hardcoded name. Model availability is granted
        per API key/project and varies — hardcoding a name is what caused the
        repeated 404s. This queries ground truth once at startup.
        """
        try:
            available = [
                m.name
                for m in genai.list_models()
                if "embedContent" in getattr(m, "supported_generation_methods", [])
            ]
        except Exception as e:
            logger.error(f"Could not list Gemini models for this API key: {e}")
            raise RuntimeError(
                "Could not reach Google AI Studio to list available models. "
                "Check your GOOGLE_API_KEY and internet connection."
            ) from e

        if not available:
            raise RuntimeError(
                "Your Google AI Studio API key has no models enabled that support "
                "embedContent. Generate a new key at https://aistudio.google.com/app/apikey "
                "and make sure the Generative Language API is enabled for it."
            )

        if preferred in available:
            logger.info(f"Using configured embedding model '{preferred}'.")
            return preferred

        logger.warning(
            f"Configured embedding model '{preferred}' is not available for this API key. "
            f"Models that ARE available: {available}. Using '{available[0]}' instead."
        )
        return available[0]

    def _build_client(self, model_name: str) -> GeminiEmbeddings:
        try:
            return GeminiEmbeddings(model=model_name, api_key=Config.GOOGLE_API_KEY)
        except Exception as e:
            logger.error(f"Failed to initialize Gemini embedding client '{model_name}': {e}")
            raise RuntimeError(
                "Could not initialize the Gemini embedding model. Check your GOOGLE_API_KEY in .env."
            ) from e

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of text chunks."""
        try:
            return self.embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise RuntimeError("Failed to generate embeddings for the document.") from e

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        try:
            return self.embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"Query embedding failed: {e}")
            raise RuntimeError("Failed to generate embedding for the question.") from e
