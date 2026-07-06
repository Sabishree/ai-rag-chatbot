"""
llm.py

Wraps the chat LLM call using Google Gemini (free tier).
"""

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMService:
    """Handles calls to the Gemini chat model for answer generation."""

    def __init__(self) -> None:
        self.llm = self._init_llm()

    def _init_llm(self):
        if not Config.GOOGLE_API_KEY:
            logger.error("GOOGLE_API_KEY is missing from .env")
            raise RuntimeError(
                "GOOGLE_API_KEY is missing. Get a free key from Google AI Studio "
                "(https://aistudio.google.com/app/apikey) and add it to your .env file."
            )
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=Config.GEMINI_CHAT_MODEL,
                google_api_key=Config.GOOGLE_API_KEY,
                temperature=0,
            )
        except Exception as e:
            logger.error(f"Failed to initialize Gemini LLM: {e}")
            raise RuntimeError(
                "Could not initialize the Gemini language model. Check your GOOGLE_API_KEY in .env."
            ) from e

    def generate_answer(self, prompt: str) -> str:
        """Generate an answer from the LLM given a fully-formed prompt."""
        try:
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise RuntimeError("Failed to get a response from the AI model. Please try again.") from e
