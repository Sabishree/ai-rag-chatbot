"""
rag_pipeline.py

Orchestrates the full RAG flow: retrieval -> prompt -> LLM -> answer.
"""

from typing import Dict, List, Optional

from rag.retriever import retrieve_top_k
from rag.prompt import build_prompt
from utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    """Ties together the vector store, prompt builder, and LLM service."""

    def __init__(self, vector_store_service, llm_service, top_k: int) -> None:
        self.vector_store_service = vector_store_service
        self.llm_service = llm_service
        self.top_k = top_k

    def run(self, question: str, document_name: Optional[str] = None) -> Dict[str, object]:
        """
        Run the full RAG pipeline for a question.

        Args:
            question: the user's question.
            document_name: if provided, restricts retrieval to this document only.

        Returns:
            dict with keys 'answer' (str) and 'sources' (List[dict]).
        """
        if not question or not question.strip():
            raise ValueError("Please enter a question.")

        chunks = retrieve_top_k(self.vector_store_service, question, self.top_k, document_name)

        if not chunks:
            return {
                "answer": "I couldn't find this information in the uploaded document.",
                "sources": [],
            }

        prompt = build_prompt(chunks, question)
        answer = self.llm_service.generate_answer(prompt)

        sources: List[Dict] = [
            {
                "content": chunk.page_content,
                "document": chunk.metadata.get("source", "unknown"),
                "page": chunk.metadata.get("page", "?"),
            }
            for chunk in chunks
        ]

        logger.info(f"RAG pipeline answered question: '{question[:50]}...'")
        return {"answer": answer, "sources": sources}
