"""
retriever.py

Retrieves the top-K most relevant chunks for a given question.
"""

from typing import List, Optional

from langchain.docstore.document import Document


def retrieve_top_k(
    vector_store_service,
    question: str,
    top_k: int,
    document_name: Optional[str] = None,
) -> List[Document]:
    """Retrieve the top-K relevant chunks for a question from the vector store."""
    return vector_store_service.similarity_search(question, k=top_k, document_name=document_name)
