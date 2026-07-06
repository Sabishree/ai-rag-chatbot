"""
prompt.py

Builds the RAG prompt template that constrains the LLM to answer only
from retrieved context, never hallucinating beyond it.
"""

from typing import List

from langchain.docstore.document import Document

RAG_PROMPT_TEMPLATE = """You are an assistant that answers questions using ONLY the context below.
If the answer is not present in the context, respond exactly with:
"I couldn't find this information in the uploaded document."
Never make up information that is not in the context.

Context:
{context}

Question:
{question}

Answer:"""


def build_prompt(chunks: List[Document], question: str) -> str:
    """Fill the RAG prompt template with retrieved chunks and the question."""
    context = "\n\n---\n\n".join(chunk.page_content for chunk in chunks)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)
