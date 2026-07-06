"""
text_splitter.py

Splits extracted document text into overlapping chunks for embedding.
"""

from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from utils.logger import get_logger

logger = get_logger(__name__)


def split_text(
    pages_text: List[str],
    document_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> List[Document]:
    """
    Split pages of text into overlapping LangChain Document chunks.

    Args:
        pages_text: list of raw text, one entry per PDF page.
        document_name: name of the source document (stored as metadata).
        chunk_size: max characters per chunk.
        chunk_overlap: character overlap between consecutive chunks.

    Returns:
        List[Document]: chunked documents with 'source' and 'page' metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: List[Document] = []
    for page_num, page_text in enumerate(pages_text, start=1):
        if not page_text.strip():
            continue
        for chunk in splitter.split_text(page_text):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": document_name, "page": page_num},
                )
            )

    if not documents:
        raise ValueError("Document produced no usable text chunks after splitting.")

    logger.info(f"Split '{document_name}' into {len(documents)} chunks.")
    return documents
