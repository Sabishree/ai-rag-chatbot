"""
vector_store.py

Manages the FAISS vector index: creation, saving, loading, search, and deletion.
"""

import os
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreService:
    """Wraps a FAISS index for storing and searching document embeddings."""

    def __init__(self, index_path: str, embedding_service) -> None:
        self.index_path = index_path
        self.embedding_service = embedding_service
        self.store: Optional[FAISS] = None
        self._try_load()

    def _try_load(self) -> None:
        """Load an existing FAISS index from disk if present."""
        if os.path.exists(os.path.join(self.index_path, "index.faiss")):
            try:
                self.store = FAISS.load_local(
                    self.index_path,
                    self.embedding_service.embeddings,
                    allow_dangerous_deserialization=True,
                )
                logger.info("Loaded existing FAISS index from disk.")
            except Exception as e:
                logger.warning(f"Could not load existing FAISS index, starting fresh: {e}")
                self.store = None

    def add_documents(self, documents: List[Document]) -> None:
        """Add new document chunks to the index (creating it if it doesn't exist yet)."""
        if not documents:
            raise ValueError("No chunks to add to the vector store.")
        try:
            if self.store is None:
                self.store = FAISS.from_documents(documents, self.embedding_service.embeddings)
            else:
                self.store.add_documents(documents)
            self._save()
            logger.info(f"Added {len(documents)} chunks to the FAISS index.")
        except Exception as e:
            logger.error(f"Failed to add documents to FAISS index: {e}")
            raise RuntimeError("Failed to store document embeddings.") from e

    def _save(self) -> None:
        os.makedirs(self.index_path, exist_ok=True)
        self.store.save_local(self.index_path)

    def similarity_search(
        self, query: str, k: int = 4, document_name: Optional[str] = None
    ) -> List[Document]:
        """Return the top-k most relevant chunks for a query, optionally scoped to one document."""
        if self.store is None:
            raise RuntimeError("No documents have been indexed yet. Please upload a PDF first.")
        try:
            if document_name:
                return self.store.similarity_search(query, k=k, filter={"source": document_name})
            return self.store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            raise RuntimeError("Failed to search the document index.") from e

    def delete_document(self, document_name: str) -> None:
        """Remove all chunks belonging to a specific document from the index."""
        if self.store is None:
            return
        try:
            ids_to_delete = [
                doc_id
                for doc_id, doc in self.store.docstore._dict.items()
                if doc.metadata.get("source") == document_name
            ]
            if ids_to_delete:
                self.store.delete(ids_to_delete)
                self._save()
                logger.info(f"Deleted {len(ids_to_delete)} chunks for document '{document_name}'.")
        except Exception as e:
            logger.error(f"Failed to delete document '{document_name}' from index: {e}")
            raise RuntimeError("Failed to remove document from the vector store.") from e

    def has_documents(self) -> bool:
        """Whether the index currently holds any vectors."""
        return self.store is not None
