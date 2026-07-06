"""
file_utils.py

File-handling utilities: saving uploads, validating PDFs, deleting files,
and persisting document metadata (JSON-backed, no extra DB table needed).
"""

import os
import json
from typing import List, Dict

from pypdf import PdfReader

from utils.logger import get_logger

logger = get_logger(__name__)


def save_uploaded_file(uploaded_file, upload_dir: str) -> str:
    """Save a Streamlit UploadedFile to disk and return its path."""
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    logger.info(f"Saved uploaded file to {file_path}")
    return file_path


def is_valid_pdf(file_path: str) -> bool:
    """Check whether a file is a valid, non-corrupted, non-empty PDF."""
    try:
        reader = PdfReader(file_path)
        return len(reader.pages) > 0
    except Exception as e:
        logger.error(f"Invalid PDF: {file_path} | {e}")
        return False


def delete_file(file_path: str) -> None:
    """Delete a file from disk if it exists."""
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info(f"Deleted file: {file_path}")


def load_documents_meta(meta_path: str) -> List[Dict]:
    """Load document metadata (name, pages, chunks, size, uploaded_at) from JSON."""
    if not os.path.exists(meta_path):
        return []
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"Could not read documents metadata, starting fresh: {e}")
        return []


def save_documents_meta(meta_path: str, documents: List[Dict]) -> None:
    """Persist document metadata to JSON."""
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(documents, f, indent=2)
