"""
test_basic.py

Basic unit tests that don't require live API credentials.
Run with: pytest tests/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.text_splitter import split_text
from utils.file_utils import is_valid_pdf, load_documents_meta, save_documents_meta
from utils.helpers import get_timestamp


def test_split_text_creates_chunks():
    pages = ["This is page one. " * 50, "This is page two. " * 50]
    chunks = split_text(pages, "sample.pdf", chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 0
    assert all(c.metadata["source"] == "sample.pdf" for c in chunks)


def test_split_text_empty_input_raises():
    try:
        split_text(["", "   "], "empty.pdf", chunk_size=200, chunk_overlap=20)
        assert False, "Expected ValueError for empty input"
    except ValueError:
        assert True


def test_is_valid_pdf_missing_file():
    assert is_valid_pdf("/path/does/not/exist.pdf") is False


def test_documents_meta_roundtrip(tmp_path):
    meta_path = tmp_path / "documents_meta.json"
    docs = [{"name": "a.pdf", "pages": 3, "chunks": 5, "uploaded_at": get_timestamp()}]
    save_documents_meta(str(meta_path), docs)
    loaded = load_documents_meta(str(meta_path))
    assert loaded == docs


def test_get_timestamp_format():
    ts = get_timestamp()
    assert len(ts) == 19  # "YYYY-MM-DD HH:MM:SS"
