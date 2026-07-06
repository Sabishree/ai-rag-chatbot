"""
pdf_loader.py

Handles PDF text extraction.
"""

from typing import List

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from utils.logger import get_logger

logger = get_logger(__name__)


class PDFLoader:
    """Loads a PDF file and extracts its raw text content, page by page."""

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path

    def extract_text(self) -> List[str]:
        """
        Extract text from the PDF, page by page.

        Returns:
            List[str]: one string per page.

        Raises:
            ValueError: if the PDF is corrupted, empty, or has no extractable text.
        """
        try:
            reader = PdfReader(self.file_path)
        except PdfReadError as e:
            logger.error(f"Corrupted PDF: {self.file_path} | {e}")
            raise ValueError("The uploaded PDF appears to be corrupted and could not be read.") from e
        except Exception as e:
            logger.error(f"Failed to open PDF: {self.file_path} | {e}")
            raise ValueError("Could not open the uploaded PDF.") from e

        if len(reader.pages) == 0:
            raise ValueError("The uploaded PDF has no pages.")

        pages_text: List[str] = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as e:
                logger.warning(f"Failed to extract text from page {i}: {e}")
                text = ""
            pages_text.append(text)

        if not any(t.strip() for t in pages_text):
            raise ValueError(
                "No extractable text was found in this PDF. It may be a scanned/image-only document."
            )

        logger.info(f"Extracted text from {len(pages_text)} pages: {self.file_path}")
        return pages_text
