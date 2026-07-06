"""
database.py

SQLite database manager (via SQLAlchemy) for chat history.
"""

from datetime import datetime
from typing import List, Dict

from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, delete
from sqlalchemy.orm import declarative_base, sessionmaker

from utils.logger import get_logger

logger = get_logger(__name__)

Base = declarative_base()


class ChatHistory(Base):
    """ORM model for the chat_history table."""

    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    question = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    document_name = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """Handles all SQLite operations for the chat_history table."""

    def __init__(self, db_path: str) -> None:
        self.engine = create_engine(f"sqlite:///{db_path}")
        self.Session = sessionmaker(bind=self.engine)
        self.init_db()

    def init_db(self) -> None:
        """Create the chat_history table if it doesn't exist."""
        try:
            Base.metadata.create_all(self.engine)
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise RuntimeError("Failed to initialize the database.") from e

    def save_chat(self, question: str, answer: str, document_name: str) -> None:
        """Save a Q&A pair to the database."""
        session = self.Session()
        try:
            session.add(ChatHistory(question=question, answer=answer, document_name=document_name))
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to save chat: {e}")
            raise RuntimeError("Failed to save chat history.") from e
        finally:
            session.close()

    def get_chat_history(self) -> List[Dict]:
        """Fetch all chat history rows, most recent first."""
        session = self.Session()
        try:
            rows = session.query(ChatHistory).order_by(ChatHistory.created_at.desc()).all()
            return [
                {
                    "id": row.id,
                    "question": row.question,
                    "answer": row.answer,
                    "document_name": row.document_name,
                    "created_at": row.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                }
                for row in rows
            ]
        except Exception as e:
            logger.error(f"Failed to fetch chat history: {e}")
            raise RuntimeError("Failed to load chat history.") from e
        finally:
            session.close()

    def clear_chat_history(self) -> None:
        """Delete all chat history rows."""
        session = self.Session()
        try:
            session.execute(delete(ChatHistory))
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to clear chat history: {e}")
            raise RuntimeError("Failed to clear chat history.") from e
        finally:
            session.close()

    def delete_by_document(self, document_name: str) -> None:
        """Delete chat history rows associated with a specific document."""
        session = self.Session()
        try:
            session.execute(delete(ChatHistory).where(ChatHistory.document_name == document_name))
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to delete chat history for {document_name}: {e}")
            raise RuntimeError("Failed to delete chat history for this document.") from e
        finally:
            session.close()
