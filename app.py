"""
app.py

Streamlit entry point for the AI RAG Chatbot.
Wires together PDF loading -> chunking -> embeddings -> FAISS -> retrieval
-> LLM -> chat history, with error handling at every step.
"""

import os
import streamlit as st

from config import Config
from rag.pdf_loader import PDFLoader
from rag.text_splitter import split_text
from rag.embeddings import EmbeddingService
from rag.vector_store import VectorStoreService
from rag.llm import LLMService
from rag.rag_pipeline import RAGPipeline
from database.database import DatabaseManager
from utils.file_utils import (
    save_uploaded_file,
    is_valid_pdf,
    delete_file,
    load_documents_meta,
    save_documents_meta,
)
from utils.helpers import get_timestamp
from utils.logger import get_logger

logger = get_logger(__name__)

Config.ensure_directories()

st.set_page_config(page_title=Config.APP_TITLE, page_icon="🤖", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources (created once per session, not on every rerun)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_embedding_service():
    return EmbeddingService()


@st.cache_resource(show_spinner=False)
def get_vector_store_service(_embedding_service):
    return VectorStoreService(Config.FAISS_INDEX_DIR, _embedding_service)


@st.cache_resource(show_spinner=False)
def get_llm_service():
    return LLMService()


@st.cache_resource(show_spinner=False)
def get_db_manager():
    return DatabaseManager(Config.DATABASE_PATH)


def get_rag_pipeline(vector_store_service, llm_service) -> RAGPipeline:
    return RAGPipeline(vector_store_service, llm_service, Config.TOP_K)


def init_services():
    """Initialize all backend services, surfacing credential/config errors cleanly."""
    try:
        embedding_service = get_embedding_service()
        vector_store_service = get_vector_store_service(embedding_service)
        llm_service = get_llm_service()
        db_manager = get_db_manager()
        return embedding_service, vector_store_service, llm_service, db_manager, None
    except Exception as e:
        logger.error(f"Service initialization failed: {e}")
        return None, None, None, None, str(e)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_session_state(db_manager) -> None:
    if "uploaded_documents" not in st.session_state:
        st.session_state.uploaded_documents = load_documents_meta(Config.DOCS_META_PATH)
    if "chat_history" not in st.session_state:
        try:
            st.session_state.chat_history = db_manager.get_chat_history() if db_manager else []
        except Exception as e:
            st.session_state.chat_history = []
            logger.error(f"Could not load chat history on startup: {e}")
    if "current_answer" not in st.session_state:
        st.session_state.current_answer = None
    if "current_sources" not in st.session_state:
        st.session_state.current_sources = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar(vector_store_service, embedding_service, db_manager) -> None:
    with st.sidebar:
        st.header("📁 Documents")

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Upload a PDF document to ask questions about it.",
        )

        if uploaded_file is not None:
            existing_names = [d["name"] for d in st.session_state.uploaded_documents]
            if uploaded_file.name in existing_names:
                st.info(f"'{uploaded_file.name}' is already uploaded.")
            else:
                with st.spinner(f"Processing '{uploaded_file.name}'..."):
                    try:
                        file_path = save_uploaded_file(uploaded_file, Config.UPLOAD_DIR)

                        if not is_valid_pdf(file_path):
                            delete_file(file_path)
                            st.error("This file is not a valid or is a corrupted PDF.")
                        else:
                            loader = PDFLoader(file_path)
                            pages_text = loader.extract_text()

                            chunks = split_text(
                                pages_text,
                                uploaded_file.name,
                                Config.CHUNK_SIZE,
                                Config.CHUNK_OVERLAP,
                            )

                            vector_store_service.add_documents(chunks)

                            doc_meta = {
                                "name": uploaded_file.name,
                                "pages": len(pages_text),
                                "chunks": len(chunks),
                                "uploaded_at": get_timestamp(),
                            }
                            st.session_state.uploaded_documents.append(doc_meta)
                            save_documents_meta(Config.DOCS_META_PATH, st.session_state.uploaded_documents)

                            st.success(f"'{uploaded_file.name}' processed: {len(pages_text)} pages, {len(chunks)} chunks.")
                            st.rerun()

                    except ValueError as e:
                        # Corrupted / empty PDF, no usable text, etc.
                        st.error(str(e))
                        logger.warning(f"Upload validation error: {e}")
                    except RuntimeError as e:
                        # Embedding / vector store failures
                        st.error(str(e))
                        logger.error(f"Upload processing error: {e}")
                    except Exception as e:
                        st.error("Something went wrong while processing the PDF.")
                        logger.error(f"Unexpected upload error: {e}")

        st.subheader("Uploaded Documents")
        if st.session_state.uploaded_documents:
            for doc in st.session_state.uploaded_documents:
                col1, col2 = st.columns([3, 1])
                col1.write(f"📄 {doc['name']}")
                if col2.button("🗑️", key=f"delete_{doc['name']}"):
                    try:
                        vector_store_service.delete_document(doc["name"])
                        delete_file(os.path.join(Config.UPLOAD_DIR, doc["name"]))
                        if db_manager:
                            db_manager.delete_by_document(doc["name"])
                        st.session_state.uploaded_documents = [
                            d for d in st.session_state.uploaded_documents if d["name"] != doc["name"]
                        ]
                        save_documents_meta(Config.DOCS_META_PATH, st.session_state.uploaded_documents)
                        st.session_state.chat_history = db_manager.get_chat_history() if db_manager else []
                        st.success(f"Deleted '{doc['name']}'.")
                        st.rerun()
                    except Exception as e:
                        st.error("Failed to delete this document.")
                        logger.error(f"Delete error: {e}")

                with st.expander("📊 Stats"):
                    st.caption(f"Pages: {doc.get('pages', '?')}")
                    st.caption(f"Chunks: {doc.get('chunks', '?')}")
                    st.caption(f"Uploaded: {doc.get('uploaded_at', '?')}")
        else:
            st.caption("No documents uploaded yet.")

        st.divider()

        if st.button("🧹 Clear Chat History", use_container_width=True):
            try:
                if db_manager:
                    db_manager.clear_chat_history()
                st.session_state.chat_history = []
                st.session_state.current_answer = None
                st.session_state.current_sources = []
                st.success("Chat history cleared.")
                st.rerun()
            except Exception as e:
                st.error("Failed to clear chat history.")
                logger.error(f"Clear chat history error: {e}")

        st.divider()

        with st.expander("ℹ️ About this Project"):
            st.write(
                """
                **AI RAG Chatbot** lets you upload a PDF and ask questions
                about its content. It uses Retrieval-Augmented Generation
                (RAG) so answers are grounded only in the uploaded document.

                **Tech stack:** Streamlit, LangChain, FAISS, Google Gemini, SQLite
                """
            )


# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

def render_main_page(vector_store_service, llm_service, db_manager) -> None:
    st.title(f"🤖 {Config.APP_TITLE}")
    st.write(Config.APP_DESCRIPTION)

    st.divider()

    doc_names = [d["name"] for d in st.session_state.uploaded_documents]
    scope_options = ["All Documents"] + doc_names
    scope = st.selectbox("Ask within", scope_options, disabled=not doc_names)
    document_filter = None if scope == "All Documents" else scope

    question = st.text_input(
        "Ask a question about your uploaded document",
        placeholder="e.g. What is the main conclusion of this document?",
    )
    ask_clicked = st.button("Ask", type="primary")

    if ask_clicked:
        if not doc_names:
            st.warning("Please upload a PDF first.")
        elif not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    rag_pipeline = get_rag_pipeline(vector_store_service, llm_service)
                    result = rag_pipeline.run(question, document_name=document_filter)

                    st.session_state.current_answer = result["answer"]
                    st.session_state.current_sources = result["sources"]

                    if db_manager:
                        db_manager.save_chat(
                            question=question,
                            answer=result["answer"],
                            document_name=document_filter or "All Documents",
                        )
                        st.session_state.chat_history = db_manager.get_chat_history()

                except ValueError as e:
                    st.warning(str(e))
                except RuntimeError as e:
                    st.error(str(e))
                    logger.error(f"RAG pipeline error: {e}")
                except Exception as e:
                    st.error("Something went wrong while generating the answer.")
                    logger.error(f"Unexpected ask error: {e}")

    if st.session_state.current_answer:
        st.subheader("💬 AI Answer")
        with st.container(border=True):
            st.write(st.session_state.current_answer)

        if st.session_state.current_sources:
            st.subheader("📚 Sources")
            with st.container(border=True):
                for i, source in enumerate(st.session_state.current_sources, start=1):
                    st.caption(f"Source {i} · {source['document']} · page {source['page']}")
                    st.write(source["content"])
                    st.markdown("---")

    st.divider()

    st.subheader("🕘 Chat History")
    if st.session_state.chat_history:
        for entry in st.session_state.chat_history:
            with st.container(border=True):
                st.write(f"**Q:** {entry['question']}")
                st.write(f"**A:** {entry['answer']}")
                st.caption(f"{entry['document_name']} · {entry['created_at']}")
    else:
        st.caption("No chat history yet. Ask a question to get started.")

    st.divider()
    st.caption("Built by Can · AI RAG Chatbot · Powered by LangChain + FAISS + Streamlit")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    embedding_service, vector_store_service, llm_service, db_manager, init_error = init_services()

    if init_error:
        st.error(
            "⚠️ Could not initialize AI services. Check your `.env` API credentials.\n\n"
            f"Details: {init_error}"
        )
        st.stop()

    init_session_state(db_manager)
    render_sidebar(vector_store_service, embedding_service, db_manager)
    render_main_page(vector_store_service, llm_service, db_manager)


if __name__ == "__main__":
    main()
