# AI RAG Chatbot

An AI-powered chatbot that answers questions from **uploaded PDF documents only**, using Retrieval-Augmented Generation (RAG). Built as a portfolio project for AI Developer Fresher roles.

## Project Overview

Upload a PDF, ask questions about it, and get answers grounded strictly in that document's content. If the answer isn't found in the document, the bot says so explicitly instead of hallucinating — enforced via a strict prompt template.

## Features

- Upload PDF documents
- Automatic text extraction & chunking (`pypdf` + LangChain `RecursiveCharacterTextSplitter`)
- Embedding generation + FAISS vector storage
- Question answering via RAG (retrieval + LLM), scoped to all documents or a single one
- Source chunk citations (document + page number) for every answer
- Persistent chat history (SQLite via SQLAlchemy)
- Multiple PDF support
- Delete uploaded documents (removes file, vectors, and related chat history)
- Clear chat history
- Sidebar document manager with per-document statistics
- Robust error handling (corrupted/empty PDFs, missing questions, API/embedding/DB failures)

## Tech Stack

| Layer      | Technology                          |
|------------|--------------------------------------|
| Frontend   | Streamlit                           |
| Backend    | Python                              |
| Database   | SQLite (SQLAlchemy ORM)             |
| Vector DB  | FAISS                               |
| LLM        | Azure OpenAI (OpenAI-compatible, switchable) |
| Framework  | LangChain                           |

## Installation

```bash
git clone <your-repo-url>
cd rag-ai-chatbot
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable                            | Description                                  |
|--------------------------------------|-----------------------------------------------|
| `LLM_PROVIDER`                      | `azure` or `openai`                          |
| `AZURE_OPENAI_API_KEY`              | Azure OpenAI API key                         |
| `AZURE_OPENAI_ENDPOINT`             | Azure OpenAI resource endpoint               |
| `AZURE_OPENAI_API_VERSION`          | API version (default provided)               |
| `AZURE_OPENAI_CHAT_DEPLOYMENT`      | Deployment name for chat model               |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Deployment name for embedding model          |
| `OPENAI_API_KEY`                    | (Optional) OpenAI API key, if not using Azure|
| `OPENAI_CHAT_MODEL`                 | (Optional) e.g. `gpt-4o-mini`                |
| `OPENAI_EMBEDDING_MODEL`            | (Optional) e.g. `text-embedding-3-small`     |
| `CHUNK_SIZE` / `CHUNK_OVERLAP`      | Text splitting parameters                    |
| `TOP_K`                             | Number of chunks retrieved per question      |

## Run Instructions

```bash
streamlit run app.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

## Running Tests

```bash
pytest tests/
```

Tests cover chunking logic, PDF validation, and metadata persistence — no live API keys required.

## Folder Structure

```
rag-ai-chatbot/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── database/
│   ├── chatbot.db
│   └── database.py
├── uploads/
├── vector_store/
│   ├── faiss_index/
│   └── documents_meta.json
├── rag/
│   ├── pdf_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   ├── prompt.py
│   └── rag_pipeline.py
├── utils/
│   ├── helpers.py
│   ├── file_utils.py
│   └── logger.py
├── tests/
│   └── test_basic.py
└── assets/
    └── logo.png
```

## RAG Pipeline

```
Upload PDF → Extract Text → Split into Chunks → Generate Embeddings
→ Store in FAISS → User Question → Embedding Search → Top-K Retrieval
→ LLM Prompt (context-constrained) → AI Answer → Display Sources
```

## Error Handling

| Scenario            | Behavior                                                        |
|----------------------|-------------------------------------------------------------------|
| No PDF uploaded      | Warning shown, Ask button blocked                                |
| Corrupted PDF        | Caught at validation, file not saved                             |
| Empty / scanned PDF  | `ValueError` raised with a clear message, no chunks created      |
| No question entered  | Warning shown before calling the pipeline                        |
| Embedding failure    | Wrapped as `RuntimeError`, surfaced as a friendly error message  |
| LLM/API failure      | Wrapped as `RuntimeError`, surfaced as a friendly error message  |
| Database error       | Caught per-operation, session rolled back, error surfaced        |

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (public or connected private repo).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select the repo, branch, and `app.py` as the entry point.
4. Under **Advanced settings → Secrets**, paste your `.env` values in TOML format:
   ```toml
   LLM_PROVIDER = "azure"
   AZURE_OPENAI_API_KEY = "..."
   AZURE_OPENAI_ENDPOINT = "..."
   AZURE_OPENAI_API_VERSION = "2024-02-15-preview"
   AZURE_OPENAI_CHAT_DEPLOYMENT = "..."
   AZURE_OPENAI_EMBEDDING_DEPLOYMENT = "..."
   ```
5. Deploy. Note: on Streamlit Cloud's ephemeral filesystem, uploaded PDFs / FAISS index / SQLite data reset on redeploy — fine for a portfolio demo, mention this limitation if asked in interviews.

## Screenshots

_(Add screenshots here after deployment — sidebar, Q&A, source citations)_

## Future Improvements

- Multi-document cross-referencing in a single query
- Streaming LLM responses
- Support for DOCX / TXT uploads
- User authentication for multi-user chat history
- Re-ranking retrieved chunks for better precision
- Persistent cloud storage (S3 / Azure Blob) instead of local disk

---
Built by Can as part of an AI Developer Fresher portfolio.
