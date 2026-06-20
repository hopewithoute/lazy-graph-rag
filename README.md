# LazyGraphRAG Service

A Python service for knowledge graph-based multi-hop RAG operations. This service handles document ingestion, chunking, term extraction, graph walking (PageRank), and query retrieval.

## Features
- Structure-aware text chunking.
- Graph compilation from COO edge logs to CSR/CSC snapshots.
- Personalized PageRank (PPR) walking.
- FastAPI endpoints for queries, search, graph updates, and document management.

## Setup & Installation

1. **Install dependencies**:
   ```bash
   pip install -e .
   python -m spacy download en_core_web_sm
   ```

2. **Configure environment variables**:
   Configure `.env` with:
   - `DATABASE_URL`: PostgreSQL connection string with pgvector extension support.
   - `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL`: For vector embeddings.
   - `TERM_EXTRACTOR_API_KEY` / `TERM_EXTRACTOR_BASE_URL`: For GLiNER entity extraction.

3. **Run the server**:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

## Running with Docker

Build and run the Docker image:
```bash
docker build -t lazy-graph-rag .
docker run -p 8000:8000 --env-file .env lazy-graph-rag
```
