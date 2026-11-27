# DocMind RAG Agent (`docmind-rag-agent`)

A local-first **Hybrid Retrieval-Augmented Generation (RAG)** knowledge assistant powered by **SQLite FTS5 (BM25) + pure-Python TF-IDF cosine similarity** fused via **Reciprocal Rank Fusion (RRF)**, featuring a multi-provider LLM router (**Gemini**, **OpenAI GPT**, **Anthropic Claude**, plus a deterministic offline grounded mode) and a built-in Web UI.

## Architecture

```mermaid
flowchart LR
    Docs["PDF / Markdown / Text"] --> Ingest["ingestion.py (Chunking + pypdf)"]
    Ingest --> Store["SQLite FTS5 + Chunks DB"]
    Query["User Question"] --> Hybrid["Hybrid Search (BM25 + TF-IDF -> RRF)"]
    Store --> Hybrid
    Hybrid --> Router["Multi-LLM Router (Gemini / OpenAI / Claude / Demo)"]
    Router --> UI["REST API & Web UI (:8080)"]
```

## Features

- **Hybrid Retrieval (`store.py`)**: Combines SQLite FTS5 `bm25()` lexical ranking with multilingual Unicode TF-IDF cosine similarity via Reciprocal Rank Fusion (`1 / (60 + rank)`).
- **Safe FTS5 Query Sanitization**: Prevents syntax errors on punctuation, symbols, and mixed English/Russian queries.
- **Multi-LLM Gateway (`llm_providers.py`)**: Real REST adapters for Google Gemini, OpenAI, and Anthropic Claude with automatic fallback to grounded extractive synthesis when no API keys are configured.
- **Zero-dependency Web UI (`server.py` + `static/index.html`)**: Manage indexed documents, switch providers, and inspect exact RRF/BM25/TF-IDF evidence scores.

## Quickstart

```bash
# Run unit and live HTTP server tests
python -m unittest discover -s tests -v

# Start local Web UI + REST API
python -m docmind.server --port 8080
```
