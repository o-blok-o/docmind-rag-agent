# AI Engineering Playbook: LLM APIs, RAG & MCP

## 1. Multi-Provider LLM Integration
Modern AI products rarely rely on a single vendor. Abstracting **Google Gemini**, **OpenAI GPT**, and **Anthropic Claude** behind a common interface provides resiliency, cost control, and predictable fallbacks when rate limits or outages occur.

## 2. Hybrid Retrieval-Augmented Generation (RAG)
Pure keyword search misses synonyms, while pure dense embeddings can miss exact identifiers such as API error codes, contract numbers, or legal article names. Combining **BM25 lexical ranking** (via SQLite FTS5) with **TF-IDF or vector cosine similarity** using **Reciprocal Rank Fusion (RRF)** gives reliable recall across English and Russian technical corpora.

## 3. Model Context Protocol (MCP)
MCP standardizes how AI assistants discover external tools and read-only resources over JSON-RPC 2.0 (stdio or HTTP/SSE). Always enforce strict JSON schemas and path sandboxing when exposing local file tools.

## 4. Automated Evals
Prompt edits should be measured against an automated evaluation harness checking latency, citation grounding, tool selection, and refusal on prompt-injection attempts.
