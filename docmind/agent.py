"""RAG orchestration layer combining hybrid retrieval with grounded prompting."""

from __future__ import annotations

import urllib.error

from docmind.llm_providers import OfflineGroundedProvider, get_provider
from docmind.store import KnowledgeStore, RetrievedChunk


class RAGAgent:
    """Orchestrates retrieval, prompt construction, citation extraction, and generation."""

    def __init__(self, store: KnowledgeStore, default_provider: str = "auto") -> None:
        self.store = store
        self.default_provider = default_provider

    @staticmethod
    def _build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return f"Question: {question}\nNo context available."
        context_blocks = [
            f"[{idx}] ({c.doc_title}, p.{c.page_num}, rrf={c.score}):\n{c.content}"
            for idx, c in enumerate(chunks, start=1)
        ]
        joined = "\n\n".join(context_blocks)
        return (
            "Answer the question strictly using the numbered context blocks below. "
            "Cite sources inline as [1], [2]. If the context lacks the answer, say so.\n\n"
            f"Context:\n{joined}\n\nQuestion: {question}"
        )

    def ask(self, question: str, top_k: int = 4, provider: str | None = None) -> dict[str, object]:
        """Run hybrid search and synthesize a cited answer."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question cannot be empty.")

        chunks = self.store.hybrid_search(cleaned, top_k=top_k)
        prompt = self._build_prompt(cleaned, chunks)
        selected = get_provider(provider or self.default_provider)

        used_fallback = False
        if selected.name != "demo" and not selected.is_configured():
            selected = OfflineGroundedProvider()
            used_fallback = True

        try:
            resp = selected.generate(cleaned, prompt, chunks)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
            resp = OfflineGroundedProvider().generate(cleaned, prompt, chunks)
            used_fallback = True

        top_score = chunks[0].score if chunks else 0.0
        confidence = "high" if top_score >= 0.025 else ("medium" if top_score > 0 else "none")

        citations = [
            {"doc_title": c.doc_title, "page_num": c.page_num, "score": c.score}
            for c in chunks
        ]
        return {
            "question": cleaned,
            "answer": resp.answer,
            "confidence": confidence,
            "provider": resp.provider,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "used_fallback": used_fallback or resp.used_fallback,
            "citations": citations,
            "retrieved_chunks": [c.to_dict() for c in chunks],
        }
