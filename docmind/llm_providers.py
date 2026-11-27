"""Multi-LLM provider adapters (Gemini, OpenAI, Claude) + offline grounded fallback."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from docmind.store import RetrievedChunk


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized LLM answer payload."""

    answer: str
    provider: str
    model: str
    latency_ms: float
    used_fallback: bool = False


def _post_json(url: str, headers: dict[str, str], body: dict[str, object], timeout: int = 25) -> dict[str, object]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class LLMProvider:
    """Base interface for RAG answer generation."""

    name = "base"
    model = "base"

    def is_configured(self) -> bool:
        return True

    def generate(self, question: str, prompt: str, chunks: list[RetrievedChunk]) -> ProviderResponse:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    name = "gemini"
    model = "gemini-2.5-flash"

    def is_configured(self) -> bool:
        return bool(os.getenv("GEMINI_API_KEY"))

    def generate(self, question: str, prompt: str, chunks: list[RetrievedChunk]) -> ProviderResponse:
        api_key = os.getenv("GEMINI_API_KEY", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}"
        t0 = time.perf_counter()
        payload = _post_json(
            url,
            headers={},
            body={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2},
            },
        )
        candidates = payload.get("candidates") or []
        parts = (((candidates[0] if candidates else {}) or {}).get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        return ProviderResponse(
            answer=text or "No response generated.",
            provider=self.name,
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )


class OpenAIProvider(LLMProvider):
    name = "openai"
    model = "gpt-4o-mini"

    def is_configured(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def generate(self, question: str, prompt: str, chunks: list[RetrievedChunk]) -> ProviderResponse:
        api_key = os.getenv("OPENAI_API_KEY", "")
        t0 = time.perf_counter()
        payload = _post_json(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            body={
                "model": self.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": "Answer strictly from the provided sources with citations."},
                    {"role": "user", "content": prompt},
                ],
            },
        )
        choices = payload.get("choices") or []
        text = (((choices[0] if choices else {}) or {}).get("message") or {}).get("content", "").strip()
        return ProviderResponse(
            answer=text or "No response generated.",
            provider=self.name,
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )


class AnthropicProvider(LLMProvider):
    name = "claude"
    model = "claude-3-5-haiku-latest"

    def is_configured(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    def generate(self, question: str, prompt: str, chunks: list[RetrievedChunk]) -> ProviderResponse:
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        t0 = time.perf_counter()
        payload = _post_json(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            body={
                "model": self.model,
                "max_tokens": 700,
                "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        content = payload.get("content") or []
        text = "".join(str(block.get("text", "")) for block in content if block.get("type") == "text").strip()
        return ProviderResponse(
            answer=text or "No response generated.",
            provider=self.name,
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )


class OfflineGroundedProvider(LLMProvider):
    """Deterministic extractive synthesis for zero-key offline demos & tests."""

    name = "demo"
    model = "extractive-grounded-v1"

    def generate(self, question: str, prompt: str, chunks: list[RetrievedChunk]) -> ProviderResponse:
        t0 = time.perf_counter()
        if not chunks:
            return ProviderResponse(
                answer="No relevant information found in the indexed knowledge base.",
                provider=self.name,
                model=self.model,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        q_terms = {w.lower() for w in re.findall(r"[^\W_]+", question, re.UNICODE) if len(w) > 2}
        bullets: list[str] = []
        seen_sentences: set[str] = set()

        for chunk in chunks[:3]:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk.content) if len(s.strip()) > 18]
            ranked = sorted(
                sentences,
                key=lambda s: sum(1 for t in q_terms if t in s.lower()),
                reverse=True,
            )
            chosen = ranked[0] if ranked else chunk.content[:220].strip()
            clean_sent = re.sub(r"^#+\s*", "", chosen).strip()
            if clean_sent and clean_sent not in seen_sentences:
                seen_sentences.add(clean_sent)
                bullets.append(f"- {clean_sent} [Source: {chunk.doc_title}, p.{chunk.page_num}]")

        answer = (
            "Grounded synthesis from indexed documents:\n" + "\n".join(bullets)
            if bullets
            else "No relevant information found in the indexed knowledge base."
        )
        return ProviderResponse(
            answer=answer,
            provider=self.name,
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )


_PROVIDERS: dict[str, LLMProvider] = {
    "gemini": GeminiProvider(),
    "openai": OpenAIProvider(),
    "claude": AnthropicProvider(),
    "demo": OfflineGroundedProvider(),
}


def list_available_providers() -> list[dict[str, object]]:
    """Return provider metadata and whether API credentials are present."""
    return [
        {"name": name, "model": p.model, "configured": p.is_configured()}
        for name, p in _PROVIDERS.items()
    ]


def get_provider(name: str = "auto") -> LLMProvider:
    """Select requested provider or fall back to the first configured cloud/offline provider."""
    normalized = (name or "auto").strip().lower()
    if normalized == "auto":
        for key in ("gemini", "openai", "claude"):
            if _PROVIDERS[key].is_configured():
                return _PROVIDERS[key]
        return _PROVIDERS["demo"]
    return _PROVIDERS.get(normalized, _PROVIDERS["demo"])
