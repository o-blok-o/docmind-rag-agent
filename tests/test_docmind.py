"""Unit and live HTTP integration tests for DocMind RAG Agent."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from docmind.agent import RAGAgent
from docmind.ingestion import chunk_text
from docmind.server import create_app_server
from docmind.store import KnowledgeStore


class DocMindCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test.db"
        self.store = KnowledgeStore(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_chunk_text_respects_overlap_and_size(self) -> None:
        text = "Sentence one about Python. " * 40
        chunks = chunk_text(text, chunk_size=200, overlap=40)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c) <= 240 for c in chunks))

    def test_hybrid_search_english_and_russian_and_special_chars(self) -> None:
        self.store.ingest_text(
            "Privacy Guide",
            "Uzbekistan Law LRU-547 requires PII redaction before cross-border LLM transfers.",
        )
        self.store.ingest_text(
            "Заметки по RAG",
            "Гибридный поиск объединяет SQLite FTS5 BM25 и TF-IDF через RRF.",
        )

        en_hits = self.store.hybrid_search('What does "LRU-547" require? (cross-border!)', top_k=2)
        self.assertGreaterEqual(len(en_hits), 1)
        self.assertEqual(en_hits[0].doc_title, "Privacy Guide")

        ru_hits = self.store.hybrid_search("Как работает гибридный поиск FTS5?", top_k=2)
        self.assertGreaterEqual(len(ru_hits), 1)
        self.assertEqual(ru_hits[0].doc_title, "Заметки по RAG")

    def test_agent_offline_grounding_and_empty_guard(self) -> None:
        self.store.ingest_text(
            "MCP Notes",
            "Model Context Protocol exposes tools and resources over JSON-RPC 2.0 stdio.",
        )
        agent = RAGAgent(self.store, default_provider="demo")

        ans = agent.ask("How does MCP expose tools?")
        self.assertIn("JSON-RPC 2.0", ans["answer"])
        self.assertEqual(ans["provider"], "demo")
        self.assertGreaterEqual(len(ans["citations"]), 1)

        empty_ans = agent.ask("quantum superconductivity unicorn")
        self.assertEqual(empty_ans["confidence"], "none")
        self.assertIn("No relevant information", empty_ans["answer"])


class DocMindServerTests(unittest.TestCase):
    def test_http_api_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = Path(tmp_dir) / "srv.db"
            srv = create_app_server(host="127.0.0.1", port=0, db_path=db)
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"{base}/api/health") as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertGreaterEqual(health["documents"], 3)

                post_req = urllib.request.Request(
                    f"{base}/api/documents",
                    data=json.dumps({"title": "API Test Doc", "content": "FastAPI pairs well with Pydantic."}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(post_req) as resp:
                    created = json.loads(resp.read().decode("utf-8"))
                self.assertIn("id", created)

                q_req = urllib.request.Request(
                    f"{base}/api/query",
                    data=json.dumps({"question": "What pairs well with Pydantic?", "provider": "demo"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(q_req) as resp:
                    answer = json.loads(resp.read().decode("utf-8"))
                self.assertIn("FastAPI", answer["answer"])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
