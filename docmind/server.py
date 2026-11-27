"""Threading HTTP REST & Web UI server for DocMind RAG Agent."""

from __future__ import annotations

import argparse
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from docmind.agent import RAGAgent
from docmind.llm_providers import list_available_providers
from docmind.store import KnowledgeStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


class DocMindHandler(BaseHTTPRequestHandler):
    """REST + static UI request handler."""

    server_version = "DocMindHTTP/1.0"

    @property
    def store(self) -> KnowledgeStore:
        return self.server.store  # type: ignore[attr-defined]

    @property
    def agent(self) -> RAGAgent:
        return self.server.agent  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy default stderr logs during test runs unless needed
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI file missing"})
                return
            html_bytes = index_file.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if path == "/api/health":
            docs = self.store.list_documents()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "documents": len(docs),
                    "available_providers": list_available_providers(),
                },
            )
            return

        if path == "/api/documents":
            self._send_json(HTTPStatus.OK, {"documents": self.store.list_documents()})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except json.JSONDecodeError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        if path == "/api/documents":
            title = str(body.get("title", "")).strip()
            content = str(body.get("content", "")).strip()
            if not title or not content:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Both 'title' and 'content' are required."})
                return
            doc_id = self.store.ingest_text(title=title, text=content)
            self._send_json(HTTPStatus.CREATED, {"id": doc_id, "documents": self.store.list_documents()})
            return

        if path == "/api/query":
            question = str(body.get("question", "")).strip()
            if not question:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'question' is required."})
                return
            top_k = max(1, min(10, int(body.get("top_k", 4))))
            provider = body.get("provider", "auto")
            result = self.agent.ask(question=question, top_k=top_k, provider=str(provider))
            self._send_json(HTTPStatus.OK, result)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        match = re.fullmatch(r"/api/documents/(\d+)", path)
        if not match:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found"})
            return
        doc_id = int(match.group(1))
        deleted = self.store.delete_document(doc_id)
        if not deleted:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Document {doc_id} not found"})
            return
        self._send_json(HTTPStatus.OK, {"deleted": doc_id, "documents": self.store.list_documents()})


def bootstrap_sample_docs(store: KnowledgeStore, docs_dir: Path) -> None:
    """Ingest sample_docs/*.md on first run when the store is empty."""
    if store.list_documents() or not docs_dir.is_dir():
        return
    for md_file in sorted(docs_dir.glob("*.md")):
        store.ingest_file(md_file)


def create_app_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: Path | None = None,
    sample_docs_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create and configure a ThreadingHTTPServer bound to host:port."""
    project_root = Path(__file__).resolve().parent.parent
    resolved_db = db_path or (project_root / "data" / "docmind.db")
    resolved_samples = sample_docs_dir if sample_docs_dir is not None else (project_root / "sample_docs")

    store = KnowledgeStore(resolved_db)
    bootstrap_sample_docs(store, resolved_samples)
    agent = RAGAgent(store=store)

    server = ThreadingHTTPServer((host, port), DocMindHandler)
    server.store = store  # type: ignore[attr-defined]
    server.agent = agent  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="DocMind RAG Agent Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args()

    srv = create_app_server(host=args.host, port=args.port, db_path=args.db)
    print(f"DocMind RAG running at http://{args.host}:{srv.server_address[1]}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
