"""SQLite FTS5 + pure-Python TF-IDF hybrid retrieval store with Reciprocal Rank Fusion."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from docmind.ingestion import chunk_text, extract_text_from_file

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with hybrid fusion metadata."""

    chunk_id: int
    doc_id: int
    doc_title: str
    page_num: int
    content: str
    score: float
    bm25_rank: int | None
    tfidf_rank: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _tokenize(text: str) -> list[str]:
    """Tokenize multilingual (Latin + Cyrillic) lowercase words."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text) if tok]


def _sanitize_fts_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 OR query."""
    tokens = _tokenize(query)
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens))
    return " OR ".join(f'"{tok}"' for tok in deduped)


class KnowledgeStore:
    """Persistent SQLite document and hybrid search store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_path TEXT UNIQUE NOT NULL,
                    doc_type TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    page_num INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    content
                );
                """
            )

    def ingest_pages(
        self,
        title: str,
        source_key: str,
        doc_type: str,
        pages: list[tuple[int, str]],
        chunk_size: int = 500,
        overlap: int = 80,
    ) -> int:
        """Index extracted pages into SQLite and FTS5, replacing prior entries for source_key."""
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM documents WHERE source_path = ?",
                (source_key,),
            ).fetchone()
            if existing is not None:
                self._delete_document_in_conn(conn, int(existing["id"]))

            cur = conn.execute(
                """
                INSERT INTO documents (title, source_path, doc_type, chunk_count, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (title, source_key, doc_type, created_at),
            )
            doc_id = int(cur.lastrowid)

            total_chunks = 0
            for page_num, page_text in pages:
                for idx, chunk in enumerate(chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)):
                    c_cur = conn.execute(
                        """
                        INSERT INTO chunks (document_id, page_num, chunk_index, content)
                        VALUES (?, ?, ?, ?)
                        """,
                        (doc_id, page_num, idx, chunk),
                    )
                    chunk_id = int(c_cur.lastrowid)
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, content) VALUES (?, ?)",
                        (chunk_id, chunk),
                    )
                    total_chunks += 1

            conn.execute(
                "UPDATE documents SET chunk_count = ? WHERE id = ?",
                (total_chunks, doc_id),
            )
            return doc_id

    def ingest_file(self, path: Path, title: str | None = None) -> int:
        """Read and index a file from disk."""
        resolved = path.resolve()
        pages = extract_text_from_file(resolved)
        doc_title = title or resolved.stem.replace("_", " ").replace("-", " ").title()
        return self.ingest_pages(
            title=doc_title,
            source_key=str(resolved),
            doc_type=resolved.suffix.lstrip(".").lower() or "txt",
            pages=pages,
        )

    def ingest_text(self, title: str, text: str, source_key: str | None = None) -> int:
        """Index raw text or markdown submitted via API."""
        key = source_key or f"inline://{title.strip().lower().replace(' ', '-')}"
        return self.ingest_pages(
            title=title.strip(),
            source_key=key,
            doc_type="text",
            pages=[(1, text)],
        )

    def _delete_document_in_conn(self, conn: sqlite3.Connection, doc_id: int) -> bool:
        chunk_rows = conn.execute(
            "SELECT id FROM chunks WHERE document_id = ?",
            (doc_id,),
        ).fetchall()
        for row in chunk_rows:
            conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (int(row["id"]),))
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0

    def delete_document(self, doc_id: int) -> bool:
        """Delete a document and its indexed chunks/FTS entries."""
        with self._connect() as conn:
            return self._delete_document_in_conn(conn, doc_id)

    def list_documents(self) -> list[dict[str, object]]:
        """List all indexed documents ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, source_path, doc_type, chunk_count, created_at FROM documents ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def hybrid_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Combine FTS5 BM25 lexical ranks and TF-IDF cosine ranks using RRF."""
        fts_query = _sanitize_fts_query(query)
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        with self._connect() as conn:
            chunk_rows = conn.execute(
                """
                SELECT c.id AS chunk_id, c.document_id AS doc_id, d.title AS doc_title,
                       c.page_num AS page_num, c.content AS content
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                """
            ).fetchall()
            if not chunk_rows:
                return []

            bm25_ranks: dict[int, int] = {}
            if fts_query:
                fts_rows = conn.execute(
                    """
                    SELECT chunk_id, bm25(chunks_fts) AS rank_score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT 25
                    """,
                    (fts_query,),
                ).fetchall()
                for pos, row in enumerate(fts_rows, start=1):
                    bm25_ranks[int(row["chunk_id"])] = pos

        # Pure-Python TF-IDF cosine pass over indexed chunks
        doc_tokens_map: dict[int, list[str]] = {}
        df_counts: Counter[str] = Counter()
        for row in chunk_rows:
            cid = int(row["chunk_id"])
            toks = _tokenize(str(row["content"]))
            doc_tokens_map[cid] = toks
            for uniq in set(toks):
                df_counts[uniq] += 1

        total_docs = len(chunk_rows)
        idf: dict[str, float] = {
            tok: math.log((1 + total_docs) / (1 + df)) + 1.0
            for tok, df in df_counts.items()
        }

        q_tf = Counter(query_tokens)
        q_vec = {tok: (cnt / len(query_tokens)) * idf.get(tok, 1.0) for tok, cnt in q_tf.items() if tok in idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))

        tfidf_scores: list[tuple[int, float]] = []
        if q_norm > 0:
            for cid, toks in doc_tokens_map.items():
                if not toks:
                    continue
                tf = Counter(toks)
                dot = 0.0
                d_sq = 0.0
                for tok, cnt in tf.items():
                    weight = (cnt / len(toks)) * idf.get(tok, 1.0)
                    d_sq += weight * weight
                    if tok in q_vec:
                        dot += weight * q_vec[tok]
                if dot > 0 and d_sq > 0:
                    sim = dot / (math.sqrt(d_sq) * q_norm)
                    tfidf_scores.append((cid, sim))

        tfidf_scores.sort(key=lambda pair: -pair[1])
        tfidf_ranks: dict[int, int] = {
            cid: pos for pos, (cid, _sim) in enumerate(tfidf_scores[:25], start=1)
        }

        chunk_lookup = {int(r["chunk_id"]): r for r in chunk_rows}
        candidate_ids = set(bm25_ranks.keys()) | set(tfidf_ranks.keys())
        if not candidate_ids:
            return []

        fused: list[RetrievedChunk] = []
        for cid in candidate_ids:
            r = chunk_lookup[cid]
            b_rank = bm25_ranks.get(cid)
            t_rank = tfidf_ranks.get(cid)
            rrf_score = (1.0 / (60 + b_rank) if b_rank is not None else 0.0) + (
                1.0 / (60 + t_rank) if t_rank is not None else 0.0
            )
            fused.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=int(r["doc_id"]),
                    doc_title=str(r["doc_title"]),
                    page_num=int(r["page_num"]),
                    content=str(r["content"]),
                    score=round(rrf_score, 6),
                    bm25_rank=b_rank,
                    tfidf_rank=t_rank,
                )
            )

        fused.sort(key=lambda item: (-item.score, item.chunk_id))
        return fused[:top_k]
