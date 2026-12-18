"""A small vector store on SQLite, with the metadata kept next to the vector.

In production this was Databricks Vector Search, and at any real size you
want an actual index rather than a scan. The interface is the point here:
upsert chunks, delete the ones that vanished, search with a metadata filter.
Swapping the backend shouldn't touch the ingestion code.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from chunking import Chunk
from embeddings import cosine

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    headings     TEXT NOT NULL,
    text         TEXT NOT NULL,
    metadata     TEXT NOT NULL,
    embedding    TEXT NOT NULL,
    embedder     TEXT NOT NULL,
    ingested_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


class VectorStore:
    def __init__(self, path: str | Path = "vectors.db"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def known_hashes(self, doc_id: str, embedder: str) -> set[str]:
        """Hashes already stored for a document, for this embedding model.

        The model is part of the question on purpose. Vectors from two
        models in one index don't error, they just quietly retrieve garbage,
        so a model change has to look like "nothing is known yet".
        """
        rows = self.db.execute(
            "SELECT content_hash FROM chunks WHERE doc_id = ? AND embedder = ?", (doc_id, embedder)
        )
        return {r["content_hash"] for r in rows}

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], embedder: str) -> None:
        self.db.executemany(
            """INSERT INTO chunks (chunk_id, doc_id, content_hash, headings, text,
                                   metadata, embedding, embedder)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(chunk_id) DO UPDATE SET
                   text = excluded.text, headings = excluded.headings,
                   metadata = excluded.metadata, embedding = excluded.embedding,
                   embedder = excluded.embedder, ingested_at = datetime('now')""",
            [
                (c.chunk_id, c.doc_id, c.content_hash, json.dumps(c.headings), c.text,
                 json.dumps(c.metadata), json.dumps(v), embedder)
                for c, v in zip(chunks, vectors)
            ],
        )
        self.db.commit()

    def delete_missing(self, doc_id: str, keep_hashes: set[str]) -> int:
        """Drop chunks the document no longer contains.

        This is the step that gets forgotten, and it's why a chatbot ends up
        quoting a policy that was retired last year. Deleted content has to
        leave the index, not just stop arriving.
        """
        rows = self.db.execute("SELECT chunk_id, content_hash FROM chunks WHERE doc_id = ?", (doc_id,))
        stale = [r["chunk_id"] for r in rows if r["content_hash"] not in keep_hashes]
        self.db.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(c,) for c in stale])
        self.db.commit()
        return len(stale)

    def delete_document(self, doc_id: str) -> int:
        cursor = self.db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.db.commit()
        return cursor.rowcount

    def search(self, query_vector: list[float], top_k: int = 5,
               where: dict | None = None) -> list[dict]:
        """Nearest chunks, optionally filtered on metadata.

        Filtering before ranking rather than after: asking for the top five
        and then discarding the ones a user isn't allowed to see gives you
        two results and a confused user. Access control belongs in the
        query, which in Unity Catalog terms means the index inherits the
        table's permissions.
        """
        scored = []
        for row in self.db.execute("SELECT * FROM chunks"):
            metadata = json.loads(row["metadata"])
            if where and any(metadata.get(k) != v for k, v in where.items()):
                continue
            scored.append({
                "chunk_id": row["chunk_id"],
                "doc_id": row["doc_id"],
                "headings": json.loads(row["headings"]),
                "text": row["text"],
                "metadata": metadata,
                "score": round(cosine(query_vector, json.loads(row["embedding"])), 4),
            })
        return sorted(scored, key=lambda r: r["score"], reverse=True)[:top_k]

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM chunks").fetchone()[0]
