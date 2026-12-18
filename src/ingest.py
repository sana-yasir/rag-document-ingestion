"""Incremental ingestion: only embed what changed, and remove what vanished.

    python src/ingest.py ingest sample_data/docs
    python src/ingest.py search "how long do I have to return something"

Run the ingest twice. The second run should embed nothing, and that's the
whole point -- embedding a corpus from scratch every night is slow,
expensive, and completely avoidable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from chunking import chunk_document  # noqa: E402
from embeddings import AzureOpenAIEmbedder, HashingEmbedder  # noqa: E402
from store import VectorStore  # noqa: E402


def ingest_directory(directory: Path, store: VectorStore, embedder) -> dict[str, int]:
    stats = {"documents": 0, "chunks": 0, "embedded": 0, "unchanged": 0, "deleted": 0}
    seen_docs = set()

    for path in sorted(directory.rglob("*.md")):
        doc_id = str(path.relative_to(directory).with_suffix(""))
        seen_docs.add(doc_id)
        chunks = chunk_document(
            doc_id,
            path.read_text(),
            metadata={"source": path.name, "collection": path.parent.name},
        )
        known = store.known_hashes(doc_id, embedder.name)
        fresh = [c for c in chunks if c.content_hash not in known]

        if fresh:
            store.upsert(fresh, embedder.embed([c.text_for_embedding() for c in fresh]), embedder.name)
        # Always run the delete pass, even when nothing was embedded. A
        # document that only lost a paragraph has no new chunks at all.
        stats["deleted"] += store.delete_missing(doc_id, {c.content_hash for c in chunks})
        stats["documents"] += 1
        stats["chunks"] += len(chunks)
        stats["embedded"] += len(fresh)
        stats["unchanged"] += len(chunks) - len(fresh)

    # Whole documents disappear too.
    for (doc_id,) in store.db.execute("SELECT DISTINCT doc_id FROM chunks").fetchall():
        if doc_id not in seen_docs:
            stats["deleted"] += store.delete_document(doc_id)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="vectors.db")
    parser.add_argument("--provider", choices=["local", "azure"], default="local")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest").add_argument("directory")
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    embedder = AzureOpenAIEmbedder() if args.provider == "azure" else HashingEmbedder()
    store = VectorStore(args.db)

    if args.command == "ingest":
        stats = ingest_directory(Path(args.directory), store, embedder)
        print("  ".join(f"{k}={v}" for k, v in stats.items()))
    else:
        for hit in store.search(embedder.embed([args.query])[0], top_k=args.top_k):
            trail = " > ".join(hit["headings"]) or hit["doc_id"]
            print(f"\n[{hit['score']}] {trail}\n{hit['text'][:300]}")


if __name__ == "__main__":
    main()
