"""Embedding providers behind one small interface.

The pipeline shouldn't care which one it's using. That mattered in practice
because the model choice changed more than once, and re-embedding a corpus
is a data job, not a rewrite.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request


class HashingEmbedder:
    """Deterministic local stand-in, for tests and for running this repo
    without an API key.

    Being clear about what it isn't: this is word overlap, not meaning. It
    will not connect "refund" to "money back". It exists so the ingestion
    logic can be tested end to end, and I'd rather label it honestly than
    let a demo imply it's doing semantic search.
    """

    name = "hashing-local"

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vector[digest % self.dimensions] += 1.0 if digest % 2 else -1.0
        return normalize(vector)


class AzureOpenAIEmbedder:
    """The provider I've used in production, via plain HTTP.

    Configuration comes from the environment: AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_KEY, AZURE_OPENAI_EMBEDDING_DEPLOYMENT. In Databricks
    those belong in a secret scope, not in a notebook.
    """

    def __init__(self, batch_size: int = 64):
        self.endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
        self.deployment = os.environ.get("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
        self.api_key = os.environ["AZURE_OPENAI_API_KEY"]
        self.batch_size = batch_size
        self.name = f"azure-openai:{self.deployment}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            url = (f"{self.endpoint}/openai/deployments/{self.deployment}"
                   "/embeddings?api-version=2024-02-01")
            request = urllib.request.Request(
                url,
                data=json.dumps({"input": batch}).encode(),
                headers={"Content-Type": "application/json", "api-key": self.api_key},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            # The API documents an index on each item; sort by it rather than
            # trusting arrival order with someone's vectors.
            items = sorted(payload["data"], key=lambda item: item["index"])
            vectors.extend(normalize(item["embedding"]) for item in items)
        return vectors


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(v * v for v in vector))
    return [v / length for v in vector] if length else vector


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both sides are normalized
