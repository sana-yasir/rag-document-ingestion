"""Splitting documents into pieces worth embedding.

Chunk boundaries decided the quality of everything downstream in the RAG
work I've done, and they got a fraction of the attention the embedding
model did. A chunk that starts halfway through a sentence, or that mixes
the refund policy with the shipping policy, retrieves badly no matter how
good the vectors are.

So: split on headings first, then on paragraphs, and only cut mid-paragraph
when a paragraph is genuinely too long. Carry the heading trail into every
chunk, because "30 days" means nothing on its own.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass
class Chunk:
    doc_id: str
    text: str
    headings: list[str] = field(default_factory=list)
    position: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """Identity is the content, not the position.

        If a paragraph gets inserted near the top of a document, positional
        IDs make every chunk after it look changed, and you pay to re-embed
        the whole file. Hashing the text plus its heading trail means only
        the chunks that actually changed look new.
        """
        payload = " > ".join(self.headings) + "\n" + self.text.strip()
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}:{self.content_hash}"

    def text_for_embedding(self) -> str:
        # The heading trail goes into the embedded text, not just the
        # metadata. It's often the only place the topic is named at all.
        trail = " > ".join(self.headings)
        return f"{trail}\n\n{self.text}" if trail else self.text


def split_sections(markdown: str) -> list[tuple[list[str], str]]:
    """Return (heading trail, body) pairs, keeping the hierarchy."""
    sections: list[tuple[list[str], str]] = []
    trail: list[str] = []
    body: list[str] = []

    def flush():
        text = "\n".join(body).strip()
        if text:
            sections.append((list(trail), text))
        body.clear()

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2)
            trail = trail[: level - 1] + [title]
        else:
            body.append(line)
    flush()
    return sections


def _pack(paragraphs: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily fill chunks with whole paragraphs, with a little overlap."""
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for piece in _split_long(paragraph, max_chars):
            if current and len(current) + len(piece) + 2 > max_chars:
                chunks.append(current)
                # Overlap carries the tail of the previous chunk so an answer
                # that straddles a boundary is still whole in one of them.
                # Snapped to a sentence end where possible, otherwise it
                # starts mid-thought and helps nobody.
                tail = _sentence_tail(current, overlap_chars)
                current = f"{tail}\n\n{piece}" if tail else piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current.strip():
        chunks.append(current)
    return chunks


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    # A single sentence longer than the limit stays long. Cutting it at a
    # character count produces two chunks that each mean nothing.
    return pieces


def _sentence_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0:
        return ""
    tail = text[-overlap_chars:]
    cut = max(tail.rfind(". "), tail.rfind("\n\n"))
    return tail[cut + 1 :].strip() if cut > 0 else tail.strip()


def chunk_document(doc_id: str, markdown: str, max_chars: int = 1200,
                   overlap_chars: int = 150, metadata: dict | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for headings, body in split_sections(markdown):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for text in _pack(paragraphs, max_chars, overlap_chars):
            chunks.append(Chunk(doc_id=doc_id, text=text, headings=headings,
                                position=len(chunks), metadata=dict(metadata or {})))
    return chunks
