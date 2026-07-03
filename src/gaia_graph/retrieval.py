"""Lightweight retrieval layer for local knowledge-base files."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from gaia_graph.attachments import ParsedFile
from gaia_graph.embeddings import EmbeddingBackend


@dataclass(frozen=True)
class DocumentChunk:
    """A searchable chunk cut from a parsed knowledge file."""

    source_id: str
    source_name: str
    source_path: str
    file_type: str
    chunk_index: int
    text: str
    tokens: tuple[str, ...]

    @property
    def ref(self) -> str:
        return f"{self.source_id}#chunk-{self.chunk_index}"


@dataclass(frozen=True)
class RetrievalHit:
    """A ranked chunk with a retrieval score."""

    chunk: DocumentChunk
    score: float
    matched_terms: tuple[str, ...]
    bm25_score: float = 0.0
    embedding_score: float | None = None

    @property
    def ref(self) -> str:
        return self.chunk.ref


def build_document_chunks(
    parsed_files: list[ParsedFile],
    *,
    max_chars: int = 180,
    overlap_chars: int = 40,
) -> list[DocumentChunk]:
    """Split parsed text/PDF files into searchable chunks."""

    chunks: list[DocumentChunk] = []
    source_number = 1
    for parsed_file in parsed_files:
        if parsed_file.file_type not in {"txt", "pdf"} or not parsed_file.content.strip():
            continue
        source_id = f"file-{source_number}"
        source_number += 1
        source_name = Path(parsed_file.path).name
        for index, text in enumerate(_split_text(parsed_file.content, max_chars=max_chars, overlap_chars=overlap_chars), start=1):
            tokens = tuple(tokenize(text))
            if not tokens:
                continue
            chunks.append(
                DocumentChunk(
                    source_id=source_id,
                    source_name=source_name,
                    source_path=parsed_file.path,
                    file_type=parsed_file.file_type,
                    chunk_index=index,
                    text=text,
                    tokens=tokens,
                )
            )
    return chunks


def retrieve_chunks(
    question: str,
    parsed_files: list[ParsedFile],
    *,
    limit: int = 4,
    embedding_backend: EmbeddingBackend | None = None,
) -> list[RetrievalHit]:
    """Return ranked chunks relevant to the question."""

    query_terms = tokenize(question)
    if not query_terms and embedding_backend is None:
        return []

    chunks = build_document_chunks(parsed_files)
    if not chunks:
        return []

    embedding_scores = _embedding_scores(question, chunks, embedding_backend)
    query_counts = Counter(query_terms)
    document_frequency: Counter[str] = Counter()
    chunk_counts = [Counter(chunk.tokens) for chunk in chunks]
    for counts in chunk_counts:
        document_frequency.update(counts.keys())

    average_length = sum(len(chunk.tokens) for chunk in chunks) / len(chunks)
    hits: list[RetrievalHit] = []
    for index, (chunk, counts) in enumerate(zip(chunks, chunk_counts)):
        bm25_score = (
            _bm25_score(
                query_counts=query_counts,
                document_counts=counts,
                document_frequency=document_frequency,
                document_count=len(chunks),
                document_length=len(chunk.tokens),
                average_document_length=average_length,
            )
            if query_counts
            else 0.0
        )
        embedding_score = embedding_scores[index] if embedding_scores else None
        score = _hybrid_score(bm25_score, embedding_score)
        if score <= 0:
            continue
        matched = tuple(term for term in query_counts if term in counts)
        hits.append(
            RetrievalHit(
                chunk=chunk,
                score=score,
                matched_terms=matched,
                bm25_score=bm25_score,
                embedding_score=embedding_score,
            )
        )

    hits.sort(key=lambda hit: (hit.score, len(hit.chunk.text)), reverse=True)
    return hits[:limit]


def _embedding_scores(
    question: str,
    chunks: list[DocumentChunk],
    embedding_backend: EmbeddingBackend | None,
) -> list[float] | None:
    if embedding_backend is None:
        return None
    query_vector = embedding_backend.embed_query(question)
    document_vectors = embedding_backend.embed_documents([chunk.text for chunk in chunks])
    return [_cosine_similarity(query_vector, vector) for vector in document_vectors]


def _hybrid_score(bm25_score: float, embedding_score: float | None) -> float:
    if embedding_score is None:
        return bm25_score
    normalized_embedding = max(embedding_score, 0.0)
    if bm25_score <= 0:
        return normalized_embedding
    return bm25_score + normalized_embedding


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def tokenize(value: str) -> list[str]:
    """Tokenize mixed English/Chinese text for deterministic local retrieval."""

    normalized = value.lower()
    tokens = [
        token
        for token in re.findall(r"[a-z0-9_]+", normalized)
        if len(token) >= 2 and token not in _STOP_WORDS
    ]
    chinese_chars = [char for char in value if "\u4e00" <= char <= "\u9fff"]
    for size in (4, 3, 2):
        tokens.extend(
            "".join(chinese_chars[index : index + size])
            for index in range(0, max(len(chinese_chars) - size + 1, 0))
        )
    return list(dict.fromkeys(tokens))


def _bm25_score(
    *,
    query_counts: Counter[str],
    document_counts: Counter[str],
    document_frequency: Counter[str],
    document_count: int,
    document_length: int,
    average_document_length: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    score = 0.0
    for term, query_weight in query_counts.items():
        frequency = document_counts.get(term, 0)
        if not frequency:
            continue
        containing_documents = document_frequency[term]
        idf = math.log(1 + (document_count - containing_documents + 0.5) / (containing_documents + 0.5))
        denominator = frequency + k1 * (1 - b + b * document_length / max(average_document_length, 1))
        score += query_weight * idf * (frequency * (k1 + 1) / denominator)
    return score


def _split_text(content: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    paragraphs = [
        " ".join(part.split())
        for part in re.split(r"(?:\r?\n[ \t]*){2,}|(?<=[。！？.!?])\s+", content)
        if part.strip()
    ]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_text(paragraph, max_chars=max_chars, overlap_chars=overlap_chars))
            continue
        candidate = f"{current}\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def _split_long_text(text: str, *, max_chars: int, overlap_chars: int) -> list[str]:
    chunks: list[str] = []
    step = max(max_chars - overlap_chars, 1)
    for start in range(0, len(text), step):
        chunk = text[start : start + max_chars].strip()
        if chunk:
            chunks.append(chunk)
        if start + max_chars >= len(text):
            break
    return chunks


_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "many",
    "much",
    "need",
    "needs",
    "of",
    "on",
    "or",
    "should",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}
