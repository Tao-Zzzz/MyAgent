"""Embedding backends for optional hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from langchain_openai import OpenAIEmbeddings

from gaia_graph.config import Settings, load_settings


class EmbeddingBackend(Protocol):
    """Minimal embedding interface used by retrieval."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document strings."""


@dataclass
class OpenAIEmbeddingBackend:
    """Cached OpenAI-compatible embeddings for hybrid retrieval."""

    settings: Settings
    _client: OpenAIEmbeddings = field(init=False, repr=False)
    _cache: dict[str, list[float]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = OpenAIEmbeddings(
            model=self.settings.openai_embedding_model,
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
            max_retries=2,
        )

    def embed_query(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vector = list(self._client.embed_query(text))
        self._cache[text] = vector
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in texts if text not in self._cache]
        if missing:
            vectors = self._client.embed_documents(missing)
            for text, vector in zip(missing, vectors):
                self._cache[text] = list(vector)
        return [list(self._cache[text]) for text in texts]


def create_embedding_backend(settings: Settings | None = None) -> EmbeddingBackend | None:
    """Create an embedding backend when API settings are available."""

    active_settings = settings or load_settings()
    if not active_settings.openai_api_key:
        return None
    return OpenAIEmbeddingBackend(active_settings)
