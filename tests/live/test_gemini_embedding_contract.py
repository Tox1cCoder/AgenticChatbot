"""Opt-in contract coverage against the configured Gemini embedding provider."""

from __future__ import annotations

import pytest

from app.services.rag_embedding_service import GeminiRAGEmbeddingService


@pytest.mark.live_provider
def test_gemini_batched_text_embeddings_are_distinct_and_configured_size(gemini_api_key):
    """Gemini accepts two Content inputs and returns one vector for each."""
    service = GeminiRAGEmbeddingService(api_key=gemini_api_key, dimension=768)
    vectors = service.embed_documents(
        ["A lighthouse flashes at sunset.", "A database transaction commits atomically."],
        titles=["coast.txt", "systems.txt"],
    )

    assert len(vectors) == 2
    assert all(len(vector) == service.dimension for vector in vectors)
    assert vectors[0] != vectors[1]
