"""Embedding back-ends that are not covered by LangChain integrations."""

from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings
from pinecone import DenseEmbedding, Pinecone

from finance_agent.exceptions import ExternalServiceError


class PineconeInferenceEmbeddings(Embeddings):
    """Embeddings served by Pinecone Inference (e.g. ``llama-text-embed-v2``).

    Useful when the chat model is not OpenAI (e.g. Anthropic) and you would
    rather not hold a second provider key just for embeddings.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int | None = None,
        batch_size: int = 96,
        client: Pinecone | None = None,
    ) -> None:
        self._client = client or Pinecone(api_key=api_key)
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed(texts[start : start + self._batch_size], "passage"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, inputs: list[str], input_type: str) -> list[list[float]]:
        parameters: dict[str, Any] = {"input_type": input_type, "truncate": "END"}
        if self._dimensions:
            parameters["dimension"] = self._dimensions
        try:
            result = self._client.inference.embed(
                model=self._model, inputs=inputs, parameters=parameters
            )
        except Exception as exc:
            raise ExternalServiceError(
                f"Pinecone embedding failed: {exc}", provider="pinecone"
            ) from exc
        vectors: list[list[float]] = []
        for item in result.data:
            if not isinstance(item, DenseEmbedding):
                raise ExternalServiceError(
                    f"Model '{self._model}' returned sparse embeddings; a dense model is required",
                    provider="pinecone",
                )
            vectors.append(list(item.values))
        return vectors
