from __future__ import annotations

from typing import Iterable, List

from sentence_transformers import SentenceTransformer  # type: ignore

from sales_copilot.config import Settings


class LocalEmbedder:
    """
    Simple wrapper around a sentence-transformers model.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        vectors = self._model.encode(list(texts), show_progress_bar=False)
        return [vec.tolist() for vec in vectors]


def get_default_embedder(settings: Settings) -> LocalEmbedder:
    # For this assignment we default to local; the Settings scaffolds OpenAI usage.
    return LocalEmbedder(settings)

