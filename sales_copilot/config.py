from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """
    Application configuration.

    Values are read from environment variables with sane defaults so the
    project works out-of-the-box for the take-home.
    """

    db_path: Path = PROJECT_ROOT / "copilot.db"
    faiss_index_path: Path = PROJECT_ROOT / "faiss.index"
    llamaindex_persist_dir: Path = PROJECT_ROOT / "llamaindex_storage"
    embedding_dim: int = 384 

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    llm_provider: str = os.getenv("LLM_PROVIDER", "ollama")
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3:latest")

    @property
    def use_openai_embeddings(self) -> bool:
        return self.embedding_provider.lower() == "openai" and bool(
            self.openai_api_key
        )

    @property
    def use_openai_chat(self) -> bool:
        return self.llm_provider.lower() == "openai" and bool(self.openai_api_key)
