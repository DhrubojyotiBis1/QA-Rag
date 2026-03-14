"""Intent router: factory that returns intent objects and routes commands."""

from __future__ import annotations

from sales_copilot.config import Settings

from sales_copilot.ingestion.embedder import get_default_embedder
from sales_copilot.routers.intent_classifier import (
    EmbeddingIntentClassifier,
    IntentEnum,
)
from sales_copilot.routers.intents import (
    AskIntent,
    IngestIntent,
    IntentInterface,
    ListIntent,
    SummariseIntent,
)
from sales_copilot.services.qa_service import QAService
from sales_copilot.services.summary_service import SummaryService
from sales_copilot.storage.db import Database
from sales_copilot.storage.llamaindex_context import create_llamaindex_context


class IntentRouter:
    """Factory that returns intent objects and routes user commands."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._db = Database(settings.db_path)
        self._llama_storage_context, self._vector_store = create_llamaindex_context(
            self._settings
        )
        self._embedder = get_default_embedder(settings)
        self._intent_classifier = EmbeddingIntentClassifier(self._embedder)
        self._qa_service = QAService(settings)
        self._summary_service = SummaryService(settings)

    def handle_command(self, raw: str) -> str:
        text = raw.strip()
        if not text:
            return ""

        match = self._intent_classifier.classify(text)
        intent = self._get_intent(match.intent)
        arg = intent.extract(text)
        return intent.handle(arg)

    def _get_intent(self, intent_name: IntentEnum) -> IntentInterface:
        """Factory: return the appropriate intent object."""
        if intent_name == IntentEnum.LIST_CALLS:
            return ListIntent(self._db)
        if intent_name == IntentEnum.INGEST:
            return IngestIntent(
                self._db,
                self._embedder,
                self._vector_store,
                self._llama_storage_context,
                self._settings.llamaindex_persist_dir,
            )
        if intent_name == IntentEnum.SUMMARISE:
            return SummariseIntent(self._summary_service)
        return AskIntent(self._qa_service)
