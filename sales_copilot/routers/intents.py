"""Intent classes implementing IntentInterface for command routing."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import List
from uuid import uuid4

from sales_copilot.ingestion.chunker import chunk_utterances
from sales_copilot.ingestion.metadata_enricher import (
    build_embedding_input,
    build_segment_metadata,
)
from sales_copilot.ingestion.parser import parse_transcript
from sales_copilot.services.qa_service import QAService
from sales_copilot.services.summary_service import SummaryService
from sales_copilot.storage.db import Database
from sales_copilot.storage.models import Call, Segment
from sales_copilot.storage.vector_store import VectorStore


class IntentInterface(ABC):
    """Interface for intent handlers. Each intent extracts args and handles the command."""

    @abstractmethod
    def extract(self, raw: str) -> str:
        """Extract the relevant argument from the raw user input."""
        ...

    @abstractmethod
    def handle(self, arg: str) -> str:
        """Execute the intent with the extracted argument."""
        ...


class ListIntent(IntentInterface):
    """Handles 'list calls' intent."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def extract(self, raw: str) -> str:
        stripped = raw.strip()
        if stripped.lower().startswith("list"):
            parts = stripped.split(maxsplit=1)
            return parts[1] if len(parts) > 1 else ""
        return ""

    def handle(self, arg: str) -> str:
        if arg.strip() and arg.strip() != "calls":
            return "Usage: list calls"

        calls = self._db.list_calls()
        if not calls:
            return "No calls ingested yet."

        lines = ["Ingested calls:"]
        for c in calls:
            lines.append(
                f"- {c.id} | file={c.file_name} | type={c.call_type or 'unknown'} | created={c.created_at.isoformat()}"
            )
        return "\n".join(lines)


class IngestIntent(IntentInterface):
    """Handles 'ingest <file_path>' intent."""

    def __init__(self, db: Database, embedder: object, vector_store: VectorStore) -> None:
        self._db = db
        self._embedder = embedder
        self._vector_store = vector_store

    def extract(self, raw: str) -> str:
        match = re.search(
            r'"([^"]+)"|\'([^\']+)\'|((?:~|\.{1,2})?[\\/][^\s"\']+|[A-Za-z]:[\\/][^\s"\']+|[^\s"\']+\.[A-Za-z0-9]{1,8})',
            raw.strip(),
        )
        if not match:
            return ""
        return next(group for group in match.groups() if group is not None).strip()

    def handle(self, arg: str) -> str:
        if not arg:
            return "Usage: ingest <file_path>"
        path = Path(arg).expanduser().resolve()
        if not path.exists():
            return f"File not found: {path}"

        file_name = path.name
        call_type = self._infer_call_type_from_filename(file_name)
        call_id = self._derive_call_id(file_name)

        utterances = parse_transcript(path)
        chunks = chunk_utterances(call_id, utterances)

        call = Call(
            id=call_id,
            file_name=file_name,
            call_type=call_type,
            created_at=datetime.utcnow(),
        )
        self._db.insert_call(call)

        segments: List[Segment] = [
            Segment(
                id=None,
                call_id=chunk.call_id,
                speaker=chunk.speaker,
                timestamp=chunk.start_timestamp,
                text=chunk.text,
                token_count=chunk.token_count,
                embedding_id=None,
            )
            for chunk in chunks
        ]
        self._db.insert_segments(segments)

        embedding_inputs = [
            build_embedding_input(
                seg.text,
                build_segment_metadata(
                    call_type=call_type,
                    speaker=seg.speaker,
                    text=seg.text,
                ),
            )
            for seg in segments
        ]
        embeddings = self._embedder.embed(embedding_inputs)
        embedding_ids = self._vector_store.add(embeddings)

        segment_ids = self._db.get_segment_ids_by_call_id(call_id)
        self._db.update_segment_embedding_ids(segment_ids, embedding_ids)

        return f"Ingested {len(segments)} segments for call_id={call_id} (type={call_type or 'unknown'})."

    @staticmethod
    def _infer_call_type_from_filename(file_name: str) -> str | None:
        lower = file_name.lower()
        if "demo" in lower:
            return "demo"
        if "pricing" in lower:
            return "pricing"
        if "objection" in lower:
            return "objection"
        if "negotiation" in lower:
            return "negotiation"
        return None

    @staticmethod
    def _derive_call_id(file_name: str) -> str:
        stem = Path(file_name).stem
        return stem.replace(" ", "_").lower() or str(uuid4())


class SummariseIntent(IntentInterface):
    """Handles 'summarise <call_id or query>' intent."""

    def __init__(self, summary_service: SummaryService) -> None:
        self._summary_service = summary_service

    def extract(self, raw: str) -> str:
        stripped = raw.strip()
        lowered = stripped.lower()
        if lowered.startswith("summarise ") or lowered.startswith("summarize "):
            parts = stripped.split(maxsplit=1)
            return parts[1].strip() if len(parts) > 1 else ""
        return stripped

    def handle(self, arg: str) -> str:
        if not arg:
            return "Usage: summarise <call_id or summary query>"
        return self._summary_service.summarise(arg.strip())


class AskIntent(IntentInterface):
    """Handles 'ask <question>' or free-form question intent."""

    def __init__(self, qa_service: QAService) -> None:
        self._qa_service = qa_service

    def extract(self, raw: str) -> str:
        stripped = raw.strip()
        if stripped.lower().startswith("ask "):
            return stripped.split(maxsplit=1)[1].strip()
        return stripped

    def handle(self, arg: str) -> str:
        if not arg:
            return "Usage: ask <question>"
        return self._qa_service.answer(arg)
