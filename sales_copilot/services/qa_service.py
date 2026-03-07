from __future__ import annotations

from pathlib import Path
from typing import List

from sales_copilot.config import Settings, PROJECT_ROOT
from sales_copilot.retrieval.retriever import Retriever
from sales_copilot.clients.llm_client import LLMClientInterface, get_llm_client
from sales_copilot.storage.models import Segment


PROMPTS_DIR = PROJECT_ROOT / "prompts"


class QAService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._retriever = Retriever(settings)
        self._llm_client: LLMClientInterface = get_llm_client(settings)

    def _load_prompt_template(self) -> str:
        path = PROMPTS_DIR / "qa_prompt.txt"
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _format_context(segments: List[Segment]) -> str:
        lines = []
        for seg in segments:
            source = f"[{seg.call_id} | {seg.timestamp} | {seg.speaker}]"
            lines.append(f"{source} {seg.text}")
        return "\n".join(lines)

    def answer(self, question: str) -> str:
        segments = self._retriever.retrieve(question, k=5)
        if not segments:
            return "Insufficient information found in transcripts."

        template = self._load_prompt_template()
        context = self._format_context(segments)
        prompt = template.format(context=context, question=question)
        return self._llm_client.generate(prompt)
