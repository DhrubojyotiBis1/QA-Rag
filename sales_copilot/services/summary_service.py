from __future__ import annotations

from pathlib import Path

from sales_copilot.config import Settings, PROJECT_ROOT
from sales_copilot.clients.llm_client import LLMClientInterface, get_llm_client
from sales_copilot.services.structured_query import (
    QueryPlan,
    QueryPlanError,
    build_select_sql,
    execute_select,
    schema_context_text,
)
from sales_copilot.storage.db import Database

PROMPTS_DIR = PROJECT_ROOT / "prompts"


class SummaryService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._db = Database(settings.db_path)
        self._llm_client: LLMClientInterface = get_llm_client(settings)

    def _load_prompt_template(self, name: str) -> str:
        template_path = PROMPTS_DIR / f"{name}.txt"
        return template_path.read_text(encoding="utf-8")

    def summarise(self, query: str) -> str:
        normalized_query = query.strip()
        if not normalized_query:
            return "Usage: summarise <call_id or summary query>"

        if self._call_exists(normalized_query):
            return self.summarise_call(normalized_query)

        try:
            call_ids = self._resolve_call_id_from_query(normalized_query)
        except QueryPlanError as exc:
            return f"Could not build a safe query plan: {exc}"

        if not call_ids:
            return f"No calls matched summary query: {normalized_query}"
        if len(call_ids) == 1:
            return self.summarise_call(call_ids[0])

        summaries = [
            f"Summary for {call_id}:\n{self.summarise_call(call_id)}"
            for call_id in call_ids
        ]
        return "\n\n".join(summaries)

    def summarise_call(self, call_id: str) -> str:
        segments = self._db.get_segments_by_call_id(call_id)
        if not segments:
            return f"No segments found for call_id={call_id}."

        template = self._load_prompt_template("summary_prompt")
        context = "\n".join(
            f"[{s.call_id} | {s.timestamp} | {s.speaker}] {s.text}" for s in segments
        )
        prompt = template.format(context=context)
        return self._llm_client.generate(prompt)

    def _call_exists(self, call_id: str) -> bool:
        return self._db.call_exists(call_id)

    def _resolve_call_id_from_query(self, query: str) -> list[str]:
        prompt = self._build_query_plan_prompt(query)
        raw_plan = self._llm_client.generate(prompt)
        plan = QueryPlan.from_llm_output(raw_plan)
        selected_columns = ("call_id",) if plan.table == "segments" else ("id",)
        statement = build_select_sql(plan, columns=selected_columns)
        rows = execute_select(self._settings.db_path, statement)
        if not rows:
            return []

        key = "call_id" if plan.table == "segments" else "id"
        call_ids = []
        seen = set()
        for row in rows:
            call_id = str(row[key]).strip()
            if call_id and call_id not in seen:
                seen.add(call_id)
                call_ids.append(call_id)
        return call_ids

    def _build_query_plan_prompt(self, query: str) -> str:
        template = self._load_prompt_template("query_plan_prompt")
        return template.format(
            schema_context=schema_context_text(),
            query=query,
        )
