from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


ALLOWED_SCHEMA: dict[str, set[str]] = {
    "calls": {"id", "file_name", "call_type", "created_at"},
    "segments": {
        "id",
        "call_id",
        "speaker",
        "timestamp",
        "text",
        "token_count",
        "embedding_id",
    },
}
DISALLOWED_SQL_TOKENS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "create",
    "replace",
    "truncate",
    "attach",
    "pragma",
}


class QueryPlanError(ValueError):
    pass


class QueryPlanParseError(QueryPlanError):
    pass


class QueryPlanValidationError(QueryPlanError):
    pass


@dataclass(frozen=True)
class ColumnFilter:
    value: str | None = None
    order: str | None = None
    offset: int | None = None

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "ColumnFilter":
        allowed = {"value", "order", "offset"}
        extra = sorted(set(raw.keys()) - allowed)
        if extra:
            raise QueryPlanValidationError(
                f"Unsupported filter keys: {', '.join(extra)}"
            )

        value = raw.get("value")
        if value is not None and not isinstance(value, str):
            raise QueryPlanValidationError("filter.value must be a string")

        order = raw.get("order")
        if order is not None:
            if not isinstance(order, str):
                raise QueryPlanValidationError("filter.order must be a string")
            normalized_order = order.strip().lower()
            if normalized_order not in {"asc", "desc"}:
                raise QueryPlanValidationError("filter.order must be 'asc' or 'desc'")
            order = normalized_order

        offset = raw.get("offset")
        if offset is not None:
            if isinstance(offset, bool) or not isinstance(offset, int):
                raise QueryPlanValidationError("filter.offset must be an integer")
            if offset < 0:
                raise QueryPlanValidationError("filter.offset must be >= 0")

        return cls(value=value, order=order, offset=offset)


@dataclass(frozen=True)
class QueryPlan:
    table: str
    filters: dict[str, ColumnFilter]
    limit: int = 1

    @classmethod
    def from_llm_output(cls, raw_text: str) -> "QueryPlan":
        payload = _extract_json_object(raw_text)
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise QueryPlanParseError("LLM output is not valid JSON") from exc
        if not isinstance(data, Mapping):
            raise QueryPlanValidationError("Query plan must be a JSON object")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "QueryPlan":
        allowed_top_level = {"table", "filters", "limit", "operation"}
        extra_top_level = sorted(set(data.keys()) - allowed_top_level)
        if extra_top_level:
            raise QueryPlanValidationError(
                f"Unsupported top-level keys: {', '.join(extra_top_level)}"
            )

        operation = str(data.get("operation", "select")).strip().lower()
        if operation != "select":
            raise QueryPlanValidationError("Only SELECT operations are allowed")

        table_raw = data.get("table")
        if not isinstance(table_raw, str) or not table_raw.strip():
            raise QueryPlanValidationError("table is required")
        table = table_raw.strip().lower()

        if "join" in table:
            raise QueryPlanValidationError("Joins are not permitted")
        if table not in ALLOWED_SCHEMA:
            raise QueryPlanValidationError(f"Table not allowed: {table}")

        filters_raw = data.get("filters", {})
        if filters_raw is None:
            filters_raw = {}
        if not isinstance(filters_raw, Mapping):
            raise QueryPlanValidationError("filters must be an object")

        allowed_columns = ALLOWED_SCHEMA[table]
        parsed_filters: dict[str, ColumnFilter] = {}
        for column in sorted(filters_raw.keys()):
            if column not in allowed_columns:
                raise QueryPlanValidationError(f"Column not allowed: {column}")
            filter_raw = filters_raw[column]
            if not isinstance(filter_raw, Mapping):
                raise QueryPlanValidationError(
                    f"Filter for column '{column}' must be an object"
                )
            parsed_filters[column] = ColumnFilter.from_raw(filter_raw)

        limit_raw = data.get("limit", 1)
        if isinstance(limit_raw, bool) or not isinstance(limit_raw, int):
            raise QueryPlanValidationError("limit must be an integer")
        if limit_raw < 1 or limit_raw > 25:
            raise QueryPlanValidationError("limit must be between 1 and 25")

        _reject_disallowed_tokens(data)

        return cls(table=table, filters=parsed_filters, limit=limit_raw)


@dataclass(frozen=True)
class SQLStatement:
    sql: str
    params: tuple[Any, ...]


def build_select_sql(plan: QueryPlan, columns: tuple[str, ...] = ("id",)) -> SQLStatement:
    if not columns:
        raise QueryPlanValidationError("At least one selected column is required")

    allowed_columns = ALLOWED_SCHEMA[plan.table]
    for col in columns:
        if col not in allowed_columns:
            raise QueryPlanValidationError(f"Selected column not allowed: {col}")

    where_clauses: list[str] = []
    order_clauses: list[str] = []
    params: list[Any] = []
    offset_value: int | None = None

    for column in sorted(plan.filters.keys()):
        filt = plan.filters[column]
        if filt.value is not None:
            where_clauses.append(f"{column} = ?")
            params.append(filt.value)
        if filt.order is not None:
            order_clauses.append(f"{column} {filt.order.upper()}")
        if filt.offset is not None:
            if offset_value is not None:
                raise QueryPlanValidationError("Only one offset is allowed per query")
            offset_value = filt.offset

    sql_parts = [f"SELECT {', '.join(columns)} FROM {plan.table}"]
    if where_clauses:
        sql_parts.append("WHERE " + " AND ".join(where_clauses))
    if order_clauses:
        sql_parts.append("ORDER BY " + ", ".join(order_clauses))
    sql_parts.append("LIMIT ?")
    params.append(plan.limit)
    if offset_value is not None:
        sql_parts.append("OFFSET ?")
        params.append(offset_value)

    return SQLStatement(sql=" ".join(sql_parts), params=tuple(params))


def execute_select(db_path: Path, statement: SQLStatement) -> list[sqlite3.Row]:
    normalized_sql = " ".join(statement.sql.strip().split()).lower()
    if not normalized_sql.startswith("select "):
        raise QueryPlanValidationError("Only SELECT statements are allowed")
    if ";" in normalized_sql:
        raise QueryPlanValidationError("Semicolons are not allowed in SQL statements")
    for token in DISALLOWED_SQL_TOKENS:
        if re.search(rf"\b{token}\b", normalized_sql):
            raise QueryPlanValidationError(f"Disallowed SQL token detected: {token}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(statement.sql, statement.params).fetchall()
    finally:
        conn.close()
    return rows

def schema_context_text() -> str:
    return (
        "Allowed tables and columns:\n"
        "- calls(id TEXT, file_name TEXT, call_type TEXT, created_at TIMESTAMP)\n"
        "Rules:\n"
        "- Only one table is allowed.\n"
        "- No joins.\n"
        "- No write operations.\n"
        "- Return only JSON with keys: table, filters, limit.\n"
        "- filters.<column> supports: order (asc|desc), offset (int >= 0)."
    )


def _extract_json_object(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        raise QueryPlanParseError("No JSON object found in LLM output")
    return match.group(0)


def _reject_disallowed_tokens(payload: Any) -> None:
    if isinstance(payload, str):
        lowered = payload.lower()
        if "join" in lowered:
            raise QueryPlanValidationError("Joins are not permitted")
        for token in DISALLOWED_SQL_TOKENS:
            if re.search(rf"\b{token}\b", lowered):
                raise QueryPlanValidationError(
                    f"Disallowed write-style token in plan payload: {token}"
                )
        return
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _reject_disallowed_tokens(key)
            _reject_disallowed_tokens(value)
        return
    if isinstance(payload, list):
        for item in payload:
            _reject_disallowed_tokens(item)
