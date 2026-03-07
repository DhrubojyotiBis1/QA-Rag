from __future__ import annotations

from typing import Optional


def infer_call_type_from_query(query: str) -> Optional[str]:
    """
    Very simple metadata routing heuristics based on the spec.
    """
    q = query.lower()
    if "pricing" in q or "price" in q:
        return "pricing"
    if "discount" in q:
        return "pricing_or_negotiation"
    if "security" in q or "objection" in q:
        return "objection"
    if "sla" in q:
        return "negotiation_or_objection"
    return None

