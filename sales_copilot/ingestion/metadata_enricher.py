from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List


@dataclass(frozen=True)
class SegmentMetadata:
    call_type: str
    speaker_role: str
    topic_tags: List[str]
    sentiment: str


def build_segment_metadata(
    call_type: str | None,
    speaker: str,
    text: str,
) -> SegmentMetadata:
    return SegmentMetadata(
        call_type=(call_type or "unknown"),
        speaker_role=infer_speaker_role(speaker),
        topic_tags=infer_topic_tags(text),
        sentiment=infer_sentiment(text),
    )


def build_embedding_input(text: str, metadata: SegmentMetadata) -> str:
    tags = ", ".join(metadata.topic_tags) if metadata.topic_tags else "general"
    return (
        f"Call Type: {metadata.call_type}\n"
        f"Speaker Role: {metadata.speaker_role}\n"
        f"Topic Tags: {tags}\n"
        f"Sentiment: {metadata.sentiment}\n"
        f"Transcript: {text}"
    )


def infer_speaker_role(speaker: str) -> str:
    s = speaker.strip().lower()
    seller_keywords = [
        "ae",
        "sales",
        "account executive",
        "rep",
        "seller",
        "solutions engineer",
        "se",
        "csm",
    ]
    buyer_keywords = [
        "prospect",
        "customer",
        "buyer",
        "client",
        "cto",
        "ciso",
        "vp",
        "director",
        "manager",
    ]
    legal_keywords = ["legal", "counsel"]
    procurement_keywords = ["procurement", "purchasing"]

    if any(k in s for k in seller_keywords):
        return "seller"
    if any(k in s for k in legal_keywords):
        return "legal"
    if any(k in s for k in procurement_keywords):
        return "procurement"
    if any(k in s for k in buyer_keywords):
        return "buyer"
    return "unknown"


def infer_topic_tags(text: str) -> List[str]:
    t = text.lower()
    tags: List[str] = []
    if _has_any(t, ["price", "pricing", "discount", "budget", "cost", "quote"]):
        tags.append("pricing")
    if _has_any(
        t,
        ["security", "soc2", "iso", "compliance", "gdpr", "encryption", "pen test"],
    ):
        tags.append("security")
    if _has_any(t, ["legal", "msa", "dpa", "contract", "terms", "redline"]):
        tags.append("legal")
    if _has_any(t, ["sla", "uptime", "support", "response time"]):
        tags.append("sla")
    if _has_any(t, ["objection", "concern", "hesitant", "pushback", "risk"]):
        tags.append("objection")
    if _has_any(
        t,
        ["timeline", "next step", "next steps", "go-live", "kickoff", "implementation"],
    ):
        tags.append("timeline")
    if _has_any(t, ["negotiat", "counter", "final offer", "approve", "approval"]):
        tags.append("negotiation")
    return tags


def infer_sentiment(text: str) -> str:
    t = text.lower()
    strong_positive_terms = [
        "excellent",
        "fantastic",
        "great",
        "approved",
        "confirmed",
        "committed",
        "signed off",
        "green light",
        "moving forward",
        "no objections",
        "definitely",
        "absolutely",
    ]
    positive_terms = [
        "good",
        "agree",
        "agreed",
        "works",
        "sounds good",
        "reasonable",
        "happy",
        "comfortable",
        "confident",
        "open to",
        "willing",
        "yes",
        "yep",
        "makes sense",
        "acceptable",
        "fine",
    ]
    strong_negative_terms = [
        "deal breaker",
        "unacceptable",
        "blocked",
        "hard no",
        "cannot",
        "can't",
        "won't",
        "not possible",
        "over budget",
        "too expensive",
        "security risk",
        "legal risk",
        "reject",
        "decline",
    ]
    negative_terms = [
        "concern",
        "worried",
        "issue",
        "problem",
        "blocker",
        "risk",
        "expensive",
        "hesitant",
        "pushback",
        "uncertain",
        "not sure",
        "difficult",
        "challenging",
        "delay",
        "pending",
        "needs review",
    ]

    positive_score = (
        2 * _count_hits(t, strong_positive_terms) + _count_hits(t, positive_terms)
    )
    negative_score = (
        2 * _count_hits(t, strong_negative_terms) + _count_hits(t, negative_terms)
    )

    if positive_score == 0 and negative_score == 0:
        return "neutral"

    # Strong presence on both sides means uncertainty/negotiation tension.
    if positive_score > 0 and negative_score > 0 and abs(positive_score - negative_score) <= 1:
        return "mixed"

    delta = positive_score - negative_score
    if delta >= 4:
        return "very_positive"
    if delta >= 2:
        return "positive"
    if delta == 1:
        return "slightly_positive"
    if delta <= -4:
        return "very_negative"
    if delta <= -2:
        return "negative"
    if delta == -1:
        return "slightly_negative"
    return "neutral"


def _has_any(text: str, terms: List[str]) -> bool:
    return any(term in text for term in terms)


def _count_hits(text: str, terms: List[str]) -> int:
    total = 0
    for term in terms:
        pattern = r"\b" + re.escape(term) + r"\b"
        total += len(re.findall(pattern, text))
    return total
