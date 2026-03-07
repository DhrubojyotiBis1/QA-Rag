from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List

import faiss  # type: ignore
import numpy as np


class IntentEnum(str, Enum):
    LIST_CALLS = "list_calls"
    INGEST = "ingest"
    SUMMARISE = "summarise"
    ASK = "ask"


@dataclass(frozen=True)
class IntentMatch:
    intent: IntentEnum
    score: float


class EmbeddingIntentClassifier:
    """
    Lightweight semantic intent classifier using sentence embeddings + FAISS.
    """

    def __init__(self, embedder: object, min_command_score: float = 0.30) -> None:
        self._embedder = embedder
        self._min_command_score = min_command_score
        self._examples = self._build_examples()
        self._labels = [label for label, _text in self._examples]
        self._index = self._build_index([text for _label, text in self._examples])

    @staticmethod
    def _build_examples() -> List[tuple[IntentEnum, str]]:
        list_calls_examples = [
            "list calls",
            "list all calls",
            "show calls",
            "show all calls",
            "show me the calls",
            "display calls",
            "display all ingested calls",
            "what calls are available",
            "which calls do we have",
            "which calls are ingested",
            "what transcripts are loaded",
            "view ingested transcripts",
            "see uploaded call history",
            "give me the call list",
            "print all call ids",
            "show call inventory",
            "list existing call records",
            "list available transcripts",
        ]

        ingest_examples = [
            "ingest this transcript file",
            "ingest /path/to/call.txt",
            "please ingest file",
            "import a call transcript",
            "import this transcript",
            "load this file into the system",
            "load transcript from disk",
            "index this transcript",
            "index this call file",
            "add new call transcript",
            "add this call to the database",
            "store and index this transcript",
            "process and ingest transcript",
            "parse and ingest this file",
            "bring this transcript into copilot",
            "upload transcript and index it",
            "read and store this call log",
            "ingest transcript now",
        ]

        summarise_examples = [
            "summarise this call",
            "summarize this call",
            "summaries last call",
            "summeries last call",
            "summary for last call",
            "summarise the latest call",
            "summarise call details",
            "summarize call details",
            "give me a call summary",
            "create summary for call",
            "generate summary for 1_demo_call",
            "summarise 1_demo_call",
            "summarize 2_pricing_call",
            "brief this call",
            "recap the conversation",
            "what is the call recap",
            "prepare executive summary for this call",
            "tl;dr this sales call",
            "summarise key points from the call",
            "show discussion summary",
            "tell me main takeaways for this call",
            "build a summary for call id",
            "summeries call between today and yesterday",
            "summaries call between today and yesterday",
            "summarise calls between today and yesterday",
            "summarize calls between today and yesterday",
            "summary of calls from yesterday to today",
            "summarise calls from yesterday",
            "summarize calls from yesterday",
            "summeries from yesterday calls",
            "give me summaries for today calls",
            "call summaries for today",
            "summary for calls in last 24 hours",
            "summarise calls in the last 24 hours",
            "summarize calls in the last 24 hours",
            "summarise recent calls",
            "summary of recent calls",
            "summarise call between monday and tuesday",
            "summarize calls between jan 1 and jan 2",
            "give me summary for calls in date range",
            "summarise calls between two dates",
            "summaries for calls this week",
        ]

        ask_examples = [
            "ask a question",
            "what did they say about pricing",
            "find answer from transcripts",
            "tell me what happened in the call",
            "did they mention discount",
            "what objections were raised",
            "was security discussed",
            "what did legal ask for",
            "what pricing did we propose",
            "did they agree on next steps",
            "what was the customer concern",
            "who asked about sla",
            "what commitments were made",
            "what was decided in negotiation",
            "how did we handle the objection",
            "which speaker mentioned budget",
            "did we promise any timeline",
            "what are the action items",
        ]

        examples: List[tuple[IntentEnum, str]] = []
        examples.extend((IntentEnum.LIST_CALLS, text) for text in list_calls_examples)
        examples.extend((IntentEnum.INGEST, text) for text in ingest_examples)
        examples.extend((IntentEnum.SUMMARISE, text) for text in summarise_examples)
        examples.extend((IntentEnum.ASK, text) for text in ask_examples)
        return examples

    def _build_index(self, texts: Iterable[str]) -> faiss.Index:
        embeddings = self._embedder.embed(texts)
        arr = np.asarray(embeddings, dtype="float32")
        arr = self._normalise(arr)
        dim = int(arr.shape[1])
        index = faiss.IndexFlatIP(dim)
        index.add(arr)
        return index

    @staticmethod
    def _normalise(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def classify(self, text: str) -> IntentMatch:
        query = np.asarray(self._embedder.embed([text]), dtype="float32")
        query = self._normalise(query)
        scores, ids = self._index.search(query, k=1)
        idx = int(ids[0][0])
        score = float(scores[0][0])
        if idx < 0:
            return IntentMatch(intent=IntentEnum.ASK, score=0.0)

        intent = self._labels[idx]
        if intent != IntentEnum.ASK and score < self._min_command_score:
            return IntentMatch(intent=IntentEnum.ASK, score=score)
        return IntentMatch(intent=intent, score=score)
