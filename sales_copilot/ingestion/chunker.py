from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from sales_copilot.ingestion.parser import Utterance


def _simple_tokenise(text: str) -> List[str]:
    return text.split()


@dataclass
class Chunk:
    id_: str
    text: str
    metadata: Dict[str, str | int]


def chunk_utterances(
    call_id: str,
    utterances: Iterable[Utterance],
    min_turns: int = 6,
    max_turns: int = 12,
) -> List[Chunk]:
    """
    Dialogue-based chunking.

    A chunk is built from consecutive dialogue turns (utterances). We prefer
    splitting at natural turn boundaries after at least `min_turns`, and we
    enforce a hard cap of `max_turns` to keep chunk size bounded.
    """
    if min_turns <= 0:
        raise ValueError("min_turns must be > 0")
    if max_turns < min_turns:
        raise ValueError("max_turns must be >= min_turns")

    utterance_list = list(utterances)
    if not utterance_list:
        return []

    chunks: List[Chunk] = []
    buffer: List[Utterance] = []
    start_ts: str | None = None

    for i, utt in enumerate(utterance_list):
        if start_ts is None:
            start_ts = utt.timestamp

        buffer.append(utt)
        turn_count = len(buffer)

        is_last = i == len(utterance_list) - 1
        next_speaker = None if is_last else utterance_list[i + 1].speaker
        speaker_change_after_turn = (next_speaker is not None) and (
            next_speaker != utt.speaker
        )

        should_flush = (
            is_last
            or turn_count >= max_turns
            or (turn_count >= min_turns and speaker_change_after_turn)
        )
        if not should_flush:
            continue

        speakers = {u.speaker for u in buffer if u.speaker}
        chunk_speaker = next(iter(speakers)) if len(speakers) == 1 else "Multiple"
        chunk_text = "\n".join(f"{u.speaker}: {u.text}" for u in buffer)
        token_count = sum(len(_simple_tokenise(u.text)) for u in buffer)
        chunks.append(
            Chunk(
                id_=f"{call_id}:{start_ts or '00:00'}:{len(chunks)}",
                text=chunk_text,
                metadata={
                    "call_id": call_id,
                    "speaker": chunk_speaker,
                    "start_timestamp": start_ts or "00:00",
                    "token_count": token_count,
                },
            )
        )
        buffer = []
        start_ts = None

    return chunks
