from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


LINE_RE = re.compile(r"^\[(\d{2}:\d{2})\]\s*(.+?):\s*(.+)$")


@dataclass
class Utterance:
    timestamp: str
    speaker: str
    text: str


def parse_transcript(path: Path) -> List[Utterance]:
    """
    Parse a transcript file of the form:
    [MM:SS] Speaker: Dialogue
    """
    utterances: List[Utterance] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = LINE_RE.match(raw)
        if not m:
            continue
        timestamp, speaker, text = m.groups()
        utterances.append(Utterance(timestamp=timestamp, speaker=speaker, text=text))
    return utterances


def iter_texts(utterances: Iterable[Utterance]) -> Iterable[str]:
    for u in utterances:
        yield u.text

