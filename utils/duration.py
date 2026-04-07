from __future__ import annotations

import re
from typing import Any


TAG_RE = re.compile(r"\[[^\]]+\]")
WORD_RE = re.compile(r"\b[\w']+\b")


def clean_spoken_text(text: str) -> str:
    return TAG_RE.sub(" ", text)


def spoken_word_count(text: str) -> int:
    return len(WORD_RE.findall(clean_spoken_text(text)))


def count_spoken_words(payload: dict[str, Any]) -> int:
    total = 0
    for key in ("intro", "closing_summary", "final_sign_off"):
        for turn in payload.get(key, []):
            if isinstance(turn, dict):
                total += spoken_word_count(str(turn.get("text") or ""))
    for segment in payload.get("segments", []):
        if not isinstance(segment, dict):
            continue
        for turn in segment.get("turns", []):
            if isinstance(turn, dict):
                total += spoken_word_count(str(turn.get("text") or ""))
    return total


def estimate_duration_minutes(word_count: int, wpm: int) -> float:
    if wpm <= 0:
        raise ValueError("wpm must be greater than 0.")
    return word_count / float(wpm)


def target_word_count_total(duration_minutes: float, target_wpm: int) -> int:
    return round(duration_minutes * target_wpm)


def target_word_count_range(
    duration_minutes: float,
    min_wpm: int,
    max_wpm: int,
) -> tuple[int, int]:
    low = round(duration_minutes * min_wpm)
    high = round(duration_minutes * max_wpm)
    return low, high
