from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from utils.script_quality import extract_leading_emotion_tag, normalize_for_comparison, normalize_whitespace


OPENING_LEAD_IN_RE = re.compile(
    r"^(yeah|right|wait|okay|hmm|fair|i mean|look|so|then)\s+",
    re.IGNORECASE,
)


def _opening_key(text: str, opening_words: int) -> str:
    normalized = normalize_for_comparison(text)
    normalized = normalize_whitespace(OPENING_LEAD_IN_RE.sub("", normalized))
    words = normalized.split()
    if len(words) < opening_words:
        return ""
    return " ".join(words[:opening_words])


def sentence_opening_repetitions(payload: dict[str, Any], opening_words: int = 3) -> list[str]:
    openings: defaultdict[str, list[str]] = defaultdict(list)
    for segment_index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            continue
        for turn in segment.get("turns", [])[:4]:
            if not isinstance(turn, dict):
                continue
            opening = _opening_key(str(turn.get("text") or ""), opening_words)
            if not opening:
                continue
            openings[opening].append(f"segment {segment_index}")
    return [
        f"Repeated sentence opening '{opening}' appears in {sorted(set(locations))}."
        for opening, locations in openings.items()
        if len(set(locations)) > 1
    ]


def emotional_sequence_repetitions(payload: dict[str, Any]) -> list[str]:
    sequences: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
    for segment_index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            continue
        tags = []
        for turn in segment.get("turns", []):
            if not isinstance(turn, dict):
                continue
            tag, _ = extract_leading_emotion_tag(str(turn.get("text") or ""))
            tags.append(tag or "-")
        compressed = []
        for tag in tags:
            if not compressed or compressed[-1] != tag:
                compressed.append(tag)
        key = tuple(compressed[:6])
        if len(key) >= 3:
            sequences[key].append(segment_index)
    return [
        f"Repeated emotional sequence across segments {segment_indexes}: {' -> '.join(sequence)}"
        for sequence, segment_indexes in sequences.items()
        if len(set(segment_indexes)) > 1
    ]


def turn_taking_structure_repetitions(payload: dict[str, Any]) -> list[str]:
    structures: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
    for segment_index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            continue
        signature = []
        for turn in segment.get("turns", [])[:6]:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "").strip().replace(" ", "_")
            text = normalize_whitespace(str(turn.get("text") or ""))
            kind = "ask" if "?" in text else "push" if any(
                marker in text.lower()
                for marker in ("but", "don't buy", "not fully convinced", "too optimistic", "ignore", "push back")
            ) else "react" if len(text.split()) <= 6 else "explain"
            signature.append(f"{speaker}:{kind}")
        key = tuple(signature)
        if len(key) >= 4:
            structures[key].append(segment_index)
    return [
        f"Repeated turn-taking structure across segments {segment_indexes}: {' | '.join(structure)}"
        for structure, segment_indexes in structures.items()
        if len(set(segment_indexes)) > 1
    ]


def multi_line_pattern_repetitions(payload: dict[str, Any], window_size: int = 4) -> list[str]:
    windows: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)
    for segment_index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            continue
        normalized_turns = []
        for turn in segment.get("turns", []):
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "").strip()
            text = normalize_for_comparison(str(turn.get("text") or ""))
            if text:
                normalized_turns.append(f"{speaker}:{text}")

        for index in range(max(0, len(normalized_turns) - window_size + 1)):
            window = tuple(normalized_turns[index : index + window_size])
            windows[window].append(segment_index)

    issues = []
    for window, segment_indexes in windows.items():
        if len(set(segment_indexes)) > 1:
            excerpt = " | ".join(part[:70] for part in window[:2])
            issues.append(
                f"Repeated multi-line dialogue pattern across segments {sorted(set(segment_indexes))}: {excerpt}"
            )
    return issues


def repetition_summary(payload: dict[str, Any]) -> list[str]:
    issues = []
    issues.extend(sentence_opening_repetitions(payload))
    issues.extend(emotional_sequence_repetitions(payload))
    issues.extend(turn_taking_structure_repetitions(payload))
    issues.extend(multi_line_pattern_repetitions(payload))
    return issues
