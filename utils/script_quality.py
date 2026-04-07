from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from utils.prompt_leakage import contains_instruction_language, looks_incomplete_thought
from utils.duration import spoken_word_count


ALLOWED_EMOTION_TAGS = {
    "calm",
    "curious",
    "concerned",
    "serious",
    "skeptical",
    "thoughtful",
    "slightly amused",
}

EMOTION_TAG_ALIASES = {
    "slightly skeptical": "skeptical",
    "slightly sceptical": "skeptical",
    "skeptical": "skeptical",
    "skeptical.": "skeptical",
    "warm": "thoughtful",
}

META_PATTERNS: dict[str, re.Pattern[str]] = {
    "prompt_leakage": re.compile(
        r"\b(return json|json only|prompt|instruction|outline|main question|segment takeaway|talking point)\b",
        re.IGNORECASE,
    ),
    "meta_segment": re.compile(
        r"\b(segment|subsection|section)\s+\d+\b",
        re.IGNORECASE,
    ),
    "planning_language": re.compile(
        r"\b(one host might argue|the hosts may disagree|let host [ab]|clarify the segment|plain english from)\b",
        re.IGNORECASE,
    ),
    "artifact_language": re.compile(
        r"\b(output format|generation instruction|refinement goal|follow this structure)\b",
        re.IGNORECASE,
    ),
    "placeholder_language": re.compile(
        r"(\[show name\]|\[podcast name\]|\bshow name\b|\bpodcast name\b)",
        re.IGNORECASE,
    ),
    "modelish_phrasing": re.compile(
        r"\b(the calmer reading is that|based on current reporting|what specific ai tools|what responsibilities should)\b",
        re.IGNORECASE,
    ),
}

FORMAL_PATTERNS = [
    re.compile(r"\bit is important to\b", re.IGNORECASE),
    re.compile(r"\bit is worth noting\b", re.IGNORECASE),
    re.compile(r"\bimplications? for society as a whole\b", re.IGNORECASE),
    re.compile(r"\bstructural significance\b", re.IGNORECASE),
    re.compile(r"\bhoning their skills\b", re.IGNORECASE),
    re.compile(r"\bsubstantial\b", re.IGNORECASE),
    re.compile(r"\bmoreover\b", re.IGNORECASE),
    re.compile(r"\bfurthermore\b", re.IGNORECASE),
    re.compile(r"\bin conclusion\b", re.IGNORECASE),
    re.compile(r"\bthe calmer reading is that\b", re.IGNORECASE),
    re.compile(r"\bbased on current reporting\b", re.IGNORECASE),
    re.compile(r"\baccording to (recent )?surveys\b", re.IGNORECASE),
    re.compile(r"\bwill be crucial in helping\b", re.IGNORECASE),
    re.compile(r"\bcontinue to advance\b", re.IGNORECASE),
    re.compile(r"\bthe current state of\b", re.IGNORECASE),
]

GENERIC_TAKEAWAY_PATTERNS = [
    re.compile(r"^\s*(the key is|stay measured|be balanced|it's complicated)\b", re.IGNORECASE),
    re.compile(r"\bgrounded takeaway\b", re.IGNORECASE),
]

CONTRACTION_RE = re.compile(
    r"\b(?:I'm|you're|we're|they're|that's|there's|it's|don't|can't|won't|isn't|aren't|didn't|doesn't|couldn't|shouldn't|wouldn't|I've|we've|you've|they've)\b",
    re.IGNORECASE,
)
TAG_RE = re.compile(r"^\s*\[([^\]]+)\]\s*")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WHITESPACE_RE = re.compile(r"\s+")
TURN_LEAD_IN_RE = re.compile(r"^(yeah|right|wait|okay|hmm|fair|i mean|so|then|hold on)\s+", re.IGNORECASE)


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_emotion_tag(tag: str | None) -> str | None:
    if not tag:
        return None
    cleaned = normalize_whitespace(tag.lower())
    cleaned = EMOTION_TAG_ALIASES.get(cleaned, cleaned)
    return cleaned if cleaned in ALLOWED_EMOTION_TAGS else None


def extract_leading_emotion_tag(text: str) -> tuple[str | None, str]:
    match = TAG_RE.match(text or "")
    if not match:
        return None, normalize_whitespace(text)
    tag = normalize_emotion_tag(match.group(1))
    body = normalize_whitespace((text or "")[match.end() :])
    return tag, body


def apply_emotion_tag(text: str, tag: str | None) -> str:
    clean_text = normalize_whitespace(text)
    normalized_tag = normalize_emotion_tag(tag)
    if normalized_tag:
        return f"[{normalized_tag}] {clean_text}".strip()
    return clean_text


def split_sentences(text: str) -> list[str]:
    clean = normalize_whitespace(text)
    if not clean:
        return []
    return [sentence.strip() for sentence in SENTENCE_SPLIT_RE.split(clean) if sentence.strip()]


def count_sentences(text: str) -> int:
    return len(split_sentences(text))


def normalize_for_comparison(text: str) -> str:
    _, body = extract_leading_emotion_tag(text)
    lowered = body.lower()
    lowered = re.sub(r"[^a-z0-9\s']", " ", lowered)
    return normalize_whitespace(lowered)


def normalize_dialogue_for_comparison(text: str) -> str:
    normalized = normalize_for_comparison(text)
    normalized = TURN_LEAD_IN_RE.sub("", normalized)
    return normalize_whitespace(normalized)


def detect_meta_prompt_leakage(text: str) -> list[str]:
    matches: list[str] = []
    for label, pattern in META_PATTERNS.items():
        if pattern.search(text or ""):
            matches.append(label)
    if contains_instruction_language(text):
        matches.append("instruction_language")
    if looks_incomplete_thought(text):
        matches.append("incomplete_thought")
    return matches


def is_formal_sentence(sentence: str) -> bool:
    sentence = sentence.strip()
    if not sentence:
        return False
    for pattern in FORMAL_PATTERNS:
        if pattern.search(sentence):
            return True

    words = spoken_word_count(sentence)
    if words >= 24 and not CONTRACTION_RE.search(sentence):
        abstract_hits = sum(
            1
            for token in ("significant", "implication", "therefore", "however", "moreover")
            if token in sentence.lower()
        )
        if abstract_hits >= 1:
            return True
    return False


def contains_contraction(text: str) -> bool:
    return bool(CONTRACTION_RE.search(text or ""))


def detect_generic_takeaway(text: str) -> bool:
    if not normalize_whitespace(text):
        return True
    return any(pattern.search(text) for pattern in GENERIC_TAKEAWAY_PATTERNS)


def iter_turns(payload: dict[str, Any]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for section_name in ("intro", "closing_summary", "final_sign_off"):
        for turn in payload.get(section_name, []):
            if isinstance(turn, dict):
                turns.append(turn)
    for segment in payload.get("segments", []):
        if not isinstance(segment, dict):
            continue
        for turn in segment.get("turns", []):
            if isinstance(turn, dict):
                turns.append(turn)
    return turns


def repeated_lines(payload: dict[str, Any], min_words: int = 5) -> list[str]:
    counter: Counter[str] = Counter()
    original: dict[str, str] = {}
    for turn in iter_turns(payload):
        text = str(turn.get("text") or "")
        normalized = normalize_dialogue_for_comparison(text)
        if spoken_word_count(normalized) < min_words:
            continue
        counter[normalized] += 1
        original.setdefault(normalized, normalize_whitespace(text))
    return [original[key] for key, count in counter.items() if count > 1]


def repeated_patterns(payload: dict[str, Any], window_size: int = 4) -> list[str]:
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
            excerpt = " | ".join(part[:60] for part in window[:2])
            issues.append(f"Repeated multi-turn pattern across segments {sorted(set(segment_indexes))}: {excerpt}")
    return issues


def formal_sentence_count(payload: dict[str, Any]) -> int:
    count = 0
    for turn in iter_turns(payload):
        for sentence in split_sentences(str(turn.get("text") or "")):
            if is_formal_sentence(sentence):
                count += 1
    return count


def all_sentences(payload: dict[str, Any]) -> list[str]:
    sentences: list[str] = []
    for turn in iter_turns(payload):
        sentences.extend(split_sentences(str(turn.get("text") or "")))
    return sentences


def tts_turn_issues(
    payload: dict[str, Any],
    *,
    max_turn_words: int,
    max_turn_sentences: int,
) -> list[str]:
    issues: list[str] = []
    for section_name in ("intro", "closing_summary", "final_sign_off"):
        for index, turn in enumerate(payload.get(section_name, []), start=1):
            issues.extend(
                _single_turn_tts_issues(
                    turn,
                    f"{section_name} turn {index}",
                    max_turn_words=max_turn_words,
                    max_turn_sentences=max_turn_sentences,
                )
            )
    for segment_index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            continue
        for turn_index, turn in enumerate(segment.get("turns", []), start=1):
            issues.extend(
                _single_turn_tts_issues(
                    turn,
                    f"segment {segment_index} turn {turn_index}",
                    max_turn_words=max_turn_words,
                    max_turn_sentences=max_turn_sentences,
                )
            )
    return issues


def _single_turn_tts_issues(
    turn: Any,
    label: str,
    *,
    max_turn_words: int,
    max_turn_sentences: int,
) -> list[str]:
    if not isinstance(turn, dict):
        return [f"{label} is not structured as a dialogue turn."]
    text = str(turn.get("text") or "")
    word_count = spoken_word_count(text)
    sentence_count = count_sentences(text)
    issues: list[str] = []
    if word_count > max_turn_words:
        issues.append(f"{label} is too long for TTS at {word_count} words.")
    if sentence_count > max_turn_sentences:
        issues.append(f"{label} has {sentence_count} sentences; keep turns tighter.")
    return issues


def weak_segment_issues(payload: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    for index, segment in enumerate(payload.get("segments", []), start=1):
        if not isinstance(segment, dict):
            issues.append(f"Segment {index} is malformed.")
            continue
        takeaway = str(segment.get("segment_takeaway") or "").strip()
        if detect_generic_takeaway(takeaway):
            issues.append(f"Segment {index} has a weak takeaway.")
        turns = [turn for turn in segment.get("turns", []) if isinstance(turn, dict)]
        if len(turns) < 6:
            issues.append(f"Segment {index} feels thin at only {len(turns)} turns.")
    return issues


def low_host_distinction_issues(payload: dict[str, Any]) -> list[str]:
    host_a_markers = 0
    host_b_markers = 0
    for turn in iter_turns(payload):
        text = str(turn.get("text") or "")
        if turn.get("speaker") == "Host A":
            if any(
                marker in text.lower()
                for marker in (
                    "let me start here",
                    "here's my pushback",
                    "in the real world",
                    "the human part is this",
                    "looking ahead",
                    "bottom line",
                    "if you slow it down",
                    "what matters",
                )
            ):
                host_a_markers += 1
        elif turn.get("speaker") == "Host B":
            if any(
                marker in text.lower()
                for marker in ("yeah", "right", "wait", "okay", "i mean", "hold on", "give me", "then what", "but")
            ):
                host_b_markers += 1
    if host_a_markers == 0 or host_b_markers == 0:
        return ["Host distinction is weak because one or both hosts are missing signature speech patterns."]
    return []
