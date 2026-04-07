from __future__ import annotations

import re


INSTRUCTION_START_PATTERNS = [
    re.compile(r"^(show|explain|describe|outline|list|demonstrate|compare|use)\b", re.IGNORECASE),
    re.compile(r"^(end with|walk through|name the|spell out|state the|start with)\b", re.IGNORECASE),
    re.compile(r"^give\b", re.IGNORECASE),
]

INSTRUCTION_PHRASES = [
    re.compile(r"\b(show the|show where|show why)\b", re.IGNORECASE),
    re.compile(r"\b(end with|start with|walk through)\b", re.IGNORECASE),
    re.compile(r"\b(name the|spell out|state the|list the)\b", re.IGNORECASE),
    re.compile(r"\b(use a real|use a day-to-day|use a real-world)\b", re.IGNORECASE),
    re.compile(r"\b(compare two|compare three|demonstrate how)\b", re.IGNORECASE),
    re.compile(r"\bgrounded frame\b", re.IGNORECASE),
    re.compile(r"\bwriter metadata\b", re.IGNORECASE),
    re.compile(r"\bcontent notes?\b", re.IGNORECASE),
]

META_PHRASES = [
    re.compile(r"\breturn json\b", re.IGNORECASE),
    re.compile(r"\bjson only\b", re.IGNORECASE),
    re.compile(r"\bmain question\b", re.IGNORECASE),
    re.compile(r"\btalking points?\b", re.IGNORECASE),
    re.compile(r"\bsegment takeaway\b", re.IGNORECASE),
]

INCOMPLETE_ENDING_RE = re.compile(
    r"\b(and|or|but|because|with|to|for|of|in|on|at|from|by|that|which|who|if|when|while|into|onto|under|over|than|as|about|around|through)\.?$",
    re.IGNORECASE,
)
BROKEN_MIDDLE_RE = re.compile(
    r"\b(usually it'?s|i'?m watching|fair\.\s*me argue|you should\.\s*or should|exactly\.\s*it'?s also worth)\b",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def contains_instruction_language(line: str) -> bool:
    text = _normalize(line)
    if not text:
        return False
    lowered = text.lower()
    if any(pattern.search(text) for pattern in INSTRUCTION_PHRASES):
        return True
    if any(pattern.search(text) for pattern in META_PHRASES):
        return True
    if lowered.count(":") == 1 and any(pattern.match(text) for pattern in INSTRUCTION_START_PATTERNS):
        return True
    if any(pattern.match(text) for pattern in INSTRUCTION_START_PATTERNS):
        return True
    return False


def looks_incomplete_thought(line: str) -> bool:
    text = _normalize(line)
    if not text:
        return True
    if BROKEN_MIDDLE_RE.search(text):
        return True
    if INCOMPLETE_ENDING_RE.search(text.rstrip("\"'”’")):
        return True
    if text.endswith((" -", " –", " —", ":", ";", ",")):
        return True
    if re.search(r"\b(and|but|or)\s+[A-Z][a-z]+", text) and not re.search(r"[.!?]\s+[A-Z]", text):
        return True
    return False


def detect_prompt_leakage(line: str) -> list[str]:
    issues: list[str] = []
    if contains_instruction_language(line):
        issues.append("instruction_language")
    if any(pattern.search(_normalize(line)) for pattern in META_PHRASES):
        issues.append("meta_prompt")
    if looks_incomplete_thought(line):
        issues.append("incomplete_thought")
    return issues

