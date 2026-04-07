from __future__ import annotations

import json


def parse_json_text(raw_text: str):
    text = raw_text.strip()
    if not text:
        raise ValueError("Response text was empty.")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    candidates = []
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])
    if "[" in text and "]" in text:
        candidates.append(text[text.find("[") : text.rfind("]") + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse JSON from model response.")
