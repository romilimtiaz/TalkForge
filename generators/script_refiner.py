from __future__ import annotations

from typing import Any

from config import AppConfig
from generators.ollama_client import OllamaClient, OllamaClientError
from generators.script_generator import normalize_script_payload
from prompts.templates import refinement_prompt
from utils.duration import count_spoken_words, target_word_count_range, target_word_count_total
from utils.models import OutlinePlan, PodcastRequest
from utils.spoken_english import rewrite_spoken_phrase


def _segment_expansion_pair(segment: dict[str, Any], cycle: int) -> list[dict[str, str]]:
    style = str(segment.get("segment_style") or "exploratory").strip()
    tension = rewrite_spoken_phrase(
        str(segment.get("tension_point") or "there's still a lot we don't know here.").strip()
    )
    talking_points = [
        rewrite_spoken_phrase(str(point).strip())
        for point in (segment.get("talking_points") or [])
        if str(point).strip()
    ]
    anchor = talking_points[min(cycle, len(talking_points) - 1)] if talking_points else rewrite_spoken_phrase(str(segment.get("heading") or "this issue"))

    style_pairs = {
        "exploratory": [
            (
                "[curious] So if that's the surface version, what are people missing underneath it?",
                f"[thoughtful] Usually the tradeoff. {anchor}",
            ),
            (
                "[curious] Right, and that's the part people react to before they really sit with it.",
                "[calm] Exactly. Once you slow it down, the shape of the issue changes.",
            ),
        ],
        "debate": [
            (
                "[skeptical] Yeah, but that still feels too optimistic.",
                f"[serious] Fair. {tension}",
            ),
            (
                "[skeptical] Okay, but doesn't that ignore what's already happening?",
                "[thoughtful] Only if we let one loud example stand in for the whole picture.",
            ),
        ],
        "practical": [
            (
                "[curious] So what would a real team actually notice first?",
                f"[calm] Usually it shows up in workflow first. {anchor}",
            ),
            (
                "[skeptical] And if nobody feels it in the workflow, the hype probably got there first.",
                "[thoughtful] Usually the people closest to repetitive work and review cycles are the first to notice it.",
            ),
        ],
        "reflective": [
            (
                "[concerned] I mean, that's the part people carry home with them.",
                f"[thoughtful] Exactly. {anchor}",
            ),
            (
                "[concerned] Right, because this lands as stress before it lands as strategy.",
                "[calm] And once you see that, the whole conversation sounds different.",
            ),
        ],
        "forward-looking": [
            (
                "[curious] Then what are you actually watching next?",
                f"[serious] I'd watch the signals, not the slogans. {anchor}",
            ),
            (
                "[skeptical] Fine, but predictions are cheap. What changes first in the real world?",
                "[thoughtful] Exactly. The next phase shows up in behavior before it shows up in big declarations.",
            ),
        ],
        "closing": [
            (
                "[thoughtful] Right, so what's the honest takeaway here?",
                f"[calm] Probably this: {anchor}",
            ),
            (
                "[thoughtful] And that's what people are really trying to sort out.",
                "[serious] Exactly. Better judgment matters more than louder certainty.",
            ),
        ],
    }
    pair_set = style_pairs.get(style, style_pairs["exploratory"])
    host_b_line, host_a_line = pair_set[cycle % len(pair_set)]
    return [
        {"speaker": "Host B", "text": host_b_line},
        {"speaker": "Host A", "text": host_a_line},
    ]


def _expand_short_script(
    payload: dict[str, Any],
    min_words: int,
    max_passes: int = 4,
) -> dict[str, Any]:
    working = {
        "intro": list(payload.get("intro", [])),
        "segments": [dict(segment) for segment in payload.get("segments", [])],
        "closing_summary": list(payload.get("closing_summary", [])),
        "final_sign_off": list(payload.get("final_sign_off", [])),
    }

    for segment in working["segments"]:
        segment["turns"] = list(segment.get("turns", []))

    current_words = count_spoken_words(working)
    if current_words >= min_words:
        return working

    for cycle in range(max_passes):
        for segment in working["segments"]:
            segment["turns"].extend(_segment_expansion_pair(segment, cycle))
            current_words = count_spoken_words(working)
            if current_words >= min_words:
                return working

    working["closing_summary"].insert(
        0,
        {
            "speaker": "Host B",
            "text": "[thoughtful] One thing I keep coming back to is how badly people want a neat answer, even when the story clearly isn't neat.",
        },
    )
    working["closing_summary"].append(
        {
            "speaker": "Host A",
            "text": "[serious] And that's usually the cue to slow down, separate what feels clear from what still doesn't, and stay honest about the uncertainty.",
        }
    )
    return working


class ScriptRefiner:
    def __init__(self, client: OllamaClient, config: AppConfig) -> None:
        self.client = client
        self.config = config

    def refine(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        outline: OutlinePlan,
        draft_payload: dict[str, Any],
        feedback_notes: list[str] | None = None,
    ) -> dict[str, Any]:
        target_words = target_word_count_total(request.duration_minutes, self.config.target_wpm)
        min_words, max_words = target_word_count_range(
            request.duration_minutes,
            self.config.min_wpm,
            self.config.max_wpm,
        )
        current_words = count_spoken_words(draft_payload)

        prompt = refinement_prompt(
            request,
            title,
            summary,
            outline,
            draft_payload,
            target_words,
            min_words,
            max_words,
            current_words,
            feedback_notes=feedback_notes,
        )

        try:
            payload = self.client.generate_json(prompt)
            normalized = normalize_script_payload(payload, request, outline, title)
        except OllamaClientError:
            normalized = normalize_script_payload(draft_payload, request, outline, title)
            normalized_words = count_spoken_words(normalized)
            if normalized_words < min_words:
                return _expand_short_script(normalized, min_words)
            return normalized

        normalized_words = count_spoken_words(normalized)
        if min_words <= normalized_words <= max_words:
            return normalized

        if normalized_words < min_words:
            duration_note = (
                f"\n\nThe refined draft is still too short at about {normalized_words} words. "
                f"Add meaningful follow-up questions and grounded answers until the script lands between {min_words} and {max_words} words."
            )
        else:
            duration_note = (
                f"\n\nThe refined draft is still too long at about {normalized_words} words. "
                f"Tighten the least useful exposition until the script lands between {min_words} and {max_words} words."
            )

        try:
            retry_payload = self.client.generate_json(prompt + duration_note)
            retried = normalize_script_payload(retry_payload, request, outline, title)
        except OllamaClientError:
            retried = normalized
        retried_words = count_spoken_words(retried)
        if retried_words < min_words:
            return _expand_short_script(retried, min_words)
        return retried
