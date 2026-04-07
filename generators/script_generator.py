from __future__ import annotations

from typing import Any

from config import AppConfig
from generators.ollama_client import OllamaClient
from prompts.templates import draft_dialogue_prompt
from utils.duration import target_word_count_range, target_word_count_total
from utils.models import OutlinePlan, PodcastRequest
from utils.segment_style_plan import style_for_index


def _normalize_speaker(raw_speaker: object, index: int) -> str:
    speaker = str(raw_speaker or "").strip()
    if speaker not in {"Host A", "Host B"}:
        return "Host A" if index % 2 == 0 else "Host B"
    return speaker


def _normalize_turns(raw_turns: object, fallback_turns: list[dict[str, str]]) -> list[dict[str, str]]:
    if not isinstance(raw_turns, list):
        return fallback_turns

    cleaned: list[dict[str, str]] = []
    for index, turn in enumerate(raw_turns):
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        cleaned.append(
            {
                "speaker": _normalize_speaker(turn.get("speaker"), index),
                "text": text,
            }
        )
    return cleaned or fallback_turns


def _fallback_intro(topic: str, title: str) -> list[dict[str, str]]:
    return [
        {
            "speaker": "Host A",
            "text": f"[calm] Welcome back. Today we're slowing down and looking at {topic}.",
        },
        {
            "speaker": "Host B",
            "text": "[curious] Right, because the loud version is easy. The real version usually is not.",
        },
        {
            "speaker": "Host A",
            "text": f"[thoughtful] Exactly. The point is to figure out what {title} really means once the hype drops away.",
        },
        {
            "speaker": "Host B",
            "text": "[serious] So let's get into the parts that feel clear, and the parts that really don't.",
        },
    ]


def _fallback_segment_turns(
    topic: str,
    heading: str,
    main_question: str,
    talking_points: list[str],
    tension_point: str,
    emotional_note: str,
    segment_style: str,
) -> list[dict[str, str]]:
    beat = emotional_note or "thoughtful"
    points = talking_points or [
        f"The real issue in {heading.lower()} is easy to flatten too quickly.",
        f"The tension around {topic} usually sits in the tradeoffs, not the slogans.",
        "The best takeaway is the one that leaves room for uncertainty.",
    ]
    if segment_style == "exploratory":
        return [
            {"speaker": "Host A", "text": f"[calm] Let me start here. {points[0]}"},
            {"speaker": "Host B", "text": "[curious] So what's the part people miss when they hear that the first time?"},
            {"speaker": "Host A", "text": f"[thoughtful] Usually the tradeoff. {points[1]}"},
            {"speaker": "Host B", "text": f"[curious] Right. That's the part people react to before they really sit with it."},
            {"speaker": "Host A", "text": f"[serious] Exactly. {points[2]}"},
        ]
    if segment_style == "debate":
        return [
            {"speaker": "Host B", "text": f"[skeptical] Yeah, but that feels too neat. {tension_point}"},
            {"speaker": "Host A", "text": f"[serious] Fair. The cleaner claim falls apart once you slow it down."},
            {"speaker": "Host B", "text": f"[skeptical] Okay, but doesn't that ignore what's already happening on the ground?"},
            {"speaker": "Host A", "text": f"[thoughtful] Not if you separate the signal from the panic. {points[1]}"},
            {"speaker": "Host B", "text": f"[{beat}] I don't know if people buy that right away."},
            {"speaker": "Host A", "text": f"[calm] Maybe not. But that's usually where the more honest answer starts."},
        ]
    if segment_style == "practical":
        return [
            {"speaker": "Host A", "text": f"[calm] In the real world, this shows up in workflow before it shows up in slogans. {points[0]}"},
            {"speaker": "Host B", "text": "[curious] So what would a real team notice first?"},
            {"speaker": "Host A", "text": f"[thoughtful] It usually shows up in review load, speed, and repeat work. {points[1]}"},
            {"speaker": "Host B", "text": "[skeptical] And if a team doesn't feel that shift, the hype probably outran reality."},
            {"speaker": "Host A", "text": f"[serious] Exactly. The day-to-day change matters more than the slogan. {points[2]}"},
        ]
    if segment_style == "reflective":
        return [
            {"speaker": "Host B", "text": f"[concerned] I keep thinking about the people in the middle of this. That's the part that lands for me."},
            {"speaker": "Host A", "text": f"[thoughtful] It should. {points[0]}"},
            {"speaker": "Host B", "text": f"[concerned] Right, and it's not just abstract pressure. It's identity, confidence, and whether people still feel needed."},
            {"speaker": "Host A", "text": f"[calm] Exactly. Once you bring the human impact in, the conversation changes shape. {points[1]}"},
            {"speaker": "Host B", "text": f"[{beat}] That's the part people remember after the stats fade."},
            {"speaker": "Host A", "text": f"[serious] And that's why the takeaway can't just be technical. {points[2]}"},
        ]
    if segment_style == "forward-looking":
        return [
            {"speaker": "Host A", "text": f"[serious] Looking ahead, I'd split this into a few realistic paths instead of one big prediction."},
            {"speaker": "Host B", "text": "[curious] Then what are you actually watching next?"},
            {"speaker": "Host A", "text": f"[thoughtful] Watch incentives first, then adoption, then whether the quality bar really moves. {points[0]}"},
            {"speaker": "Host B", "text": f"[skeptical] Right, because that's where optimism gets tested by reality."},
            {"speaker": "Host A", "text": f"[calm] Exactly. {points[1]}"},
            {"speaker": "Host B", "text": f"[curious] So we're not at the end of the story. We're at the part where the signals start to matter."},
            {"speaker": "Host A", "text": f"[serious] That's how I'd read it. {points[2]}"},
        ]
    return [
        {"speaker": "Host A", "text": f"[calm] {points[0]}"},
        {"speaker": "Host B", "text": f"[curious] Okay, but what changes once you actually push on it?"},
        {"speaker": "Host A", "text": f"[thoughtful] Usually the tradeoff becomes clearer. {points[1]}"},
        {"speaker": "Host B", "text": f"[{beat}] Right, and that's where people get uneasy."},
        {"speaker": "Host A", "text": f"[serious] Which is exactly why {points[2]}"},
    ]


def _fallback_closing(topic: str) -> list[dict[str, str]]:
    return [
        {
            "speaker": "Host A",
            "text": f"[calm] If there's one thing to carry forward on {topic}, it's that simple narratives usually hide the real tradeoffs.",
        },
        {
            "speaker": "Host B",
            "text": "[thoughtful] Exactly. And the emotionally satisfying answer is not always the careful one.",
        },
        {
            "speaker": "Host A",
            "text": "[serious] So stay curious, stay skeptical, and leave room for uncertainty where uncertainty is honest.",
        },
    ]


def _fallback_sign_off() -> list[dict[str, str]]:
    return [
        {
            "speaker": "Host B",
            "text": "[thoughtful] Thanks for listening. We'll be back with another conversation soon.",
        },
        {
            "speaker": "Host A",
            "text": "[calm] Take care.",
        },
    ]


def build_fallback_script(
    request: PodcastRequest,
    outline: OutlinePlan,
    title: str,
) -> dict[str, Any]:
    segments: list[dict[str, Any]] = []
    for index, segment in enumerate(outline.segments):
        segments.append(
            {
                "heading": segment.heading,
                "main_question": segment.main_question,
                "turns": _fallback_segment_turns(
                    request.topic,
                    segment.heading,
                    segment.main_question,
                    segment.talking_points,
                    segment.tension_point,
                    segment.emotional_note,
                    segment.segment_style or style_for_index(index, len(outline.segments)),
                ),
                "segment_takeaway": segment.talking_points[-1]
                if segment.talking_points
                else f"So the takeaway is simple: stay measured when discussing {request.topic}.",
            }
        )

    return {
        "intro": _fallback_intro(request.topic, title),
        "segments": segments,
        "closing_summary": _fallback_closing(request.topic),
        "final_sign_off": _fallback_sign_off(),
    }


def normalize_script_payload(
    payload: dict[str, Any] | None,
    request: PodcastRequest,
    outline: OutlinePlan,
    title: str,
) -> dict[str, Any]:
    fallback = build_fallback_script(request, outline, title)
    if not isinstance(payload, dict):
        return fallback

    raw_segments = payload.get("segments", [])
    if not isinstance(raw_segments, list):
        raw_segments = []

    normalized_segments: list[dict[str, Any]] = []
    for index, outline_segment in enumerate(outline.segments):
        source = raw_segments[index] if index < len(raw_segments) else {}
        if not isinstance(source, dict):
            source = {}
        default_segment = fallback["segments"][index]
        normalized_segments.append(
            {
                "heading": str(source.get("heading") or outline_segment.heading).strip(),
                "main_question": str(
                    source.get("main_question") or outline_segment.main_question
                ).strip(),
                "talking_points": outline_segment.talking_points,
                "tension_point": outline_segment.tension_point,
                "emotional_note": outline_segment.emotional_note,
                "segment_style": outline_segment.segment_style,
                "turns": _normalize_turns(
                    source.get("turns"),
                    default_segment["turns"],
                ),
                "segment_takeaway": str(
                    source.get("segment_takeaway") or default_segment["segment_takeaway"]
                ).strip(),
            }
        )

    return {
        "intro": _normalize_turns(payload.get("intro"), fallback["intro"]),
        "segments": normalized_segments,
        "closing_summary": _normalize_turns(
            payload.get("closing_summary"),
            fallback["closing_summary"],
        ),
        "final_sign_off": _normalize_turns(
            payload.get("final_sign_off"),
            fallback["final_sign_off"],
        ),
    }


class ScriptGenerator:
    def __init__(self, client: OllamaClient, config: AppConfig) -> None:
        self.client = client
        self.config = config

    def generate(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        outline: OutlinePlan,
        hosts: list,
    ) -> dict[str, Any]:
        target_words = target_word_count_total(request.duration_minutes, self.config.target_wpm)
        min_words, max_words = target_word_count_range(
            request.duration_minutes,
            self.config.min_wpm,
            self.config.max_wpm,
        )

        payload = self.client.generate_json(
            draft_dialogue_prompt(
                request,
                title,
                summary,
                outline,
                hosts,
                target_words,
                min_words,
                max_words,
            )
        )

        return normalize_script_payload(payload, request, outline, title)
