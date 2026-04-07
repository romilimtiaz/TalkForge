from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_app_config
from generators.ollama_client import OllamaClient, OllamaClientError


STRICT_SYSTEM_PROMPT = (
    "You write short English podcast dialogue as valid JSON only. "
    "Do not use markdown. Do not add commentary. Return one JSON object only."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a strict JSON two-host podcast script through a local Ollama API.",
    )
    parser.add_argument("--topic", required=True, help="Podcast topic.")
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Target spoken duration in seconds. Keep between 20 and 40.",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:7b",
        help="Preferred Ollama model.",
    )
    parser.add_argument(
        "--fallback-model",
        default="llama3.1:8b",
        help="Fallback Ollama model if the preferred one is unavailable.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Optional Ollama API host override.",
    )
    parser.add_argument(
        "--settings",
        default="settings.json",
        help="Optional project settings file.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Ollama timeout in seconds.",
    )
    parser.add_argument(
        "--output",
        default="outputs/test_short/script.json",
        help="Path to save the strict JSON script.",
    )
    return parser


def build_prompt(topic: str, duration: int) -> str:
    return f"""
Create a short English podcast script as strict JSON.

Topic: {topic}
Target duration: {duration} seconds

Rules:
- 20 to 40 seconds when spoken aloud.
- Return 4 to 6 turns.
- Turn order must alternate Host A and Host B, starting with Host A.
- Total word count across all turns should be between 36 and 90 words.
- Each turn should usually be 8 to 18 words.
- Natural back-and-forth between two hosts.
- Host A is male.
- Host B is female.
- English only.
- No markdown.
- No stage directions.
- No narration.
- No bullets.
- No explanations outside JSON.
- Each turn should sound conversational and speakable.
- Keep turns short enough for voice cloning.

Return exactly this JSON shape:
{{
  "title": "short episode title",
  "hosts": [
    {{"name": "Host A", "gender": "male"}},
    {{"name": "Host B", "gender": "female"}}
  ],
  "turns": [
    {{"speaker": "Host A", "text": "spoken line"}},
    {{"speaker": "Host B", "text": "spoken line"}}
  ]
}}
""".strip()


def normalize_speaker(raw: Any) -> str | None:
    value = str(raw or "").strip().lower().replace("_", " ")
    mapping = {
        "host a": "Host A",
        "hosta": "Host A",
        "a": "Host A",
        "host b": "Host B",
        "hostb": "Host B",
        "b": "Host B",
    }
    return mapping.get(value)


def sanitize_text(raw: Any) -> str:
    text = " ".join(str(raw or "").split()).strip().strip("\"'")
    if not text:
        raise ValueError("A turn text was empty.")
    return text


def normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    turns_raw = payload.get("turns")
    if not isinstance(turns_raw, list):
        turns_raw = payload.get("lines")
    if not isinstance(turns_raw, list):
        raise ValueError("Response did not contain a turns list.")

    normalized_turns: list[dict[str, str]] = []
    previous_speaker: str | None = None
    for item in turns_raw:
        if not isinstance(item, dict):
            continue
        speaker = normalize_speaker(item.get("speaker"))
        text = sanitize_text(item.get("text"))
        if speaker is None:
            speaker = "Host A" if previous_speaker != "Host A" else "Host B"
        if speaker == previous_speaker:
            speaker = "Host B" if speaker == "Host A" else "Host A"
        normalized_turns.append({"speaker": speaker, "text": text})
        previous_speaker = speaker

    if len(normalized_turns) < 4:
        raise ValueError("Response did not contain enough valid turns.")

    normalized_turns = normalized_turns[:6]

    expected_order = ["Host A", "Host B", "Host A", "Host B", "Host A", "Host B"]
    for index, expected_speaker in enumerate(expected_order):
        if index >= len(normalized_turns):
            break
        normalized_turns[index]["speaker"] = expected_speaker

    word_count = sum(len(turn["text"].split()) for turn in normalized_turns)
    if word_count < 28:
        raise ValueError("Response was too short for the requested 20 to 40 second clip.")
    if word_count > 110:
        raise ValueError("Response was too long for the requested 20 to 40 second clip.")

    return {
        "title": sanitize_text(payload.get("title") or f"{normalized_turns[0]['text'][:48]}"),
        "hosts": [
            {"name": "Host A", "gender": "male"},
            {"name": "Host B", "gender": "female"},
        ],
        "turns": normalized_turns,
    }


def build_fallback_script(topic: str) -> dict[str, Any]:
    topic_text = sanitize_text(topic)
    turns = [
        {"speaker": "Host A", "text": f"Today we're asking whether {topic_text.lower()} is really changing the job."},
        {"speaker": "Host B", "text": "It is changing the workflow, but strong engineering judgment still matters every day."},
        {"speaker": "Host A", "text": "So the routine work gets faster, while problem framing and tradeoffs become more valuable."},
        {"speaker": "Host B", "text": "Exactly, and the engineers who learn the tools usually become more productive, not obsolete."},
        {"speaker": "Host A", "text": "That means the safe bet is learning faster, writing clearly, and checking results carefully."},
        {"speaker": "Host B", "text": "Right, the role keeps evolving, but good engineers are still the ones making the real decisions."},
    ]
    return {
        "title": f"{topic_text[:60]}",
        "hosts": [
            {"name": "Host A", "gender": "male"},
            {"name": "Host B", "gender": "female"},
        ],
        "turns": turns,
    }


def main() -> int:
    args = build_parser().parse_args()
    settings_path = PROJECT_ROOT / args.settings
    config = load_app_config(
        settings_path=settings_path if settings_path.exists() else None,
        overrides={
            "ollama_host": args.host,
            "model": args.model,
            "timeout_seconds": args.timeout,
            "ollama_options": {
                "temperature": 0.55,
                "top_p": 0.9,
                "num_predict": 900,
            },
        },
    )
    client = OllamaClient(config)
    prompt = build_prompt(args.topic, args.duration)

    errors: list[str] = []
    result: dict[str, Any] | None = None
    model_used: str | None = None
    max_attempts = max(3, int(config.max_validation_attempts))
    for model_name in [args.model, args.fallback_model]:
        if not model_name:
            continue
        previous_error = ""
        for attempt in range(1, max_attempts + 1):
            attempt_prompt = prompt
            if previous_error:
                attempt_prompt = (
                    f"{prompt}\n\n"
                    f"Previous attempt failed validation: {previous_error}\n"
                    "Retry and fix the JSON so it matches the schema and duration target exactly."
                )
            try:
                payload = client.generate_json(
                    attempt_prompt,
                    system_prompt=STRICT_SYSTEM_PROMPT,
                    model=model_name,
                    options={
                        "temperature": 0.2,
                        "top_p": 0.8,
                        "num_predict": 700,
                    },
                )
                result = normalize_payload(payload)
                model_used = model_name
                break
            except (OllamaClientError, ValueError) as exc:
                previous_error = str(exc)
                errors.append(f"{model_name} attempt {attempt}: {exc}")
        if result is not None:
            break

    if result is None:
        result = build_fallback_script(args.topic)
        model_used = "deterministic-fallback"

    output_path = (PROJECT_ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved podcast JSON: {output_path}")
    if model_used:
        print(f"Model used: {model_used}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
