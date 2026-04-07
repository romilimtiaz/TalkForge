from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class AppConfig:
    ollama_host: str = "http://127.0.0.1:11434"
    model: str = "llama3"
    timeout_seconds: int = 240
    target_wpm: int = 135
    min_wpm: int = 125
    max_wpm: int = 145
    podcast_realism_mode: bool = True
    max_validation_attempts: int = 2
    quality_target_score: float = 7.5
    max_turn_words: int = 42
    max_turn_sentences: int = 3
    ollama_options: dict[str, Any] = field(
        default_factory=lambda: {
            "temperature": 0.95,
            "top_p": 0.94,
            "num_predict": 4096,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Settings file must contain a JSON object: {path}")
    return data


def _apply_values(config: AppConfig, values: dict[str, Any]) -> AppConfig:
    for field_name in (
        "ollama_host",
        "model",
        "timeout_seconds",
        "target_wpm",
        "min_wpm",
        "max_wpm",
        "podcast_realism_mode",
        "max_validation_attempts",
        "quality_target_score",
        "max_turn_words",
        "max_turn_sentences",
    ):
        value = values.get(field_name)
        if value is not None:
            setattr(config, field_name, value)

    options = values.get("ollama_options")
    if isinstance(options, dict):
        merged = dict(config.ollama_options)
        merged.update(options)
        config.ollama_options = merged
    return config


def load_app_config(
    settings_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    config = AppConfig()

    if settings_path and settings_path.exists():
        config = _apply_values(config, _load_json(settings_path))

    if overrides:
        filtered = {key: value for key, value in overrides.items() if value is not None}
        config = _apply_values(config, filtered)

    if config.min_wpm <= 0 or config.max_wpm <= 0 or config.target_wpm <= 0:
        raise ValueError("WPM settings must be positive integers.")
    if config.min_wpm > config.max_wpm:
        raise ValueError("min_wpm cannot be greater than max_wpm.")
    if config.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than 0.")
    if config.max_validation_attempts < 0:
        raise ValueError("max_validation_attempts cannot be negative.")
    if config.quality_target_score <= 0:
        raise ValueError("quality_target_score must be greater than 0.")
    if config.max_turn_words <= 0 or config.max_turn_sentences <= 0:
        raise ValueError("Turn limits must be greater than 0.")

    return config
