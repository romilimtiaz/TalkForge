from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

from config import AppConfig, load_app_config
from generators.ollama_client import OllamaClientError
from generators.pipeline import PodcastPipeline
from utils.models import PodcastRequest
from utils.output_writer import save_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a two-host AI podcast script with Ollama.",
    )
    parser.add_argument("--topic", required=True, help="Primary podcast topic.")
    parser.add_argument(
        "--angle",
        default="",
        help="Optional subtopic or angle for the episode.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Target duration in minutes.",
    )
    parser.add_argument(
        "--tone",
        default="serious, human, thoughtful",
        help="Tone guidance for the script.",
    )
    parser.add_argument(
        "--segments",
        type=int,
        choices=range(4, 7),
        default=5,
        help="Number of discussion segments (4 to 6).",
    )
    parser.add_argument(
        "--mode",
        choices=("questions", "outline", "full"),
        default="full",
        help="Generation mode.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the Ollama model configured in settings.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Override the Ollama API host, for example http://127.0.0.1:11434.",
    )
    parser.add_argument(
        "--settings",
        default="settings.json",
        help="Optional JSON settings file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated files.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override the Ollama request timeout in seconds.",
    )
    parser.add_argument(
        "--podcast-realism-mode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Prioritize spoken rhythm, host contrast, and XTTS-friendly dialogue.",
    )
    return parser


def build_request(args: argparse.Namespace, config: AppConfig) -> PodcastRequest:
    if args.duration <= 0:
        raise ValueError("--duration must be greater than 0.")

    return PodcastRequest(
        topic=args.topic.strip(),
        angle=args.angle.strip(),
        duration_minutes=args.duration,
        tone=args.tone.strip(),
        segments=args.segments,
        mode=args.mode,
        output_dir=args.output_dir,
        podcast_realism_mode=(
            config.podcast_realism_mode
            if args.podcast_realism_mode is None
            else args.podcast_realism_mode
        ),
    )


def build_config(args: argparse.Namespace) -> AppConfig:
    settings_path = Path(args.settings) if args.settings else None
    overrides = {
        "model": args.model,
        "ollama_host": args.host,
        "timeout_seconds": args.timeout,
        "podcast_realism_mode": args.podcast_realism_mode,
    }
    return load_app_config(settings_path=settings_path, overrides=overrides)


class CliProgress:
    def __init__(self) -> None:
        self.started_at = perf_counter()
        self.last_event: tuple[int, str] | None = None

    def __call__(self, percent: int, message: str) -> None:
        percent = max(0, min(100, percent))
        event = (percent, message)
        if event == self.last_event:
            return
        self.last_event = event

        elapsed_seconds = int(perf_counter() - self.started_at)
        minutes, seconds = divmod(elapsed_seconds, 60)
        print(f"[{percent:>3}%] {minutes:02d}:{seconds:02d} {message}", flush=True)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    progress = CliProgress()

    try:
        config = build_config(args)
        request = build_request(args, config)
        progress(1, "Starting podcast generation...")
        pipeline = PodcastPipeline(config, progress_callback=progress)
        project = pipeline.run(request)
        progress(98, "Saving output files...")
        saved_paths = save_outputs(project, Path(request.output_dir))
        progress(100, "Done.")
    except (ValueError, OSError, OllamaClientError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Mode: {project.mode}")
    print(f"Title: {project.title}")
    print(f"Estimated duration: {project.estimated_duration:.1f} minutes")
    print(f"Model: {config.model}")
    for label, file_path in saved_paths.items():
        print(f"{label}: {file_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
