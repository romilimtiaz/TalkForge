from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from TTS.api import TTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test XTTS v2 with either a built-in speaker or a reference wav.")
    parser.add_argument(
        "--model",
        default="tts_models/multilingual/multi-dataset/xtts_v2",
        help="XTTS model name.",
    )
    parser.add_argument(
        "--speaker",
        default="Andrew Chipper",
        help="Built-in XTTS speaker name. Takes priority over --speaker-wav.",
    )
    parser.add_argument(
        "--speaker-wav",
        default=None,
        help="Optional reference wav for speaker cloning.",
    )
    parser.add_argument(
        "--text",
        default="This is a short XTTS smoke test from the clean isolated environment.",
        help="Sample text to synthesize.",
    )
    parser.add_argument(
        "--output",
        default="outputs/test_short/audio/xtts_smoke.wav",
        help="Output wav path.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Preferred XTTS device.",
    )
    return parser


def resolve_device(choice: str) -> str:
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


def synthesize(device: str, model_name: str, text: str, speaker: str | None, speaker_wav: Path | None, output_path: Path) -> None:
    tts = TTS(model_name=model_name)
    tts = tts.to(device)
    try:
        kwargs = {"speaker": speaker} if speaker else {"speaker_wav": str(speaker_wav)}
        tts.tts_to_file(
            text=text,
            language="en",
            file_path=str(output_path),
            **kwargs,
        )
    finally:
        del tts
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    args = build_parser().parse_args()
    output_path = (PROJECT_ROOT / args.output).resolve()
    speaker_wav = (PROJECT_ROOT / args.speaker_wav).resolve() if args.speaker_wav else None
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if speaker_wav is not None and not speaker_wav.exists():
        raise SystemExit(f"Speaker wav not found: {speaker_wav}")
    if not ((args.speaker or "").strip() or speaker_wav is not None):
        raise SystemExit("Set either --speaker or --speaker-wav.")

    device = resolve_device(args.device)
    try:
        synthesize(device, args.model, args.text, (args.speaker or "").strip() or None, speaker_wav, output_path)
    except RuntimeError as exc:
        if device == "cuda":
            print(f"XTTS CUDA failed, retrying on CPU: {exc}", file=sys.stderr)
            synthesize("cpu", args.model, args.text, (args.speaker or "").strip() or None, speaker_wav, output_path)
        else:
            raise

    print(f"XTTS smoke wav: {output_path}")
    return 0


if __name__ == "__main__":
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        raise SystemExit("Set COQUI_TOS_AGREED=1 before downloading XTTS v2.")
    raise SystemExit(main())
