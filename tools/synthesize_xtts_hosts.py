from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from scipy.signal import resample_poly
from TTS.api import TTS


DEFAULT_GAP_SEC = 0.18
DEFAULT_CHUNK_PAUSE_SEC = 0.06
DEFAULT_SR = 24000
TARGET_LUFS = -18.0
PEAK_LIMIT = 10 ** (-1.0 / 20.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize two-host XTTS tracks from strict podcast JSON.")
    parser.add_argument("--script-json", default="outputs/test_short/script.json", help="Strict podcast JSON file.")
    parser.add_argument("--output-dir", default="outputs/test_short/audio", help="Audio output directory.")
    parser.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2", help="XTTS model name.")
    parser.add_argument("--host-a-speaker", default="Andrew Chipper", help="Built-in XTTS speaker name for Host A.")
    parser.add_argument("--host-b-speaker", default="Sofia Hellen", help="Built-in XTTS speaker name for Host B.")
    parser.add_argument("--host-a-ref", default=None, help="Optional reference wav for Host A. Used only if no built-in speaker is set.")
    parser.add_argument("--host-b-ref", default=None, help="Optional reference wav for Host B. Used only if no built-in speaker is set.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Preferred XTTS device.")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SR, help="Target output sample rate.")
    parser.add_argument("--target-lufs", type=float, default=TARGET_LUFS, help="Target integrated loudness.")
    parser.add_argument("--gap-sec", type=float, default=DEFAULT_GAP_SEC, help="Silence inserted between turns.")
    parser.add_argument("--max-chunk-words", type=int, default=14, help="Max words per XTTS chunk to reduce mumbling.")
    parser.add_argument("--chunk-pause-sec", type=float, default=DEFAULT_CHUNK_PAUSE_SEC, help="Pause inserted between chunks inside one line.")
    return parser


def resolve_device(choice: str) -> str:
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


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


def normalize_spoken_text(raw: Any) -> str:
    text = " ".join(str(raw or "").split()).strip()
    replacements = {
        "“": '"',
        "”": '"',
        "’": "'",
        "–": "-",
        "—": "-",
        "&": " and ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\s*-\s*", ", ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[^\s])", r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip(" \"'")
    return text


def split_text_for_tts(text: str, max_chunk_words: int) -> list[str]:
    parts = [segment.strip() for segment in re.split(r"(?<=[.!?;:])\s+|,\s+", text) if segment.strip()]
    if not parts:
        return [text]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for part in parts:
        part_words = len(part.split())
        if current and current_words + part_words > max_chunk_words:
            chunks.append(" ".join(current).strip())
            current = [part]
            current_words = part_words
        else:
            current.append(part)
            current_words += part_words

    if current:
        chunks.append(" ".join(current).strip())

    normalized = [chunk for chunk in chunks if chunk]
    return normalized or [text]


def load_script(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    turns = data.get("turns")
    if not isinstance(turns, list) or not turns:
        raise SystemExit(f"Script JSON does not contain turns: {path}")

    normalized: list[dict[str, str]] = []
    for item in turns:
        if not isinstance(item, dict):
            continue
        speaker = normalize_speaker(item.get("speaker"))
        text = normalize_spoken_text(item.get("text"))
        if speaker and text:
            normalized.append({"speaker": speaker, "text": text})

    if not normalized:
        raise SystemExit(f"No valid turns found in script JSON: {path}")
    return normalized


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), int(sample_rate)


def resample_audio(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return audio.astype(np.float32)
    divisor = math.gcd(source_sr, target_sr)
    up = target_sr // divisor
    down = source_sr // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def normalize_clip(audio: np.ndarray, sample_rate: int, target_lufs: float) -> np.ndarray:
    if not np.any(audio):
        return audio.astype(np.float32)

    working = audio.astype(np.float32)
    meter = pyln.Meter(sample_rate)
    try:
        loudness = meter.integrated_loudness(working)
        if np.isfinite(loudness):
            working = pyln.normalize.loudness(working, loudness, target_lufs).astype(np.float32)
    except Exception:
        pass

    peak = float(np.max(np.abs(working)))
    if peak > PEAK_LIMIT and peak > 0.0:
        working = working * (PEAK_LIMIT / peak)
    return working.astype(np.float32)


def should_retry_on_cpu(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    markers = (
        "cudnn_status_not_initialized",
        "cuda out of memory",
        "cuda error",
        "no cuda gpus are available",
        "cublas",
        "cusparse",
    )
    return any(marker in message for marker in markers)


def resolve_optional_path(raw: str | None) -> Path | None:
    if not raw:
        return None
    return (PROJECT_ROOT / raw).resolve()


def get_available_speakers(tts: TTS) -> list[str]:
    speakers = getattr(tts, "speakers", None)
    if isinstance(speakers, (list, tuple)):
        return [str(item) for item in speakers]

    speaker_manager = getattr(getattr(getattr(tts, "synthesizer", None), "tts_model", None), "speaker_manager", None)
    mapping = getattr(speaker_manager, "name_to_id", None)
    if isinstance(mapping, dict):
        return [str(item) for item in mapping.keys()]
    return []


def validate_voice_choice(tts: TTS, speaker: str | None, reference: Path | None, label: str) -> None:
    if speaker:
        available = get_available_speakers(tts)
        if available and speaker not in available:
            preview = ", ".join(available[:10])
            raise SystemExit(f"{label} speaker '{speaker}' was not found in XTTS built-in speakers. Sample choices: {preview}")
        return
    if reference is None:
        raise SystemExit(f"{label} requires either a built-in speaker name or a reference wav.")
    if not reference.exists():
        raise SystemExit(f"Missing required reference audio: {reference}")


def build_voice_kwargs(*, speaker: str | None, reference: Path | None) -> dict[str, str]:
    if speaker:
        return {"speaker": speaker}
    if reference is not None:
        return {"speaker_wav": str(reference)}
    raise SystemExit("XTTS voice selection requires either a built-in speaker name or a reference wav.")


def render_turn_audio(
    *,
    tts: TTS,
    text: str,
    speaker: str | None,
    reference: Path | None,
    output_path: Path,
    sample_rate: int,
    target_lufs: float,
    max_chunk_words: int,
    chunk_pause_sec: float,
) -> np.ndarray:
    segment_dir = output_path.parent / "_segments"
    segment_dir.mkdir(parents=True, exist_ok=True)
    chunk_pause = np.zeros(int(sample_rate * chunk_pause_sec), dtype=np.float32)
    chunk_clips: list[np.ndarray] = []
    chunks = split_text_for_tts(text, max_chunk_words)

    for chunk_index, chunk_text in enumerate(chunks, start=1):
        chunk_path = segment_dir / f"{output_path.stem}_chunk_{chunk_index:02d}.wav"
        voice_kwargs = build_voice_kwargs(speaker=speaker, reference=reference)
        tts.tts_to_file(
            text=chunk_text,
            language="en",
            file_path=str(chunk_path),
            **voice_kwargs,
        )
        clip, current_rate = read_audio(chunk_path)
        clip = resample_audio(clip, current_rate, sample_rate)
        clip = normalize_clip(clip, sample_rate, target_lufs)
        chunk_clips.append(clip)
        if chunk_index != len(chunks):
            chunk_clips.append(chunk_pause)

    combined = np.concatenate(chunk_clips) if chunk_clips else np.zeros(1, dtype=np.float32)
    sf.write(output_path, combined, sample_rate)
    return combined.astype(np.float32)


def synthesize_once(
    turns: list[dict[str, str]],
    output_dir: Path,
    model_name: str,
    host_a_speaker: str | None,
    host_b_speaker: str | None,
    host_a_ref: Path | None,
    host_b_ref: Path | None,
    device: str,
    sample_rate: int,
    target_lufs: float,
    gap_sec: float,
    max_chunk_words: int,
    chunk_pause_sec: float,
) -> None:
    tts = TTS(model_name=model_name)
    tts = tts.to(device)
    try:
        validate_voice_choice(tts, host_a_speaker, host_a_ref, "Host A")
        validate_voice_choice(tts, host_b_speaker, host_b_ref, "Host B")
        gap = np.zeros(int(sample_rate * gap_sec), dtype=np.float32)
        host_a_parts: list[np.ndarray] = []
        host_b_parts: list[np.ndarray] = []
        combined_parts: list[np.ndarray] = []
        timeline: list[dict[str, Any]] = []
        cursor = 0.0

        for index, turn in enumerate(turns, start=1):
            speaker = turn["speaker"]
            text = turn["text"]
            suffix = "host_a" if speaker == "Host A" else "host_b"
            voice_speaker = host_a_speaker if speaker == "Host A" else host_b_speaker
            reference = host_a_ref if speaker == "Host A" else host_b_ref
            wav_path = output_dir / f"{index:03d}_{suffix}.wav"
            clip = render_turn_audio(
                tts=tts,
                text=text,
                speaker=voice_speaker,
                reference=reference,
                output_path=wav_path,
                sample_rate=sample_rate,
                target_lufs=target_lufs,
                max_chunk_words=max_chunk_words,
                chunk_pause_sec=chunk_pause_sec,
            )

            if speaker == "Host A":
                host_a_parts.append(clip)
                host_b_parts.append(np.zeros_like(clip))
            else:
                host_a_parts.append(np.zeros_like(clip))
                host_b_parts.append(clip)
            combined_parts.append(clip)

            duration_sec = len(clip) / sample_rate
            timeline.append(
                {
                    "index": index,
                    "speaker": speaker,
                    "text": text,
                    "wav_path": str(wav_path),
                    "start_sec": round(cursor, 3),
                    "end_sec": round(cursor + duration_sec, 3),
                    "duration_sec": round(duration_sec, 3),
                }
            )
            cursor += duration_sec
            if index != len(turns):
                host_a_parts.append(gap)
                host_b_parts.append(gap)
                combined_parts.append(gap)
                cursor += gap_sec

        host_a_track = np.concatenate(host_a_parts) if host_a_parts else np.zeros(1, dtype=np.float32)
        host_b_track = np.concatenate(host_b_parts) if host_b_parts else np.zeros(1, dtype=np.float32)
        combined_track = np.clip(host_a_track + host_b_track, -1.0, 1.0).astype(np.float32)

        sf.write(output_dir / "host_a_only.wav", host_a_track, sample_rate)
        sf.write(output_dir / "host_b_only.wav", host_b_track, sample_rate)
        sf.write(output_dir / "final_combined.wav", combined_track, sample_rate)
        (output_dir / "timeline.json").write_text(json.dumps(timeline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        del tts
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> int:
    args = build_parser().parse_args()
    if os.environ.get("COQUI_TOS_AGREED") != "1":
        raise SystemExit("Set COQUI_TOS_AGREED=1 before downloading XTTS v2.")

    script_json = (PROJECT_ROOT / args.script_json).resolve()
    output_dir = (PROJECT_ROOT / args.output_dir).resolve()
    host_a_ref = resolve_optional_path(args.host_a_ref)
    host_b_ref = resolve_optional_path(args.host_b_ref)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not script_json.exists():
        raise SystemExit(f"Missing required file: {script_json}")

    for candidate in (host_a_ref, host_b_ref):
        if candidate is not None and not candidate.exists():
            raise SystemExit(f"Missing required file: {candidate}")

    turns = load_script(script_json)
    device = resolve_device(args.device)
    try:
        synthesize_once(
            turns=turns,
            output_dir=output_dir,
            model_name=args.model,
            host_a_speaker=(args.host_a_speaker or "").strip() or None,
            host_b_speaker=(args.host_b_speaker or "").strip() or None,
            host_a_ref=host_a_ref,
            host_b_ref=host_b_ref,
            device=device,
            sample_rate=args.sample_rate,
            target_lufs=args.target_lufs,
            gap_sec=args.gap_sec,
            max_chunk_words=args.max_chunk_words,
            chunk_pause_sec=args.chunk_pause_sec,
        )
    except RuntimeError as exc:
        if device == "cuda" and should_retry_on_cpu(exc):
            print(f"XTTS CUDA failed, retrying on CPU: {exc}", file=sys.stderr)
            synthesize_once(
                turns=turns,
                output_dir=output_dir,
                model_name=args.model,
                host_a_speaker=(args.host_a_speaker or "").strip() or None,
                host_b_speaker=(args.host_b_speaker or "").strip() or None,
                host_a_ref=host_a_ref,
                host_b_ref=host_b_ref,
                device="cpu",
                sample_rate=args.sample_rate,
                target_lufs=args.target_lufs,
                gap_sec=args.gap_sec,
                max_chunk_words=args.max_chunk_words,
                chunk_pause_sec=args.chunk_pause_sec,
            )
        else:
            raise

    print(f"XTTS audio directory: {output_dir}")
    print(f"Host A track: {output_dir / 'host_a_only.wav'}")
    print(f"Host B track: {output_dir / 'host_b_only.wav'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
