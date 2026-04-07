from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a short podcast JSON script and cleaner XTTS host audio without running InfiniteTalk.",
    )
    parser.add_argument("--topic", required=True, help="Podcast topic.")
    parser.add_argument("--duration", type=int, default=30, help="Target spoken duration in seconds.")
    parser.add_argument("--model", default="qwen2.5:7b", help="Preferred local Ollama model.")
    parser.add_argument("--fallback-model", default="llama3.1:8b", help="Fallback Ollama model.")
    parser.add_argument("--host", default=None, help="Optional Ollama API host override.")
    parser.add_argument("--settings", default="settings.json", help="Optional project settings file.")
    parser.add_argument("--output-dir", default="outputs/test_short", help="Base output directory.")
    parser.add_argument("--xtts-env", default="xtts_v2_py310", help="Conda env for XTTS.")
    parser.add_argument("--xtts-model", default="tts_models/multilingual/multi-dataset/xtts_v2", help="XTTS model name.")
    parser.add_argument("--xtts-device", choices=("auto", "cpu", "cuda"), default="cpu", help="Preferred XTTS device.")
    parser.add_argument(
        "--host-a-speaker",
        default="Andrew Chipper",
        help="Built-in XTTS speaker name for Host A.",
    )
    parser.add_argument(
        "--host-b-speaker",
        default="Sofia Hellen",
        help="Built-in XTTS speaker name for Host B.",
    )
    parser.add_argument(
        "--host-a-ref",
        default=None,
        help="Optional reference wav for Host A. Used only if no built-in speaker is set.",
    )
    parser.add_argument(
        "--host-b-ref",
        default=None,
        help="Optional reference wav for Host B. Used only if no built-in speaker is set.",
    )
    parser.add_argument("--max-chunk-words", type=int, default=14, help="Max words per XTTS chunk.")
    parser.add_argument("--chunk-pause-sec", type=float, default=0.06, help="Pause inserted between XTTS chunks.")
    parser.add_argument("--agree-coqui-cpml", action="store_true", help="Set COQUI_TOS_AGREED=1 for XTTS downloads.")
    return parser


def detect_conda_exe() -> str:
    candidate = os.environ.get("CONDA_EXE")
    if candidate:
        return candidate
    resolved = shutil.which("conda")
    if resolved:
        return resolved
    default = Path.home() / "anaconda3" / "condabin" / "conda"
    if default.exists():
        return str(default)
    raise SystemExit("Could not find the conda executable. Activate a conda-enabled shell first.")


def render_command(command: list[str]) -> str:
    return shlex.join(command)


def conda_run_command(conda_exe: str, env_name: str, script_path: Path, extra_args: list[str]) -> list[str]:
    return [
        conda_exe,
        "run",
        "--no-capture-output",
        "-n",
        env_name,
        "python",
        str(script_path),
        *extra_args,
    ]


def run_and_stream(command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path, label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("COMMAND:\n")
        handle.write(render_command(command) + "\n\n")
        handle.flush()

        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            handle.write(line)
        exit_code = process.wait()

    if exit_code != 0:
        raise SystemExit(f"{label} failed. See log: {log_path}")


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parent
    output_dir = (project_root / args.output_dir).resolve()
    logs_dir = output_dir / "logs"
    audio_dir = output_dir / "audio"
    logs_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    script_json = (output_dir / "script.json").resolve()
    conda_exe = detect_conda_exe()
    host_a_ref = (project_root / args.host_a_ref).resolve() if args.host_a_ref else None
    host_b_ref = (project_root / args.host_b_ref).resolve() if args.host_b_ref else None
    for path in (host_a_ref, host_b_ref):
        if path is not None and not path.exists():
            raise SystemExit(f"Missing required reference audio: {path}")
    if not (args.host_a_speaker or host_a_ref):
        raise SystemExit("Host A requires either --host-a-speaker or --host-a-ref.")
    if not (args.host_b_speaker or host_b_ref):
        raise SystemExit("Host B requires either --host-b-speaker or --host-b-ref.")

    base_env = os.environ.copy()
    base_env.setdefault("PYTHONUNBUFFERED", "1")
    cache_root = (project_root / ".runtime_cache").resolve()
    (cache_root / "pip").mkdir(parents=True, exist_ok=True)
    (cache_root / "huggingface").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    (cache_root / "tts").mkdir(parents=True, exist_ok=True)
    base_env.setdefault("PIP_CACHE_DIR", str((cache_root / "pip").resolve()))
    base_env.setdefault("XDG_CACHE_HOME", str((cache_root / "xdg").resolve()))
    base_env.setdefault("HF_HOME", str((cache_root / "huggingface").resolve()))
    base_env.setdefault("HUGGINGFACE_HUB_CACHE", str((cache_root / "huggingface" / "hub").resolve()))
    base_env.setdefault("TRANSFORMERS_CACHE", str((cache_root / "huggingface" / "transformers").resolve()))
    base_env.setdefault("TTS_HOME", str((cache_root / "tts").resolve()))
    if args.agree_coqui_cpml:
        base_env["COQUI_TOS_AGREED"] = "1"

    ollama_command = [
        sys.executable,
        str((project_root / "tools" / "generate_podcast_json.py").resolve()),
        "--topic",
        args.topic,
        "--duration",
        str(args.duration),
        "--model",
        args.model,
        "--fallback-model",
        args.fallback_model,
        "--output",
        str(script_json),
        "--settings",
        args.settings,
    ]
    if args.host:
        ollama_command.extend(["--host", args.host])

    print("[1/2] Generating strict JSON script via Ollama...", flush=True)
    print("OLLAMA COMMAND:", render_command(ollama_command), flush=True)
    run_and_stream(
        ollama_command,
        cwd=project_root,
        env=base_env,
        log_path=(logs_dir / "ollama_audio.log").resolve(),
        label="Ollama script generation",
    )

    xtts_command = conda_run_command(
        conda_exe,
        args.xtts_env,
        (project_root / "tools" / "synthesize_xtts_hosts.py").resolve(),
        [
            "--script-json",
            str(script_json),
            "--output-dir",
            str(audio_dir),
            "--model",
            args.xtts_model,
            "--device",
            args.xtts_device,
            "--max-chunk-words",
            str(args.max_chunk_words),
            "--chunk-pause-sec",
            str(args.chunk_pause_sec),
        ],
    )
    if args.host_a_speaker:
        xtts_command.extend(["--host-a-speaker", args.host_a_speaker])
    if args.host_b_speaker:
        xtts_command.extend(["--host-b-speaker", args.host_b_speaker])
    if host_a_ref is not None:
        xtts_command.extend(["--host-a-ref", str(host_a_ref)])
    if host_b_ref is not None:
        xtts_command.extend(["--host-b-ref", str(host_b_ref)])

    print("[2/2] Synthesizing cleaner XTTS host audio...", flush=True)
    print("XTTS COMMAND:", render_command(xtts_command), flush=True)
    run_and_stream(
        xtts_command,
        cwd=project_root,
        env=base_env,
        log_path=(logs_dir / "xtts_audio.log").resolve(),
        label="XTTS synthesis",
    )

    print(f"Script JSON: {script_json}")
    print(f"Host A track: {audio_dir / 'host_a_only.wav'}")
    print(f"Host B track: {audio_dir / 'host_b_only.wav'}")
    print(f"Combined track: {audio_dir / 'final_combined.wav'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
