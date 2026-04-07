from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a short podcast JSON script, XTTS audio, and an InfiniteTalk clip using isolated envs.",
    )
    parser.add_argument("--topic", required=True, help="Podcast topic.")
    parser.add_argument("--duration", type=int, default=30, help="Target spoken duration in seconds.")
    parser.add_argument("--image", default="PodCast.png", help="Input image for InfiniteTalk.")
    parser.add_argument("--model", default="qwen2.5:7b", help="Preferred local Ollama model.")
    parser.add_argument("--fallback-model", default="llama3.1:8b", help="Fallback Ollama model.")
    parser.add_argument("--host", default=None, help="Optional Ollama API host override.")
    parser.add_argument("--settings", default="settings.json", help="Optional project settings file.")
    parser.add_argument("--output-dir", default="outputs/test_short", help="Base output directory.")
    parser.add_argument("--xtts-env", default="xtts_v2_py310", help="Conda env for XTTS.")
    parser.add_argument("--infinitetalk-env", default="infinitetalk_py310", help="Conda env for InfiniteTalk.")
    parser.add_argument("--xtts-model", default="tts_models/multilingual/multi-dataset/xtts_v2", help="XTTS model name.")
    parser.add_argument("--xtts-device", choices=("auto", "cpu", "cuda"), default="auto", help="Preferred XTTS device.")
    parser.add_argument("--host-a-speaker", default="Andrew Chipper", help="Built-in XTTS speaker name for Host A.")
    parser.add_argument("--host-b-speaker", default="Sofia Hellen", help="Built-in XTTS speaker name for Host B.")
    parser.add_argument("--host-a-ref", default=None, help="Optional reference wav for Host A. Used only if no built-in speaker is set.")
    parser.add_argument("--host-b-ref", default=None, help="Optional reference wav for Host B. Used only if no built-in speaker is set.")
    parser.add_argument("--infinite-root", default="InfiniteTalk-main", help="InfiniteTalk checkout path.")
    parser.add_argument("--size", default="infinitetalk-480", help="InfiniteTalk size preset.")
    parser.add_argument("--sample-steps", type=int, default=8, help="InfiniteTalk sampling steps.")
    parser.add_argument("--motion-frame", type=int, default=9, help="InfiniteTalk motion frame length.")
    parser.add_argument("--render-mode", choices=("clip", "streaming"), default="clip", help="InfiniteTalk render mode.")
    parser.add_argument("--frame-num", type=int, default=41, help="Frame count for clip mode.")
    parser.add_argument("--max-frame-num", type=int, default=750, help="Maximum frame count for streaming mode.")
    parser.add_argument(
        "--offload-model",
        choices=("auto", "true", "false"),
        default="false",
        help="InfiniteTalk model offload mode. Use false on the 24 GB 3090 for faster clip renders.",
    )
    parser.add_argument("--agree-coqui-cpml", action="store_true", help="Set COQUI_TOS_AGREED=1 for XTTS downloads.")
    parser.add_argument("--skip-video", action="store_true", help="Stop after XTTS audio.")
    return parser


def log_phase(message: str) -> None:
    print(message, flush=True)


def render_command(command: list[str]) -> str:
    return shlex.join(command)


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


def read_turns(script_path: Path) -> list[dict[str, str]]:
    payload = json.loads(script_path.read_text(encoding="utf-8"))
    turns = payload.get("turns")
    if not isinstance(turns, list) or not turns:
        raise SystemExit(f"Script JSON does not contain turns: {script_path}")
    normalized: list[dict[str, str]] = []
    for item in turns:
        if not isinstance(item, dict):
            continue
        speaker = str(item.get("speaker") or "").strip()
        text = " ".join(str(item.get("text") or "").split()).strip()
        if speaker and text:
            normalized.append({"speaker": speaker, "text": text})
    if not normalized:
        raise SystemExit(f"No valid turns found in script JSON: {script_path}")
    return normalized


def write_script_text(script_json: Path, output_path: Path) -> None:
    turns = read_turns(script_json)
    payload = json.loads(script_json.read_text(encoding="utf-8"))
    lines = [f"Title: {payload.get('title', 'Podcast Test')}", ""]
    for item in turns:
        lines.append(f"{item['speaker']}: {item['text']}")
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_infinite_prompt(topic: str) -> str:
    return (
        "A male podcast host and a female podcast host sit together in a podcast studio, "
        "speaking naturally with realistic lip sync, subtle conversational facial motion, "
        f"and steady framing while discussing {topic}."
    )


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parent
    output_dir = (project_root / args.output_dir).resolve()
    logs_dir = output_dir / "logs"
    audio_dir = output_dir / "audio"
    video_dir = output_dir / "video"
    logs_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    image_path = (project_root / args.image).resolve()
    host_a_ref = (project_root / args.host_a_ref).resolve() if args.host_a_ref else None
    host_b_ref = (project_root / args.host_b_ref).resolve() if args.host_b_ref else None
    infinite_root = (project_root / args.infinite_root).resolve()
    conda_exe = detect_conda_exe()

    for path in (image_path, infinite_root):
        if not path.exists():
            raise SystemExit(f"Missing required path: {path}")
    for path in (host_a_ref, host_b_ref):
        if path is not None and not path.exists():
            raise SystemExit(f"Missing required path: {path}")
    if not (args.host_a_speaker or host_a_ref):
        raise SystemExit("Host A requires either --host-a-speaker or --host-a-ref.")
    if not (args.host_b_speaker or host_b_ref):
        raise SystemExit("Host B requires either --host-b-speaker or --host-b-ref.")

    base_env = os.environ.copy()
    base_env.setdefault("PYTHONUNBUFFERED", "1")
    base_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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

    script_json = (output_dir / "script.json").resolve()
    script_text = (output_dir / "script.txt").resolve()
    xtts_log = (logs_dir / "xtts.log").resolve()
    infinite_log = (logs_dir / "infinite_talk.log").resolve()
    input_json = (video_dir / "infinitetalk_input.json").resolve()
    save_file = (video_dir / "final_test").resolve()
    ckpt_dir = (infinite_root / "weights" / "Wan2.1-I2V-14B-480P").resolve()
    wav2vec_dir = (infinite_root / "weights" / "chinese-wav2vec2-base").resolve()
    infinitetalk_dir = (infinite_root / "weights" / "InfiniteTalk" / "multi" / "infinitetalk.safetensors").resolve()
    quant_dir = (infinite_root / "weights" / "InfiniteTalk" / "quant_models" / "infinitetalk_multi_fp8.safetensors").resolve()

    log_phase("[1/4] Generating strict JSON script via Ollama...")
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
    print("OLLAMA COMMAND:", render_command(ollama_command), flush=True)
    run_and_stream(
        ollama_command,
        cwd=project_root,
        env=base_env,
        log_path=(logs_dir / "ollama.log").resolve(),
        label="Ollama script generation",
    )
    write_script_text(script_json, script_text)

    log_phase("[2/4] Synthesizing XTTS host audio...")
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
    print("XTTS COMMAND:", render_command(xtts_command), flush=True)
    run_and_stream(
        xtts_command,
        cwd=project_root,
        env=base_env,
        log_path=xtts_log,
        label="XTTS synthesis",
    )

    host_a_audio = (audio_dir / "host_a_only.wav").resolve()
    host_b_audio = (audio_dir / "host_b_only.wav").resolve()
    for path in (host_a_audio, host_b_audio):
        if not path.exists():
            raise SystemExit(f"XTTS did not produce expected file: {path}")

    input_payload = {
        "prompt": build_infinite_prompt(args.topic),
        "cond_video": str(image_path),
        "audio_type": "para",
        "cond_audio": {
            "person1": str(host_a_audio),
            "person2": str(host_b_audio),
        },
    }
    input_json.write_text(json.dumps(input_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.skip_video:
        print(f"Prepared InfiniteTalk input JSON: {input_json}")
        return 0

    log_phase(f"[3/4] Running InfiniteTalk {args.render_mode}-mode render...")
    infinite_command = conda_run_command(
        conda_exe,
        args.infinitetalk_env,
        (infinite_root / "generate_infinitetalk.py").resolve(),
        [
            "--ckpt_dir",
            str(ckpt_dir),
            "--wav2vec_dir",
            str(wav2vec_dir),
            "--infinitetalk_dir",
            str(infinitetalk_dir),
            "--input_json",
            str(input_json),
            "--size",
            args.size,
            "--sample_steps",
            str(args.sample_steps),
            "--mode",
            args.render_mode,
            "--motion_frame",
            str(args.motion_frame),
            "--audio_save_dir",
            str((video_dir / "audio_cache").resolve()),
            "--save_file",
            str(save_file),
            "--quant",
            "fp8",
            "--quant_dir",
            str(quant_dir),
            "--num_persistent_param_in_dit",
            "0",
            "--t5_cpu",
        ],
    )
    if args.render_mode == "clip":
        infinite_command.extend(["--frame_num", str(args.frame_num)])
    else:
        infinite_command.extend(["--max_frame_num", str(args.max_frame_num)])
    if args.offload_model != "auto":
        infinite_command.extend(["--offload_model", "True" if args.offload_model == "true" else "False"])
    print("INFINITETALK COMMAND:", render_command(infinite_command), flush=True)
    run_and_stream(
        infinite_command,
        cwd=project_root,
        env=base_env,
        log_path=infinite_log,
        label="InfiniteTalk render",
    )

    final_video = save_file.with_suffix(".mp4")
    if not final_video.exists():
        raise SystemExit(f"InfiniteTalk completed without output video: {final_video}")

    log_phase("[4/4] Complete.")
    print(f"Script JSON: {script_json}")
    print(f"Audio directory: {audio_dir}")
    print(f"InfiniteTalk input JSON: {input_json}")
    print(f"Final video: {final_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
