from __future__ import annotations

import argparse
import getpass
import json
import os
import posixpath
import shlex
import sys
import time
import uuid
from pathlib import Path

import paramiko


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Upload local podcast video inputs to an SSH GPU server, run InfiniteTalk "
            "remotely in a temporary directory, download the final MP4 back locally, "
            "and clean up the remote temp data."
        )
    )
    parser.add_argument("--ssh-host", required=True, help="Remote SSH host or IP.")
    parser.add_argument("--ssh-user", required=True, help="Remote SSH username.")
    parser.add_argument("--ssh-port", type=int, default=22, help="Remote SSH port.")
    parser.add_argument(
        "--password-env",
        default="SSH_PASSWORD",
        help="Environment variable to read the SSH password from before prompting.",
    )
    parser.add_argument(
        "--remote-repo",
        required=True,
        help="Absolute path to the InfiniteTalk repo on the remote server.",
    )
    parser.add_argument(
        "--remote-python",
        default="python",
        help="Python executable to use on the remote server.",
    )
    parser.add_argument(
        "--remote-activate",
        default="",
        help=(
            "Optional shell snippet to activate the remote environment before running. "
            "Example: 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate multitalk'"
        ),
    )
    parser.add_argument(
        "--remote-tmp-base",
        default="/tmp/ai_podcast_remote",
        help="Base directory for temporary remote job data.",
    )
    parser.add_argument(
        "--input-json",
        default="outputs/test_short/video/infinitetalk_input.json",
        help="Local InfiniteTalk input JSON template.",
    )
    parser.add_argument(
        "--local-image",
        default="PodCast.png",
        help="Local image path to upload.",
    )
    parser.add_argument(
        "--host-a-audio",
        default="outputs/test_short/audio/host_a_only.wav",
        help="Local aligned HOST_A WAV path.",
    )
    parser.add_argument(
        "--host-b-audio",
        default="outputs/test_short/audio/host_b_only.wav",
        help="Local aligned HOST_B WAV path.",
    )
    parser.add_argument(
        "--output-video",
        default="outputs/test_short/video/final_test_remote.mp4",
        help="Local output path for the downloaded MP4.",
    )
    parser.add_argument(
        "--output-log",
        default="outputs/test_short/logs/remote_infinite_talk.log",
        help="Local output path for the remote run log.",
    )
    parser.add_argument(
        "--save-name",
        default="final_test_remote",
        help="Remote output stem name inside the temp directory.",
    )
    parser.add_argument(
        "--remote-ckpt-dir",
        default="weights/Wan2.1-I2V-14B-480P",
        help="Checkpoint directory path relative to the remote repo.",
    )
    parser.add_argument(
        "--remote-wav2vec-dir",
        default="weights/chinese-wav2vec2-base",
        help="wav2vec directory path relative to the remote repo.",
    )
    parser.add_argument(
        "--remote-infinitetalk-dir",
        default="weights/InfiniteTalk/multi/infinitetalk.safetensors",
        help="InfiniteTalk checkpoint path relative to the remote repo.",
    )
    parser.add_argument(
        "--size",
        default="infinitetalk-480",
        help="Remote InfiniteTalk size preset.",
    )
    parser.add_argument(
        "--sample-steps",
        type=int,
        default=8,
        help="Sampling steps for the remote run.",
    )
    parser.add_argument(
        "--mode",
        choices=("clip", "streaming"),
        default="clip",
        help="InfiniteTalk generation mode.",
    )
    parser.add_argument(
        "--frame-num",
        type=int,
        default=41,
        help="Frame count for clip mode.",
    )
    parser.add_argument(
        "--max-frame-num",
        type=int,
        default=1000,
        help="Max frame count for streaming mode.",
    )
    parser.add_argument(
        "--motion-frame",
        type=int,
        default=9,
        help="InfiniteTalk motion frame parameter.",
    )
    parser.add_argument(
        "--num-persistent-param-in-dit",
        type=int,
        default=0,
        help="Low-VRAM retention limit for DiT.",
    )
    parser.add_argument(
        "--offload-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to offload the model to CPU between passes.",
    )
    parser.add_argument(
        "--t5-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep T5 on CPU for the remote run.",
    )
    parser.add_argument(
        "--quant",
        choices=("fp8", "int8"),
        default=None,
        help="Optional quantization mode.",
    )
    parser.add_argument(
        "--remote-quant-dir",
        default="weights/InfiniteTalk/quant_models/infinitetalk_multi_fp8.safetensors",
        help=(
            "Quantized checkpoint path relative to the remote repo. Ignored when --quant is not set."
        ),
    )
    parser.add_argument(
        "--keep-remote",
        action="store_true",
        help="Keep the remote temp directory for debugging instead of deleting it.",
    )
    return parser


def resolve_local_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def read_password(args: argparse.Namespace) -> str:
    env_name = args.password_env
    if env_name:
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value

    return getpass.getpass(f"SSH password for {args.ssh_user}@{args.ssh_host}: ")


def ensure_local_inputs(project_root: Path, args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    input_json_path = resolve_local_path(project_root, args.input_json)
    image_path = resolve_local_path(project_root, args.local_image)
    host_a_path = resolve_local_path(project_root, args.host_a_audio)
    host_b_path = resolve_local_path(project_root, args.host_b_audio)

    for path in (input_json_path, image_path, host_a_path, host_b_path):
        if not path.exists():
            raise FileNotFoundError(f"Required local input not found: {path}")

    return input_json_path, image_path, host_a_path, host_b_path


def sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_path: str) -> None:
    parts = [part for part in remote_path.split("/") if part]
    current = "/" if remote_path.startswith("/") else ""
    for part in parts:
        current = posixpath.join(current, part) if current else part
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)


def upload_file(sftp: paramiko.SFTPClient, local_path: Path, remote_path: str) -> None:
    remote_dir = posixpath.dirname(remote_path)
    sftp_mkdir_p(sftp, remote_dir)
    sftp.put(str(local_path), remote_path)


def write_remote_json(
    sftp: paramiko.SFTPClient,
    remote_path: str,
    payload: dict,
) -> None:
    remote_dir = posixpath.dirname(remote_path)
    sftp_mkdir_p(sftp, remote_dir)
    with sftp.file(remote_path, "w") as handle:
        handle.write(json.dumps(payload, indent=2, ensure_ascii=False))


def stream_remote_command(
    ssh: paramiko.SSHClient,
    command: str,
    log_path: Path,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"COMMAND:\n{command}\n\n")
        log_handle.flush()

        stdin, stdout, stderr = ssh.exec_command(command, get_pty=True)
        stdin.close()

        for line in iter(stdout.readline, ""):
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
            log_handle.flush()

        exit_status = stdout.channel.recv_exit_status()

        stderr_text = stderr.read().decode("utf-8", errors="replace")
        if stderr_text:
            sys.stderr.write(stderr_text)
            sys.stderr.flush()
            log_handle.write("\n[STDERR]\n")
            log_handle.write(stderr_text)
            log_handle.flush()

        return int(exit_status)


def build_remote_command(
    args: argparse.Namespace,
    remote_input_json: str,
    remote_output_stem: str,
    remote_audio_cache_dir: str,
) -> str:
    repo = shlex.quote(args.remote_repo)
    parts = ["set -euo pipefail"]
    if args.remote_activate.strip():
        parts.append(args.remote_activate.strip())
    parts.append(f"cd {repo}")

    cmd = [
        shlex.quote(args.remote_python),
        "generate_infinitetalk.py",
        "--ckpt_dir",
        shlex.quote(args.remote_ckpt_dir),
        "--wav2vec_dir",
        shlex.quote(args.remote_wav2vec_dir),
        "--infinitetalk_dir",
        shlex.quote(args.remote_infinitetalk_dir),
        "--input_json",
        shlex.quote(remote_input_json),
        "--size",
        shlex.quote(args.size),
        "--sample_steps",
        str(args.sample_steps),
        "--mode",
        shlex.quote(args.mode),
        "--frame_num",
        str(args.frame_num),
        "--max_frame_num",
        str(args.max_frame_num),
        "--motion_frame",
        str(args.motion_frame),
        "--audio_save_dir",
        shlex.quote(remote_audio_cache_dir),
        "--save_file",
        shlex.quote(remote_output_stem),
        "--num_persistent_param_in_dit",
        str(args.num_persistent_param_in_dit),
        "--offload_model",
        "True" if args.offload_model else "False",
    ]

    if args.t5_cpu:
        cmd.append("--t5_cpu")
    if args.quant:
        cmd.extend(["--quant", shlex.quote(args.quant)])
        cmd.extend(["--quant_dir", shlex.quote(args.remote_quant_dir)])

    parts.append(" ".join(cmd))
    return " && ".join(parts)


def cleanup_remote(ssh: paramiko.SSHClient, remote_dir: str) -> None:
    ssh.exec_command(f"rm -rf {shlex.quote(remote_dir)}")


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parent

    input_json_path, image_path, host_a_path, host_b_path = ensure_local_inputs(
        project_root,
        args,
    )
    output_video_path = resolve_local_path(project_root, args.output_video)
    output_log_path = resolve_local_path(project_root, args.output_log)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    output_log_path.parent.mkdir(parents=True, exist_ok=True)

    template_payload = json.loads(input_json_path.read_text(encoding="utf-8"))
    password = read_password(args)

    remote_job_id = f"podcast_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    remote_job_dir = posixpath.join(args.remote_tmp_base.rstrip("/"), remote_job_id)
    remote_input_json = posixpath.join(remote_job_dir, "infinitetalk_input.json")
    remote_image = posixpath.join(remote_job_dir, image_path.name)
    remote_host_a = posixpath.join(remote_job_dir, host_a_path.name)
    remote_host_b = posixpath.join(remote_job_dir, host_b_path.name)
    remote_audio_cache_dir = posixpath.join(remote_job_dir, "audio_cache")
    remote_output_stem = posixpath.join(remote_job_dir, args.save_name)
    remote_output_video = f"{remote_output_stem}.mp4"

    remote_input_payload = {
        "prompt": template_payload.get("prompt", ""),
        "cond_video": remote_image,
        "audio_type": template_payload.get("audio_type", "para"),
        "cond_audio": {
            "person1": remote_host_a,
            "person2": remote_host_b,
        },
    }

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        print("Connecting to remote server...", flush=True)
        ssh.connect(
            hostname=args.ssh_host,
            port=args.ssh_port,
            username=args.ssh_user,
            password=password,
            look_for_keys=False,
            allow_agent=False,
            timeout=30,
        )

        sftp = ssh.open_sftp()
        try:
            print("Uploading image and audio inputs...", flush=True)
            sftp_mkdir_p(sftp, remote_job_dir)
            upload_file(sftp, image_path, remote_image)
            upload_file(sftp, host_a_path, remote_host_a)
            upload_file(sftp, host_b_path, remote_host_b)
            write_remote_json(sftp, remote_input_json, remote_input_payload)
        finally:
            sftp.close()

        command = build_remote_command(
            args=args,
            remote_input_json=remote_input_json,
            remote_output_stem=remote_output_stem,
            remote_audio_cache_dir=remote_audio_cache_dir,
        )

        print("Running InfiniteTalk on the remote GPU server...", flush=True)
        exit_code = stream_remote_command(ssh, command, output_log_path)

        if exit_code != 0:
            print(
                f"Remote InfiniteTalk failed with exit code {exit_code}. "
                f"See {output_log_path}",
                flush=True,
            )
            return exit_code

        print("Downloading final video back to the local machine...", flush=True)
        sftp = ssh.open_sftp()
        try:
            sftp.get(remote_output_video, str(output_video_path))
        finally:
            sftp.close()

        print(f"Local video: {output_video_path}", flush=True)
        print(f"Local log: {output_log_path}", flush=True)
        return 0
    finally:
        try:
            if not args.keep_remote:
                print("Cleaning up remote temp data...", flush=True)
                cleanup_remote(ssh, remote_job_dir)
        except Exception:
            pass
        try:
            ssh.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
