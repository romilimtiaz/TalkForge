#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INFINITE_ROOT="$PROJECT_ROOT/InfiniteTalk-main"
CONDA_SH="${HOME}/anaconda3/etc/profile.d/conda.sh"
CONDA_EXE="${HOME}/anaconda3/condabin/conda"
CACHE_ROOT="$PROJECT_ROOT/.runtime_cache"

XTTS_ENV="xtts_v2_py310"
INFINITE_ENV="infinitetalk_py310"
ORCH_ENV="podcast_orchestrator_py310"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "Missing conda init script: $CONDA_SH" >&2
  exit 1
fi

source "$CONDA_SH"

mkdir -p "$CACHE_ROOT/pip" "$CACHE_ROOT/huggingface" "$CACHE_ROOT/xdg" "$CACHE_ROOT/tts"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export HF_HOME="$CACHE_ROOT/huggingface"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/huggingface/hub"
export TRANSFORMERS_CACHE="$CACHE_ROOT/huggingface/transformers"
export TTS_HOME="$CACHE_ROOT/tts"

ensure_channels() {
  local channels
  channels="$("$CONDA_EXE" config --show channels)"
  grep -q "conda-forge" <<<"$channels" || "$CONDA_EXE" config --add channels conda-forge
  grep -q "defaults" <<<"$channels" || "$CONDA_EXE" config --add channels defaults
  "$CONDA_EXE" config --set channel_priority flexible >/dev/null
}

write_cuda_hooks() {
  local env_name="$1"
  local env_prefix="${HOME}/anaconda3/envs/${env_name}"
  mkdir -p "${env_prefix}/etc/conda/activate.d" "${env_prefix}/etc/conda/deactivate.d"
  cat >"${env_prefix}/etc/conda/activate.d/zz_cuda_paths.sh" <<'EOF'
export _OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/nvjitlink/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cusparse/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cublas/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONNOUSERSITE=1
EOF
  cat >"${env_prefix}/etc/conda/deactivate.d/zz_cuda_paths.sh" <<'EOF'
export LD_LIBRARY_PATH="${_OLD_LD_LIBRARY_PATH:-}"
unset _OLD_LD_LIBRARY_PATH
unset PYTHONNOUSERSITE
EOF
}

ensure_conda_env() {
  local env_name="$1"
  if ! "$CONDA_EXE" env list | awk '{print $1}' | grep -qx "$env_name"; then
    "$CONDA_EXE" create -n "$env_name" python=3.10 -y
  fi
  write_cuda_hooks "$env_name"
}

install_ollama() {
  if ! command -v ollama >/dev/null 2>&1; then
    curl -fsSL https://ollama.com/install.sh | sudo sh
  fi
  sudo systemctl enable --now ollama
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "Ollama API did not come up on 127.0.0.1:11434" >&2
    exit 1
  fi
  ollama pull qwen2.5:7b || ollama pull llama3.1:8b
}

install_xtts_env() {
  ensure_conda_env "$XTTS_ENV"
  "$CONDA_EXE" run -n "$XTTS_ENV" python -m pip install --upgrade pip setuptools wheel
  "$CONDA_EXE" run -n "$XTTS_ENV" python -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
  "$CONDA_EXE" run -n "$XTTS_ENV" python -m pip install coqui-tts soundfile scipy pyloudnorm "transformers>=4.57,<5" "tokenizers<0.23"
}

install_infinitetalk_env() {
  ensure_conda_env "$INFINITE_ENV"
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install --upgrade pip setuptools wheel
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install -U xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install 'misaki[en]' ninja psutil packaging wheel
  if ! "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install flash_attn==2.7.4.post1 --no-build-isolation; then
    echo "WARNING: flash_attn install failed in ${INFINITE_ENV}" >&2
  fi
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install -r "$INFINITE_ROOT/requirements.txt"
  "$CONDA_EXE" run -n "$INFINITE_ENV" python -m pip install "diffusers==0.35.2" "xfuser==0.4.1" "transformers==4.49.0" "tokenizers==0.21.4"
  "$CONDA_EXE" install -n "$INFINITE_ENV" -y -c conda-forge librosa ffmpeg
}

install_orchestrator_env() {
  ensure_conda_env "$ORCH_ENV"
}

ensure_channels
install_ollama
install_orchestrator_env
install_xtts_env
install_infinitetalk_env

echo "Setup complete."
echo "Ollama model check:"
ollama list | sed -n '1,10p'
echo "Conda envs:"
"$CONDA_EXE" env list
