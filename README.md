# TalkForge

Local-first two-host podcast generation with:

- Ollama for script generation
- XTTS v2 for dual-speaker English audio
- InfiniteTalk for talking-head video rendering

## Demo

[![Watch the 30-second demo](Thumbnail.png)](https://youtu.be/DbCek5RxZm8)

30-second sample generated with Ollama, XTTS v2, and InfiniteTalk.

The current project is organized around isolated runtimes so script generation, TTS, and video rendering do not fight over one mixed Python environment.

## What This Repo Contains

- prompt and script-generation code
- XTTS audio helpers
- InfiniteTalk wrapper scripts and local patches needed for the current pipeline
- project assets such as `PodCast.png`
- a curated `results/` folder for small demo outputs

## What This Repo Does Not Contain

The repository is prepared for GitHub upload without local-only heavy artifacts. These are ignored on purpose:

- conda or venv environments
- model weights and checkpoints
- Hugging Face caches
- XTTS downloads
- temporary logs
- generated audio caches
- local `outputs/` runs

Model weights must be downloaded separately after clone.

## Current Pipeline

1. Generate a short strict JSON script with Ollama.
2. Generate Host A and Host B audio with XTTS v2.
3. Build an InfiniteTalk input JSON from `PodCast.png` and the two host audio tracks.
4. Render either a short clip or a longer streaming video with InfiniteTalk.

## Repository Layout

```text
ai_podcast_script_maker/
  config.py
  main.py
  run_short_audio.py
  run_short_test.py
  run_remote_video.py
  settings.example.json
  PodCast.png
  Thumbnail.png
  generators/
  prompts/
  tools/
  utils/
  InfiniteTalk-main/
  results/
  README.md
  requirements.txt
```

Important helper scripts:

- `tools/generate_podcast_json.py`
- `tools/synthesize_xtts_hosts.py`
- `tools/xtts_smoke_test.py`
- `run_short_audio.py`
- `run_short_test.py`

## Recommended Runtime Split

The clean setup used for this project is:

- `ollama` as a system service
- `xtts_v2_py310` for XTTS only
- `infinitetalk_py310` for InfiniteTalk only
- `podcast_orchestrator_py310` for lightweight subprocess orchestration

## Required External Assets

You need local or remote access to:

- Ollama with a script model such as `qwen2.5:7b` or `llama3.1:8b`
- XTTS model `tts_models/multilingual/multi-dataset/xtts_v2`
- InfiniteTalk weights under `InfiniteTalk-main/weights/`

Those weights are intentionally not committed to GitHub.

## Typical Usage

### 1. Generate Script Only

```bash
python tools/generate_podcast_json.py \
  --topic "Will AI replace software engineers?" \
  --duration 30 \
  --model qwen2.5:7b \
  --fallback-model llama3.1:8b \
  --output outputs/test_short/script.json
```

### 2. Generate Audio Only

```bash
python run_short_audio.py \
  --topic "Will AI replace software engineers?" \
  --duration 30 \
  --agree-coqui-cpml \
  --xtts-device cpu \
  --host-a-speaker "Andrew Chipper" \
  --host-b-speaker "Sofia Hellen"
```

### 3. Generate Script + Audio + Video

```bash
python run_short_test.py \
  --topic "Will AI replace software engineers?" \
  --duration 30 \
  --agree-coqui-cpml \
  --xtts-device cpu \
  --host-a-speaker "Andrew Chipper" \
  --host-b-speaker "Sofia Hellen" \
  --render-mode streaming \
  --max-frame-num 750 \
  --offload-model false
```

## Built-in XTTS Speakers

The current default voices are:

- Host A: `Andrew Chipper`
- Host B: `Sofia Hellen`

You can swap them with other XTTS built-in speaker names without using reference WAV cloning.

## Results

Put the final curated demo video in:

- `results/final_test_male_female_30s.mp4`

This keeps GitHub clean:

- `results/` is for small hand-picked demo artifacts
- `outputs/` is ignored and stays local

If the MP4 is too large for normal GitHub storage, do not commit it directly. Use a GitHub Release asset instead.

## GitHub Upload Notes

Before pushing:

1. copy the final demo MP4 into `results/`
2. make sure `outputs/` is still ignored
3. do not commit `InfiniteTalk-main/weights/`
4. do not commit `settings.json`
5. do not commit local caches or environments

## Minimal Local Dependencies

The root `requirements.txt` is intentionally small because heavy runtime stacks live in dedicated environments.

## Notes

- The current video pipeline can be correct but slow without `flash_attn`.
- Voice changes affect audio only. If `PodCast.png` visually looks wrong, you need a different input image, not a different XTTS speaker.
- This repository includes local InfiniteTalk code adjustments that were required to make the current setup run on the target Linux server.
