# Flash-TTS

Ultra-small, fast, streaming text-to-speech built for CPU and edge devices.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

## Highlights (v0.3)

- **~0.95 MB** (~800K params) — runs locally on CPU or in the browser
- **125x+ realtime** on CPU with **~5 ms TTFA** streaming latency (lookahead phonemes)
- **8 built-in English voices** (US + UK)
- **Weight-tied Transformer predictor** + **ConvNeXt source-filter vocoder**
- **ONNX + PyTorch** inference with auto-download from Hugging Face Hub

Flash-TTS is based on [Chotu-TTS](https://github.com/KingNish24/chotu-tts) by KingNish (Apache-2.0) and adds a Vietnamese
voice, speaking controls, loudspeaker tuning and an engine for Apple silicon. The English voices are the original
[Chotu-TTS v0.3 weights](https://huggingface.co/KingNish/Chotu-TTS-v0.3).

## Contents

- [Highlights](#highlights-v03)
- [Performance](#performance)
- [Install](#install)
- [CLI Quickstart](#cli-quickstart)
- [CLI Options](#cli-options)
- [Python API](#python-api)
- [Examples](#examples)
- [Voices (v0.3)](#voices-v03)
- [Data, Training & Scripts](#data-training--scripts)
- [Project Layout](#project-layout)
- [Development](#development)
- [Credits](#credits)
- [Citation](#citation)
- [License](#license)

## Performance

| File | Size | RTF (CPU) | Real-time speed | Notes |
| --- | ---: | ---: | ---: | --- |
| `chotu_tts_v0_3_int8_all.onnx` | **0.973 MB** | `0.0104` | **~96x RT** | Flagship sub-1 MB INT8 all-quantized build |
| `chotu_tts_v0_3_int8_mm.onnx` | **1.282 MB** | `0.0080` | **125x RT** | Fastest MatMul INT8 build |
| `chotu_tts_v0_3_fp32.onnx` | **3.223 MB** | `0.0111` | **~90x RT** | Full FP32 reference build |

| Mean UTMOS | MCD | Mel80 L1 | F0 RMSE | F0 Corr | Dynamic Range |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **4.348** (`4.000-4.469`) | **3.28 dB** | **0.444** | **19.24 Hz** | **0.938** | **74.31 dB** |

## Install

Flash-TTS is not on PyPI, so install it from this folder:

```bash
pip install -e ".[onnx]"    # ONNX backend (recommended for CPU/edge)
pip install -e ".[torch]"   # PyTorch backend
```

On Linux, live playback also needs the PortAudio system library, which `pip` does not install:

```bash
sudo apt install libportaudio2  # Debian/Ubuntu
```

Without it, `import sounddevice` fails with `PortAudio library not found`, and `flash-tts stream` waits for the full audio before playing it through a system player such as `aplay`.

The C++ engine (`native/ctts_engine.cpp`, from the original project) runs the web page and is not built by default elsewhere. A model exported with `scripts/export_ctts.py --smooth-joins` sounds the same in it as in ONNX; without that flag the Vietnamese voice buzzes more. `--speed`, `--pitch`, `--pitch-range` and `--speaker` still need ONNX in Python.

To build the web page: `scripts/build_engine_web.sh` (needs Emscripten; it makes two engine files, and the page takes the faster one where the browser has relaxed SIMD), then `scripts/export_ctts.py --ckpt MODEL.pt --vocab vocab.json --out-dir DIR --voices NAME --smooth-joins`, then `scripts/build_web.sh DIR`. To also offer a fast 4-bit model, shrink the voice with `training/shrink.py … --int4`, fit the two parts together with `training/quant4.py training/train_vocoder.py …`, export that checkpoint with `--int4` to its own folder and pass it as well: `scripts/build_web.sh DIR DIR4`. Two more folders add an English voice (`--voices en_clone`) in the same two sizes: `scripts/build_web.sh DIR DIR4 EN8 EN4`. Run `scripts/build_uccharan_web.sh` and `scripts/build_en_lexicon.py` first for a much smaller phonemizer and English word lists. The page is in `out/web`. Each build gets its own folder name, and the page moves to a newer release by itself, so nobody has to clear the browser cache.

## CLI Quickstart

```bash
# List available voices and model variants
flash-tts voices
flash-tts models

# Synthesize to a WAV file (default voice: af_bella, default ONNX: int8_mm)
flash-tts synth "Hello world" --backend onnx --out hello.wav

# Stream audio directly to your speakers (omit --out)
flash-tts stream "Hello world" --backend onnx

# Choose a quantized model and voice
flash-tts synth "Hello world" --backend onnx --onnx-model int8_all --voice af_heart --out heart.wav

# PyTorch backend
flash-tts synth "Hello world" --backend pt --out hello_pt.wav
```

### CLI Options

```text
flash-tts synth  "text" [--voice af_bella] [--model-version v0.3] [--backend auto|onnx|pt]
                        [--onnx-model fp32|int8_mm|int8_all] [--out out.wav]
                        [--device auto|cpu|cuda|mps] [--threads N] [--log quiet|default|verbose]
                        [--model your.onnx --vocab vocab.json --voice-file voice.bin]
                        [--speed 0.5..2] [--pitch semitones] [--pitch-range 0..2] [--speaker small|noisy]
flash-tts stream "text" [same options]
flash-tts voices
flash-tts models
```

- If `--out` is omitted, audio plays directly through the system audio backend.
- `--log default` prints end-of-run stats (TTFA, total time, duration, RTF, speed); `--log verbose` logs per chunk.

### Speaking controls and small loudspeakers

`--speed`, `--pitch` and `--pitch-range` need a model exported with `training/export_onnx.py --smooth-joins --controls` (add `--pitch-center HZ`, the voice's
usual pitch, for a single voice);
the released English models do not have them. `--speaker` works with every ONNX model. `small` is for a small
loudspeaker such as a robot's, `noisy` for one that must be understood over noise. The same options are keyword
arguments of `OnnxBackend.synthesize` and `stream` (`speed`, `pitch`, `pitch_range`, `speaker`).

```bash
flash-tts synth "Xin chào, tôi là Flash." --model flash.onnx --vocab vocab.json --voice vn_clone --voice-file vn_clone.bin \
    --speed 0.9 --pitch 2 --speaker noisy --out hello.wav
```

## Python API

All backends return **24 kHz mono float32** waveforms in `[-1, 1]`. The `voice` name selects the G2P accent (`bf_*` / `bm_*` are British); the timbre comes from the voice vector at `voice_path`.

### ONNX (batch)

```python
import wave
import numpy as np
from flash_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(
    model_path=get_onnx_model_path("int8_mm"),  # fp32 | int8_mm | int8_all
    vocab_path=get_vocab_path(),
)
voice_path = get_voice_path("af_heart")

# Full waveform (float32 mono in [-1, 1], 24 kHz)
audio = tts.synthesize("Hello from Flash TTS!", voice="af_heart", voice_path=voice_path)

# Save as 16-bit PCM WAV (stdlib only)
pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open("hello.wav", "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(tts.sample_rate)
    wf.writeframes(pcm.tobytes())
```

### ONNX (streaming)

Chunks are yielded as they are generated, which is where the low TTFA comes from. `sounddevice` is included in the `[onnx]` extra:

```python
import sounddevice as sd
from flash_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
voice_path = get_voice_path("af_heart")

with sd.OutputStream(samplerate=tts.sample_rate, channels=1, dtype="float32") as out:
    for chunk in tts.stream("Streaming works out of the box.", voice="af_heart", voice_path=voice_path):
        out.write(chunk.reshape(-1, 1))
```

### PyTorch

```python
from flash_tts import TorchBackend, get_pt_model_path

tts = TorchBackend(model_path=str(get_pt_model_path()), device="cpu")
audio = tts.synthesize("Hello from PyTorch!", voice="af_bella")
```

### Voice blending

All 8 voice vectors share the same 224-dim space, so they can be interpolated:

```python
from flash_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
from flash_tts.cli.voices import blend_voices

tts = OnnxBackend(model_path=get_onnx_model_path("int8_mm"), vocab_path=get_vocab_path())
blended = blend_voices(
    [get_voice_path("af_heart"), get_voice_path("am_michael")],
    weights=[0.5, 0.5],
)
blended.tofile("blend.bin")

# `voice` only selects the G2P accent; the timbre comes from blend.bin.
audio = tts.synthesize("A blended voice.", voice="af_heart", voice_path="blend.bin")
```

Token-level duplex (LLM tokens in, audio chunks out) needs the raw ONNX graph; see the [HF model card](https://huggingface.co/KingNish/Chotu-TTS-v0.3) for that snippet and [`examples/llm_duplex.py`](examples/llm_duplex.py) for a sentence-level pattern.

## Examples

| Example | What it shows |
| --- | --- |
| [`examples/quickstart.py`](examples/quickstart.py) | Synthesize one sentence to a WAV file |
| [`examples/streaming.py`](examples/streaming.py) | Stream chunks to the speakers (WAV fallback) |
| [`examples/blend_voices.py`](examples/blend_voices.py) | Blend two voices and synthesize |
| [`examples/llm_duplex.py`](examples/llm_duplex.py) | Sentence-level LLM-to-audio streaming |
| [`examples/train_from_scratch.ipynb`](examples/train_from_scratch.ipynb) | Train v0.3 from scratch (Colab GPU or local CPU) |

## Voices (v0.3)

| Voice | Accent | Style | UTMOS |
| --- | --- | --- | ---: |
| `af_bella` | US | Female (default) | 4.406 |
| `af_heart` | US | Female | 4.469 |
| `af_nicole` | US | Female | 4.000 |
| `am_adam` | US | Male | 4.375 |
| `am_fenrir` | US | Male | 4.469 |
| `am_michael` | US | Male | 4.438 |
| `bf_emma` | UK | Female | 4.312 |
| `bm_lewis` | UK | Male | 4.312 |

## Data, Training & Scripts

The `flash-tts` wheel ships **inference only**. Data prep, training, and helper scripts live in this repo:

- **[`data/README.md`](data/README.md)** — Kokoro-TTS dataset generation, alignment, 80 Hz feature extraction, and manifest pipeline.
- **[`training/README.md`](training/README.md)** — 3-stage training recipe (duration → decoder → end-to-end with MPD/MRD + optional WSS/UTMOS), held-out eval, streaming ONNX export, and [`scripts/`](training/README.md#helper-scripts) wrappers.
- **[`examples/README.md`](examples/README.md)** — Runnable inference scripts plus the end-to-end Google Colab GPU notebook and local CPU walkthrough.

### Native engine for Apple silicon

[`native/`](native/) holds an experimental engine in C for one voice, built on Apple's Accelerate. On an M1 Pro it makes
speech about 650x faster than real time on one core and 3,500x on ten. A local page shows the speed live:

```bash
PYTHONPATH=. python native/export_weights.py CKPT.pt   # once per model; needs its vocab.json (--vocab)
PYTHONPATH=. python native/serve.py                    # then open http://127.0.0.1:8080
```

## Project Layout

```text
src/flash_tts/  # pip package (`flash_tts`):
  __init__.py   # public API (OnnxBackend, TorchBackend, get_*_path)
  cli/          # CLI entrypoint (`flash_tts.cli:main`), hub downloads, audio, textnorm, voices
  inference/    # Backend interface + ONNX and PyTorch runtimes (batch + streaming)
  models/       # Shared v0.3 model definitions (predictor + ConvNeXt source-filter vocoder)
data/           # Dataset generation, alignment, feature extraction (repo only)
training/       # 3-stage training, discriminators, perceptual losses, eval, ONNX export (repo only)
scripts/        # Convenience shell runners + checkpoint audio sampler (repo only)
examples/       # Runnable inference examples + Colab training notebook (repo only)
tests/          # Unit and integration tests
```

## Development

```bash
uv venv .venv
uv pip install -e ".[dev,onnx]"
```

Run tests:

```bash
uv run pytest -q
```

Tests marked `integration` download assets from Hugging Face Hub and run the ONNX model.

## Credits

- [Chotu-TTS](https://github.com/KingNish24/chotu-tts) by KingNish (Apache-2.0): the model design, the English weights and most of this code. This version is modified.
- [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) — synthetic audio for the Vietnamese voice.
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) and [Chatterbox](https://github.com/resemble-ai/chatterbox) (MIT) — synthetic audio for the English voice on the web page; part of its text is from [SODA](https://huggingface.co/datasets/allenai/soda) (CC-BY-4.0).
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) — synthetic audio and alignment source for the v0.3 dataset.

## Citation

Please cite the original model:

```bibtex
@misc{chotu-tts,
  title        = {Chotu-TTS: Small, Fast, Streaming Text-to-Speech},
  author       = {KingNish},
  year         = {2026},
  howpublished = {\url{https://github.com/KingNish24/chotu-tts}},
  note         = {Model weights: \url{https://huggingface.co/KingNish/Chotu-TTS-v0.3}},
  license      = {Apache-2.0}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
