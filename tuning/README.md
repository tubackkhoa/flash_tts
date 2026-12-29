# Self-improving voice tuning

Follows [Harness²](https://github.com/google-research/harness2) (Google Research, Apache-2.0): propose changes, probe
them, combine what worked, and carry the lessons into the next run. Harness² improves the *agent's instructions*, never
model weights; here the agent uses them to run short fine-tunes of the current Vietnamese checkpoint.

**Use it from Claude Code:** `/harness2 make the voice cleaner`. The method is in `.claude/skills/harness2/SKILL.md`
and what it has learned is in `lessons.md` beside it.

| File | Role |
|---|---|
| `tune` / `experiments.py` | The only training command: settings within limits, one at a time, a fixed budget. Never touches `out/keep` |
| `measure.py` | Speaks 30 unseen lines and measures them; says what each measure can and cannot tell |
| `final.py` | One comparison on 75 other lines, kept out of tuning |
| `adapter.py`, `run.py`, `base/` | Optional: the same job run unattended by Google's own code (`python -m tuning.run`) |

The network and export are fixed, so size, streaming and speed cannot change.

## Setup (Apple silicon)

```bash
git clone https://github.com/google-research/harness2.git ../harness2   # only for the unattended run
uv venv --python 3.12 .local/harness-venv
uv pip install --python .local/harness-venv/bin/python torch torchaudio mlx-whisper soundfile soxr uccharan \
  huggingface_hub onnx onnxruntime pytest ruff -e ../harness2
mkdir -p .local/dnsmos && curl -fL -o .local/dnsmos/sig_bak_ovr.onnx \
  https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
.local/harness-venv/bin/python -m tuning.run check
```

It also needs the local data in `out/vi/` and a checkpoint; set `FLASH_TUNE_CKPT` and `FLASH_TUNE_MANIFEST` to use others.

## The unattended run

`python -m tuning.run tune --goals clean` costs 4 agent sessions and 3 or more improver sessions per goal on the local
Claude login. Unlike upstream it does not use Vertex AI or switch off permission checks: the agent can edit only its own
folder and run only `tune`, and edits that contain code are refused.
