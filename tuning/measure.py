"""Speak unseen lines with a checkpoint and measure them.

The 300 lines of out/vi/test were never trained on. The tuning agent sees results
for the DEV part only; FINAL is kept for the last check, so a lucky pick on DEV
does not count as progress.

  naturalness  UTMOS (1-5, higher is better). Unreliable once it is also a training loss.
  char_err     Whisper character error rate (lower is better).
  likeness     WeSpeaker cosine to the teacher's audio of the same line (higher is better).
  quality      DNSMOS overall (1-5, higher is better). Never a training loss, so it checks UTMOS.
  buzz         80 Hz ripple above 3 kHz (lower is better, the teacher is near 1.5). It separates
               the recordings we called buzzy (4 to 6) from the repaired ones (1 to 2).
  ripple       The same below 3 kHz. The teacher is near 1, the model higher; not checked by ear.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SR = 24000
TEST = ROOT / "out/vi/test"
VOCAB = ROOT / "out/vi/vocab.json"
DNSMOS = ROOT / ".local/dnsmos/sig_bak_ovr.onnx"
KEYS = ("naturalness", "quality", "char_err", "likeness", "buzz", "ripple")
SPLITS = {"dev": range(0, 150, 5), "final": range(150, 300, 2)}  # 30 and 75 lines


def lines(split: str) -> list[dict]:
    rows = [json.loads(x) for x in (TEST / "text.jsonl").read_text(encoding="utf-8").splitlines()]
    return [rows[i] for i in SPLITS[split]]


def frame_ripple(wav: np.ndarray, lo: float, hi: float, sr: int = SR) -> float:
    """How far an 80 Hz line (the model's frame rate) stands out of the loudness curve of one band."""
    spec, freq = np.fft.rfft(wav), np.fft.rfftfreq(len(wav), 1 / sr)
    env = np.abs(np.fft.irfft(spec * ((freq >= lo) & (freq < hi)), len(wav)))
    line = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
    at = np.fft.rfftfreq(len(env), 1 / sr)
    return float(line[abs(at - 80) < 0.6].max() / np.median(line[(at > 65) & (at < 95)]))


def cleanliness(session, wav: np.ndarray, sr: int) -> float:
    """DNSMOS overall quality of a 9 s window; short lines are repeated to fill it."""
    import soxr

    x = soxr.resample(wav, sr, 16000)
    x = np.tile(x, int(np.ceil(144160 / len(x))))[:144160].astype(np.float32)
    ovr = float(session.run(None, {"input_1": x[None]})[0][0][2])
    return -0.06766283 * ovr**2 + 1.11546468 * ovr + 0.04602535


def speak(ckpt: Path, rows: list[dict], out: Path) -> None:
    """Synthesize with the frame joining that ships (--smooth-joins)."""
    import soundfile as sf
    import torch

    from flash_tts.cli.textnorm import text_to_phoneme_ids
    from flash_tts.models.v03 import FlashV03Predictor
    from training.smooth_vocoder import SmoothJoinVocoder

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    pred = FlashV03Predictor(ck["predictor_config"]).eval()
    pred.load_state_dict(ck["predictor_state_dict"])
    voc = SmoothJoinVocoder(ck["vocoder_config"]).eval()
    voc.load_state_dict(ck["vocoder_state_dict"])
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        vec = pred.voice_table[:1]
        for row in rows:
            ids = torch.tensor([text_to_phoneme_ids(row["text"], str(VOCAB), "vn_clone")])
            _, lf0, voi, mcep, bap, lat, energy = pred.infer_from_voice(ids, vec)
            wav = voc(lf0, voi, mcep, bap, lat, energy, vec[:, pred.enc_dim :])
            sf.write(out / f"{row['id']}.wav", wav.squeeze().numpy(), SR)


def measure(wavs: Path, rows: list[dict]) -> dict:
    """Average each measure over `rows`; also keep them per line for error bars."""
    import onnxruntime
    import soundfile as sf
    import torch

    from scripts.eval_vietnamese import edits, load_asr, words
    from training.perceptual import SpeakerEmbedding, UTMOSScorer

    judge = onnxruntime.InferenceSession(str(DNSMOS), providers=["CPUExecutionProvider"])
    asr, speaker, mos = load_asr(), SpeakerEmbedding(), UTMOSScorer().eval()
    per = []
    for row in rows:
        path = wavs / f"{row['id']}.wav"
        wav, sr = sf.read(path, dtype="float32")
        ref, ref_sr = sf.read(TEST / "wavs" / path.name, dtype="float32")
        want, got = " ".join(words(row["text"])), " ".join(words(asr(path)))
        with torch.inference_mode():
            a, b = torch.from_numpy(wav)[None], torch.from_numpy(ref)[None]
            like = torch.cosine_similarity(speaker(a, sr), speaker(b, ref_sr)).item()
            natural = mos(a, sr).item()
        per.append({"id": row["id"], "naturalness": natural, "char_err": edits(want, got) / len(want),
                    "likeness": like, "quality": cleanliness(judge, wav, sr),
                    "buzz": frame_ripple(wav, 3000, 8000, sr), "ripple": frame_ripple(wav, 60, 3000, sr)})
    return {**{k: round(float(np.mean([p[k] for p in per])), 4) for k in KEYS}, "lines": per}


def check(ckpt: Path, split: str, out: Path) -> dict:
    rows = lines(split)
    speak(ckpt, rows, out)
    result = measure(out, rows)
    (out / "measures.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":  # checkpoint (or "teacher"), split, output folder
    if sys.argv[1] == "teacher":
        got = measure(TEST / "wavs", lines(sys.argv[2]))
    else:
        got = check(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    print(json.dumps({k: v for k, v in got.items() if k != "lines"}))
