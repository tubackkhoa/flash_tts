"""Fit the voice to a small loudspeaker, such as the one in a robot.

A small speaker cannot play low notes: they only move the cone, waste power and distort the
rest. Each preset removes them, spends the freed headroom on the 1.5 to 5 kHz range that makes
consonants clear, and rounds off peaks. It works chunk by chunk and adds no delay.
"""
from __future__ import annotations

import numpy as np

# (Hz, dB) points of the wanted response, joined by straight lines over log frequency; then make-up gain in dB.
PRESETS = {
    "small": (((90, -30), (180, -9), (300, 0), (1200, 0), (2500, 4), (4500, 4), (8000, 0), (12000, -3)), 4.0),
    "noisy": (((120, -36), (250, -12), (450, -2), (1200, 1), (2200, 7), (4500, 7), (8000, 2), (12000, -3)), 9.0),
}
TAPS = 512
KNEE = 0.6  # peaks above this are rounded off, and never pass CEILING
CEILING = 0.97


def _filter(points, sr: int) -> np.ndarray:
    """Minimum-phase FIR with the wanted response: its energy comes first, so speech is not delayed."""
    n = TAPS * 8
    freq = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    hz, db = np.array(points, dtype=np.float64).T
    log_mag = np.interp(np.log(freq), np.log(hz), db) * (np.log(10) / 20)
    ceps = np.fft.irfft(log_mag, n)
    ceps[1 : n // 2] *= 2
    ceps[n // 2 + 1 :] = 0
    taps = np.fft.irfft(np.exp(np.fft.rfft(ceps)), n)[:TAPS]
    fade = TAPS // 4
    taps[-fade:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fade))
    return taps


class SpeakerTuning:
    """Call it with each audio chunk of one utterance, in order."""

    def __init__(self, preset: str, sample_rate: int = 24000) -> None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown speaker preset {preset!r}. Options: {', '.join(PRESETS)}")
        points, gain_db = PRESETS[preset]
        self.taps = _filter(points, sample_rate) * 10 ** (gain_db / 20)
        self.past = np.zeros(TAPS - 1)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        x = np.concatenate([self.past, np.asarray(audio, dtype=np.float64).reshape(-1)])
        self.past = x[-(TAPS - 1) :]
        y = np.convolve(x, self.taps, mode="valid")
        size, room = np.abs(y), CEILING - KNEE
        over = size > KNEE
        y[over] = np.sign(y[over]) * (KNEE + room * np.tanh((size[over] - KNEE) / room))
        return y.astype(np.float32)
