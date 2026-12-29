from __future__ import annotations

import numpy as np
import pytest

from flash_tts.inference.speaker import CEILING, PRESETS, SpeakerTuning

SR = 24000


def tone(hz: float, level: float = 0.05) -> np.ndarray:
    return (level * np.sin(2 * np.pi * hz * np.arange(SR) / SR)).astype(np.float32)


def gain_db(preset: str, hz: float) -> float:
    out = SpeakerTuning(preset, SR)(tone(hz))[SR // 2 :]
    return 20 * np.log10(np.sqrt(np.mean(out**2)) / np.sqrt(np.mean(tone(hz)[SR // 2 :] ** 2)))


@pytest.mark.parametrize("preset", PRESETS)
def test_chunks_give_the_same_audio_as_one_piece(preset):
    x = np.random.default_rng(0).normal(0, 0.3, SR).astype(np.float32)
    whole = SpeakerTuning(preset, SR)(x)
    tuned = SpeakerTuning(preset, SR)
    parts = np.concatenate([tuned(p) for p in np.split(x, [1, 40, 3000, 3300, 17000])])
    np.testing.assert_allclose(parts, whole, atol=1e-6)
    assert len(whole) == len(x)


@pytest.mark.parametrize("preset", PRESETS)
def test_lows_drop_consonants_rise_and_peaks_stay_in_range(preset):
    assert gain_db(preset, 100) < gain_db(preset, 1000) - 15
    assert gain_db(preset, 3000) > gain_db(preset, 1000) + 3
    assert np.abs(SpeakerTuning(preset, SR)(20 * tone(3000))).max() <= CEILING


def test_unknown_preset():
    with pytest.raises(ValueError, match="small, noisy"):
        SpeakerTuning("huge")
