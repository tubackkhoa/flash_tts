from __future__ import annotations

import numpy as np
import pytest

from flash_tts.inference.onnx import OnnxBackend


class FakeInput:
    def __init__(self, name: str, shape: list, dtype: str = "tensor(float)"):
        self.name = name
        self.shape = shape
        self.type = dtype


class FakeOutput:
    def __init__(self, name: str):
        self.name = name


class FakeSession:
    """Minimal ORT-like session that records commit_len and emits fixed audio."""

    def __init__(self, audio_samples: int = 240):
        self.audio_samples = audio_samples
        self.commits: list[int] = []

    def get_inputs(self):
        return [
            FakeInput("phoneme_chunk", [1, "C"], "tensor(int64)"),
            FakeInput("voice_vec", [1, 224]),
            FakeInput("commit_len", [1], "tensor(int64)"),
            FakeInput("enc_kv", [4, 2, 1, 4, 60, 24]),
            FakeInput("enc_pos", [1], "tensor(int64)"),
        ]

    def get_outputs(self):
        return [FakeOutput("audio_chunk"), FakeOutput("new_enc_kv"), FakeOutput("new_enc_pos")]

    def run(self, _outputs, feed):
        self.commits.append(int(feed["commit_len"][0]))
        audio = np.full(self.audio_samples, 0.1, dtype=np.float32)
        return [audio, feed["enc_kv"], feed["enc_pos"] + 1]


def _make_backend(monkeypatch, session: FakeSession) -> OnnxBackend:
    class FakeOrt:
        @staticmethod
        def InferenceSession(path, providers=None):
            return session

    monkeypatch.setattr("flash_tts.inference.onnx._require_ort", lambda: FakeOrt)
    return OnnxBackend(model_path="fake.onnx", vocab_path="vocab.json")


def test_chunk_growth_sequence(monkeypatch):
    session = FakeSession()
    backend = _make_backend(monkeypatch, session)
    voice = np.zeros((1, 224), dtype=np.float32)
    list(backend._synth_ids(list(range(50)), voice))
    # start 2, then +8 each loop, capped by remaining ids (50 total)
    assert session.commits == [2, 10, 18, 20]


def test_onnx_state_init_from_metadata(monkeypatch):
    backend = _make_backend(monkeypatch, FakeSession())
    states = backend._init_states()
    assert states["enc_kv"].shape == (4, 2, 1, 4, 60, 24)
    assert states["enc_kv"].dtype == np.float32
    assert states["enc_pos"].shape == (1,)
    assert states["enc_pos"].dtype == np.int64


def test_onnx_empty_audio_raises(monkeypatch):
    backend = _make_backend(monkeypatch, FakeSession(audio_samples=0))
    monkeypatch.setattr(
        OnnxBackend,
        "_prepare",
        lambda self, text, voice, kwargs: ([1, 2, 3], np.zeros((1, 224), dtype=np.float32)),
    )
    with pytest.raises(RuntimeError, match="no audio"):
        backend.synthesize("hello", "af_bella")


class StyleSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.styles: list[list[float]] = []

    def get_inputs(self):
        return [*super().get_inputs(), FakeInput("style", [3])]

    def run(self, outputs, feed):
        self.styles.append(feed["style"].tolist())
        return super().run(outputs, feed)


def test_speaking_controls_reach_the_model(monkeypatch):
    session = StyleSession()
    backend = _make_backend(monkeypatch, session)
    voice = np.zeros((1, 224), dtype=np.float32)
    list(backend._synth_ids([1, 2], voice))
    list(backend._synth_ids([1, 2], voice, speed=0.5, pitch=-2, pitch_range=1.5))
    assert session.styles == [[1.0, 0.0, 1.0], [0.5, -2.0, 1.5]]
    with pytest.raises(ValueError, match="speed must be"):
        list(backend._synth_ids([1, 2], voice, speed=0))


def test_model_without_controls_says_so(monkeypatch):
    backend = _make_backend(monkeypatch, FakeSession())
    with pytest.raises(ValueError, match="--controls"):
        list(backend._synth_ids([1, 2], np.zeros((1, 224), dtype=np.float32), pitch=2))
