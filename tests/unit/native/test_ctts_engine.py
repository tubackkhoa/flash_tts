"""The C++ engine must say what the PyTorch streaming model says, joins and speaking controls included."""
import ctypes as C
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[3]


SHAPES = {"released": ({"num_speakers": 1}, {}),
          "small": ({"num_speakers": 1, "dec_ffn_mult": 0.5, "dec_loops": 2}, {"mid_dim": 80})}


@pytest.fixture(scope="module", params=SHAPES)
def pair(tmp_path_factory, request):
    cxx = "/usr/bin/clang++" if sys.platform == "darwin" else shutil.which("g++")
    if not cxx or not Path(cxx).exists() or sys.platform == "win32":
        pytest.skip("no C++ compiler")
    from flash_tts.inference.ctts import _load_lib
    from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder
    from training.export_onnx import StreamingFlashV03TTS
    from training.quant4 import is_large, round4

    tmp = tmp_path_factory.mktemp("ctts")
    torch.manual_seed(0)
    pred_cfg, voc_cfg = SHAPES[request.param]
    pred, voc = FlashV03Predictor(pred_cfg).eval(), FlashV03Vocoder(voc_cfg).eval()
    with torch.no_grad():  # a voice that is loud, voiced and near 150 Hz, so sound can be compared
        pred.out_head.bias[:2] = torch.tensor([(np.log(150) - pred.lf0_mean) / pred.lf0_std, 6.0])
        pred.dur_head[2].bias.fill_(np.log(6))
        pred.out_head.bias[2] = -6.0  # quiet enough not to clip
        # Breath and creak noise is random in each engine, so keep it far below the voice.
        pred.out_head.bias[2 + pred.n_mcep : 2 + pred.n_mcep + pred.n_bap] = -8.0
        voc.creak_head.bias.fill_(-20.0)
        voc.head2.bias[2 * voc.n_bins :] = -8.0
        for m in (pred, voc):  # already at 4 bits, so the fp32 and 4-bit files hold the same weights
            for n, p in m.named_parameters():
                if is_large(n, p):
                    p.copy_(round4(p))
    ck = {"predictor_config": pred.config(), "vocoder_config": voc.config(),
          "predictor_state_dict": pred.state_dict(), "vocoder_state_dict": voc.state_dict()}
    torch.save(ck, tmp / "m.pt")
    vec = pred.voice_table[:1].detach().clone()
    subprocess.run([sys.executable, ROOT / "scripts/export_ctts.py", "--ckpt", tmp / "m.pt", "--out-dir", tmp,
                    "--voices", "v", "--smooth-joins", "--pitch-center", "150", "--int4", "--vocab", tmp / "none"],
                   check=True, capture_output=True, env={"PYTHONPATH": f"{ROOT}:{ROOT / 'src'}", "PATH": "/usr/bin:/bin"})
    lib = tmp / "engine.so"
    subprocess.run([cxx, "-std=c++20", "-O2", "-ffast-math", "-shared", "-fPIC", "-pthread", f"-I{ROOT / 'native'}",
                    ROOT / "native/ctts_engine.cpp", ROOT / "native/ctts_capi.cpp", "-o", lib], check=True)
    L = _load_lib(lib)
    L.ctts_set_style.argtypes = [C.c_float] * 3
    model, voice = (tmp / "chotu_v0_3_fp32.ctts").read_bytes(), (tmp / "voices/v.bin").read_bytes()
    assert L.ctts_load_model(model, len(model)) and L.ctts_load_voice(voice, len(voice))
    L.ctts_set_windows(60, 122)
    L.model_files = {bits: (tmp / f"chotu_v0_3_{bits}.ctts").read_bytes() for bits in ("fp32", "int4")}
    return L, StreamingFlashV03TTS(pred, voc, smooth_joins=True, pitch_center_hz=150.0), vec


IDS = list(range(1, 25))
STYLES = [(1.0, 0.0, 1.0), (0.7, 3.0, 1.5)]


def speak(lib, style, commits):
    lib.ctts_set_style(*style)
    lib.ctts_stream_init()
    pos, audio = 0, []
    for commit in commits:
        win = IDS[pos : pos + commit + 16]
        n = lib.ctts_stream_step((C.c_int32 * len(win))(*win), len(win), commit)
        audio.append(np.ctypeslib.as_array(lib.ctts_get_audio_ptr(), (n,)).copy())
        pos += commit
    return np.concatenate(audio)


@pytest.mark.parametrize("style", STYLES)
def test_engine_matches_pytorch(pair, style):
    lib, model, vec = pair
    with torch.inference_mode():
        want = model(torch.tensor([IDS]), vec, torch.tensor([len(IDS)]), *model.init_states(), torch.tensor(style))
    want, got = want[0].numpy().ravel(), speak(lib, style, [len(IDS)])
    assert np.isfinite(got).all() and len(got) == len(want)
    # Rounding moves the pitch of this random model a little, and the phase adds that up; a trained voice gives 0.999.
    assert np.corrcoef(got, want)[0, 1] > 0.94


@pytest.mark.parametrize("style", STYLES)
def test_cutting_the_text_does_not_change_the_sound(pair, style):
    lib = pair[0]
    whole, pieces = speak(lib, style, [len(IDS)]), speak(lib, style, [2] * (len(IDS) // 2))
    assert len(whole) == len(pieces) and np.corrcoef(whole, pieces)[0, 1] > 0.999


def test_4_bit_file_is_small_and_sounds_the_same(pair):
    lib = pair[0]
    files, sound = lib.model_files, {}
    try:
        for bits, data in files.items():
            assert lib.ctts_load_model(data, len(data))
            lib.ctts_set_windows(60, 122)
            sound[bits] = speak(lib, STYLES[0], [len(IDS)])
        cut = files["int4"][:-4000]
        assert not lib.ctts_load_model(cut, len(cut))
    finally:
        assert lib.ctts_load_model(files["fp32"], len(files["fp32"]))
        lib.ctts_set_windows(60, 122)
    assert len(files["int4"]) < len(files["fp32"]) / 5
    assert len(sound["int4"]) == len(sound["fp32"])
    # Pitch rounding in the 16-bit layers shifts the phase over time, so compare spectra, not samples.
    a, b = (np.abs(np.fft.rfft(x.reshape(-1, 600) * np.hanning(600))).ravel() for x in (sound["int4"], sound["fp32"]))
    assert np.corrcoef(a, b)[0, 1] > 0.98
