import torch

from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder
from training.export_onnx import _looped_block_forward_step
from training.losses import frame_ripple_loss
from training.widen import widen_predictor, widen_vocoder


def test_widened_predictor_starts_identical():
    torch.manual_seed(0)
    small = FlashV03Predictor({"num_speakers": 1}).eval()
    state, cfg = widen_predictor(small.state_dict(), small.config(), enc_layers=2, dec_layers=4)
    big = FlashV03Predictor(cfg).eval()
    big.load_state_dict(state)
    ids, spk = torch.randint(1, 170, (1, 20)), torch.tensor([0])
    with torch.inference_mode():
        for a, b in zip(small.infer_single(ids, spk), big.infer_single(ids, spk), strict=True):
            assert torch.equal(a, b)
    assert [big.encoder.layer(i) is big.encoder for i in range(4)] == [True, True, False, False]


def test_export_step_uses_the_weights_of_each_loop():
    torch.manual_seed(0)
    block = FlashV03Predictor({"dec_layers": 4}).decoder.eval()
    x, kv = torch.randn(1, 12, 160), torch.zeros(4, 2, 1, 4, 122, 40)
    pos, commit = torch.tensor([0]), torch.tensor([8])
    with torch.inference_mode():
        want = block.forward_step(x, kv, pos, commit)[0]
        got = _looped_block_forward_step(block, x, kv, pos, commit)[0]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_widened_vocoder_starts_identical():
    torch.manual_seed(0)
    small = FlashV03Vocoder().eval()
    state, cfg = widen_vocoder(small.state_dict(), small.config(), mid_dim=360, head_mid=96)
    big = FlashV03Vocoder(cfg).eval()
    big.load_state_dict(state)
    t = 30
    feats = (torch.full((1, t), 5.0), torch.rand(1, t), torch.randn(1, t, 48) * 0.1, torch.rand(1, t, 5),
             torch.randn(1, t, 32), torch.randn(1, t), torch.randn(1, 128))
    with torch.inference_mode():
        torch.testing.assert_close(small(*feats), big(*feats), atol=1e-5, rtol=1e-4)


def test_ripple_loss_hears_beating_at_the_frame_rate():
    t = torch.arange(38400) / 24000
    rng = torch.Generator().manual_seed(0)
    tone = torch.stack([torch.sin(2 * torch.pi * f * t) for f in (190.0, 1130.0)]) + 0.01 * torch.randn(2, 38400, generator=rng)
    clean, rough = frame_ripple_loss(tone), frame_ripple_loss(tone * (1 + 0.2 * torch.sin(2 * torch.pi * 80 * t)))
    assert rough > 5 * clean
