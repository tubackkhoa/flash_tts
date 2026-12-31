"""4-bit weights: 15 levels per group of 32 weights in a row, each group with the scale that fits it best.

``python training/quant4.py SCRIPT ARGS...`` runs a training script with its large layers held at 4 bits:
full-precision copies collect the updates, every forward pass and saved file uses the rounded weights.
Rounding alone doubles the voice's ripple; a short vocoder run this way removes most of that.
"""
from __future__ import annotations

import gc
import runpy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

GROUP = 32
LEVELS = 7  # -7 .. 7


def is_large(name: str, t: torch.Tensor) -> bool:
    """Layers worth 4 bits. FiLM and voice layers are left out: exports bake them into the voice file."""
    return (t.dim() >= 2 and t.numel() >= 4000 and name.endswith("weight")
            and not any(k in name for k in ("film", "spk_proj", "emb.")))


def quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer levels [rows, groups, 32] (zero-padded) and scales [rows, groups]."""
    flat = w.detach().float().reshape(w.shape[0], -1)
    x = F.pad(flat, (0, -flat.shape[1] % GROUP)).reshape(flat.shape[0], -1, GROUP)
    top = x.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    error = scale = None
    for part in torch.linspace(0.55, 1.0, 19).tolist():
        s = top * part / LEVELS
        e = ((x / s).round().clamp(-LEVELS, LEVELS) * s - x).pow(2).sum(-1, keepdim=True)
        scale = s if error is None else torch.where(e < error, s, scale)
        error = e if error is None else torch.minimum(e, error)
    return (x / scale).round().clamp(-LEVELS, LEVELS), scale.squeeze(-1)


def round4(w: torch.Tensor) -> torch.Tensor:
    q, scale = quantize(w)
    rows = w.shape[0]
    return (q * scale.unsqueeze(-1)).reshape(rows, -1)[:, : w[0].numel()].reshape(w.shape)


class AdamW4bit(torch.optim.AdamW):
    """AdamW that leaves the large layers of the Flash-TTS models rounded after every step."""

    def __init__(self, params, *args, **kw) -> None:
        from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder

        super().__init__(params, *args, **kw)
        mine = {id(p) for g in self.param_groups for p in g["params"]}
        self.large = [p for m in gc.get_objects() if isinstance(m, (FlashV03Predictor, FlashV03Vocoder))
                      for n, p in m.named_parameters() if id(p) in mine and is_large(n, p)]
        self.full: list[torch.Tensor] = []
        if self.large:
            print(f"[4 bit] {len(self.large)} layers, {sum(p.numel() for p in self.large):,} weights", flush=True)

    @torch.no_grad()
    def step(self, *args, **kw):
        for p, full in zip(self.large, self.full, strict=False):  # nothing to restore on the first step
            p.copy_(full)
        out = super().step(*args, **kw)
        self.full = [p.detach().clone() for p in self.large]
        for p in self.large:
            p.copy_(round4(p))
        return out


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    torch.optim.AdamW = AdamW4bit
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
