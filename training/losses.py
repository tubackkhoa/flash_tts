from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.clamp(min=0.0)
    if pred.dim() == 3:
        m = m.unsqueeze(-1)
    return (torch.abs(pred - target) * m).sum() / m.sum().clamp(min=1.0)


def masked_bce_logits(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    m = mask.clamp(min=0.0)
    if loss.dim() == 3:
        m = m.unsqueeze(-1)
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.clamp(min=0.0)
    if pred.dim() == 3:
        m = m.unsqueeze(-1)
    return (((pred - target) ** 2) * m).sum() / m.sum().clamp(min=1.0)


def delta_std_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """L1 + temporal delta + per-utterance std match (for lf0 / energy)."""
    m = mask.clamp(min=0.0)
    l1 = masked_l1(pred, target, m)

    dm = m[:, 1:] * m[:, :-1]
    l_delta = (
        torch.abs((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])) * dm
    ).sum() / dm.sum().clamp(min=1.0)

    m_sum = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_p = (pred * m).sum(dim=1, keepdim=True) / m_sum
    mean_g = (target * m).sum(dim=1, keepdim=True) / m_sum
    std_p = (((pred - mean_p) ** 2 * m).sum(dim=1) / m_sum.squeeze(1)).add(1e-6).sqrt()
    std_g = (((target - mean_g) ** 2 * m).sum(dim=1) / m_sum.squeeze(1)).add(1e-6).sqrt()
    l_std = torch.abs(std_p - std_g).mean()
    return l1 + 0.5 * l_delta + 0.5 * l_std


def duration_loss(
    log_dur: torch.Tensor, durs: torch.Tensor, p_mask: torch.Tensor, mode: str = "mse"
) -> torch.Tensor:
    """Duration loss on log-frames. mode: 'mse' (default, v0.3 recipe) or 'l1'."""
    target = torch.log(durs.clamp(min=1).to(torch.float32))
    if mode == "l1":
        return masked_l1(log_dur, target, p_mask)
    return masked_mse(log_dur, target, p_mask)


def duration_metrics(
    log_dur: torch.Tensor, durs: torch.Tensor, p_mask: torch.Tensor
) -> dict[str, float]:
    """Alignment similarity to GT durations (frames): MAE, Pearson r, total ratio."""
    pred = torch.exp(log_dur) * p_mask
    gt = durs.to(torch.float32) * p_mask
    mae = float(masked_l1(pred, gt, p_mask))
    a = pred[p_mask > 0].flatten()
    b = gt[p_mask > 0].flatten()
    if a.numel() > 1 and a.std() > 0 and b.std() > 0:
        r = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    else:
        r = 0.0
    total_ratio = float(pred.sum() / gt.sum().clamp(min=1.0))
    return {"dur_mae": mae, "dur_r": r, "dur_ratio": total_ratio}


def frame_ripple_loss(wav: torch.Tensor, hop: int = 300, sr: int = 24000) -> torch.Tensor:
    """How much the loudness of [B, T] audio beats at the frame rate (80 Hz), heard as roughness.

    A vocoder that builds each frame alone can leave the same loudness bump in every frame. Averaging
    the loudness curve over all frames of the batch keeps such a pattern and cancels the speech, which
    is not aligned to frames. Below 3 kHz, in two bands; the sum of both relative bump sizes.
    """
    n = wav.shape[-1] // hop * hop
    wav = wav[:, :n]
    spec = torch.fft.fft(wav)
    freq = torch.arange(n, device=wav.device) * (sr / n)
    at = torch.arange(hop, device=wav.device) * (2.0 * torch.pi / hop)
    total = wav.new_zeros(())
    for lo, hi in ((60.0, 500.0), (500.0, 3000.0)):
        half = 2.0 * spec * ((freq >= lo) & (freq < hi))  # positive frequencies only: abs() is then the envelope
        env = torch.sqrt(torch.fft.ifft(half).abs().square() + 1e-8)
        # Divide by the loudness of the surrounding two frames, so loud syllables do not dominate.
        near = F.avg_pool1d(F.pad(env[:, None], (hop, hop - 1), mode="reflect"), 2 * hop, 1)[:, 0]
        env = env / (near + 0.02 * env.mean(dim=-1, keepdim=True))
        shape = env.reshape(-1, hop).mean(dim=0)
        shape = shape / shape.mean()
        total = total + 2.0 * torch.sqrt((shape * at.cos()).mean() ** 2 + (shape * at.sin()).mean() ** 2 + 1e-12)
    return total
