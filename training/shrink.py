"""Make a smaller Flash-TTS model that keeps the voice.

``predictor`` narrows the decoder's feed-forward layer and drops decoder passes, then trains the rest to give the
teacher's outputs, hidden channel included. Encoder and durations stay as they are. ``vocoder`` narrows the vocoder
blocks and puts the result behind a predictor. In both, the hidden units that matter most are kept and the layer that
reads them is refitted. Finish with a short ``train_vocoder.py`` run so the two parts fit each other.

  python training/shrink.py predictor --teacher B.pt --manifest feats.jsonl --ffn-mult 0.5 --loops 2 --int4 --out p.pt
  python training/shrink.py vocoder --teacher B.pt --predictor p.pt --manifest feats.jsonl --mid 80 --out start.pt
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder
from training.dataset import build_batch, load_manifest, prefetch
from training.quant4 import is_large, round4
from training.train import predictor_outputs


def keep_units(x: torch.Tensor, reader: torch.Tensor, n: int, drop: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """The n columns of activations x [samples, units] from which ``reader`` [out, units] is best rebuilt, and its refit."""
    x, reader = x.double(), reader.double()
    gram = x.T @ x / len(x)
    gram += torch.eye(len(gram), dtype=gram.dtype) * 1e-5 * gram.diagonal().mean()
    keep = torch.arange(len(gram))
    while True:
        part = gram[keep][:, keep]
        fit = torch.linalg.solve(part, gram[keep] @ reader.T)
        if len(keep) <= n:
            return keep, fit.T.float()
        cost = fit.pow(2).sum(1) / torch.linalg.inv(part).diagonal()  # error added by leaving each unit out
        keep = keep[cost.argsort()[min(drop, len(keep) - n) :].sort().values]


def raw_outputs(model: FlashV03Predictor, batch: dict) -> torch.Tensor:
    out = []
    hook = model.out_head.register_forward_hook(lambda _m, _x, y: out.append(y))
    predictor_outputs(model, batch)
    hook.remove()
    return out[0].float()


def shrink_predictor(args, ck: dict) -> dict:
    dev = args.device
    cfg, old = ck["predictor_config"], ck["predictor_state_dict"]
    if cfg["num_speakers"] != 1:
        raise SystemExit("reduce the teacher to one voice first (training/single_voice.py)")
    teacher = FlashV03Predictor(cfg).to(dev).eval()
    teacher.load_state_dict(old)
    rng = np.random.default_rng(0)
    rows = load_manifest(args.manifest)
    rng.shuffle(rows)
    held, rows = rows[:96], rows[96:]

    def batch(some, r):
        b = {k: v.to(dev) for k, v in build_batch(some, 256, r).items()}
        return {k: torch.zeros_like(v) if k.startswith("spk") else v for k, v in b.items()}

    hidden, outs = [], []
    hook = teacher.decoder.ffn.w_down.register_forward_pre_hook(
        lambda _m, x: hidden.append(x[0].reshape(-1, x[0].shape[-1])[::7].cpu()))
    with torch.inference_mode():
        for i in range(0, 256, 32):
            b = batch(rows[i : i + 32], rng)
            outs.append(raw_outputs(teacher, b)[b["f_mask"] > 0])
    hook.remove()
    std = torch.cat(outs).std(0).clamp(min=1e-3)

    student = FlashV03Predictor({**cfg, "dec_ffn_mult": args.ffn_mult, "dec_loops": args.loops})
    new, width, passes = dict(old), student.decoder.ffn.hidden_dim, cfg["dec_loops"]
    if width < teacher.decoder.ffn.hidden_dim:
        keep, new["decoder.ffn.w_down.weight"] = keep_units(torch.cat(hidden), old["decoder.ffn.w_down.weight"], width)
        both = torch.cat([keep, keep + teacher.decoder.ffn.hidden_dim])  # gate and value halves
        for k in ("weight", "bias"):
            new[f"decoder.ffn.w_gate_up.{k}"] = old[f"decoder.ffn.w_gate_up.{k}"][both]
    if args.loops < passes:  # the first passes and the last
        pick = torch.tensor([*range(args.loops - 1), passes - 1])
        for k in ("loop_emb", "sink_k", "sink_v"):
            new[f"decoder.{k}"] = old[f"decoder.{k}"][pick]
        for k in ("dec_film.2.weight", "dec_film.2.bias"):
            t = old[k].reshape(passes, -1, *old[k].shape[1:])
            new[k] = t[pick].reshape(-1, *old[k].shape[1:])
    student.load_state_dict(new)
    student.to(dev).train()
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith(("decoder.", "dec_in.", "out_head.")))
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    large = [p for n, p in student.named_parameters() if args.int4 and p.requires_grad and is_large(n, p)]
    if args.int4:
        with torch.no_grad():  # the encoder is not trained, so it is rounded once
            for n, p in student.named_parameters():
                if not p.requires_grad and is_large(n, p):
                    p.copy_(round4(p))
    full: list[torch.Tensor] = []

    @torch.no_grad()
    def hold() -> None:
        full[:] = [p.detach().clone() for p in large]
        for p in large:
            p.copy_(round4(p))

    def loss_of(b) -> torch.Tensor:
        with torch.no_grad():
            want = raw_outputs(teacher, b)
        mask = b["f_mask"][..., None]
        e = (raw_outputs(student, b) - want) / std * mask
        step = (e[:, 1:] - e[:, :-1]) * mask[:, 1:]  # frame-to-frame movement counts too
        return (e.pow(2).sum() + step.pow(2).sum()) / (mask.sum() * e.shape[-1])

    def check() -> float:
        with torch.inference_mode():
            return float(np.mean([loss_of(batch(held[i : i + 32], np.random.default_rng(1))).item() for i in (0, 32, 64)]))

    hold()
    print(f"before training: difference from the teacher {check():.4f}", flush=True)
    batches = prefetch(lambda: build_batch([rows[int(rng.integers(len(rows)))] for _ in range(32)], 256, rng))
    t0 = time.time()
    for s in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, (s + 1) / 100) * (0.02 + 0.49 * (1 + math.cos(math.pi * s / args.steps)))
        b = {k: v.to(dev) for k, v in next(batches).items()}
        loss = loss_of({k: torch.zeros_like(v) if k.startswith("spk") else v for k, v in b.items()})
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        with torch.no_grad():
            for p, f in zip(large, full, strict=True):
                p.copy_(f)
        opt.step()
        hold()
        if (s + 1) % max(1, args.steps // 10) == 0:
            print(f"step {s + 1} difference {loss.item():.4f} held out {check():.4f} {time.time() - t0:.0f}s", flush=True)
    return {**ck, "predictor_config": student.config(),
            "predictor_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()}}


def shrink_vocoder(args, ck: dict) -> dict:
    pred = FlashV03Predictor(ck["predictor_config"]).eval()
    pred.load_state_dict(ck["predictor_state_dict"])
    voc = FlashV03Vocoder(ck["vocoder_config"]).eval()
    voc.load_state_dict(ck["vocoder_state_dict"])
    seen: list[list[torch.Tensor]] = [[] for _ in voc.blocks]

    def spy(i, block, forward):
        def run(x, scale, shift):
            h = block.norm(block.dwconv(F.pad(x, (block.pad_left, 0)))) * (1.0 + scale) + shift
            seen[i].append(F.silu(F.linear(h.transpose(1, 2), block.pw1.weight.squeeze(-1), block.pw1.bias))[0, ::3])
            return forward(x, scale, shift)
        return run

    for i, block in enumerate(voc.blocks):
        block.forward = spy(i, block, block.forward)
    vec = pred.voice_table[:1]
    with torch.inference_mode():
        for row in load_manifest(args.manifest)[:60]:
            with np.load(row["feat_path"]) as z:
                ids = torch.from_numpy(z["ids"].astype(np.int64))[None]
            voc(*pred.infer_from_voice(ids, vec)[1:7], vec[:, pred.enc_dim :])
    new = dict(ck["vocoder_state_dict"])
    for i, x in enumerate(seen):
        name = f"blocks.{i}."
        keep, reader = keep_units(torch.cat(x), new[name + "pw2.weight"][..., 0], args.mid, drop=4)
        new[name + "pw2.weight"] = reader[..., None]
        for k in ("weight", "bias"):
            new[name + "pw1." + k] = new[name + "pw1." + k][keep]
    out = {**ck, "vocoder_config": {**ck["vocoder_config"], "mid_dim": args.mid}, "vocoder_state_dict": new}
    if args.predictor:
        p = torch.load(args.predictor, map_location="cpu", weights_only=False)
        out |= {k: p[k] for k in ("predictor_config", "predictor_state_dict")}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["predictor", "vocoder"])
    ap.add_argument("--teacher", required=True, help="One-voice checkpoint with predictor and vocoder")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffn-mult", type=float, default=1, help="Decoder feed-forward width / dec_dim (2 = as released)")
    ap.add_argument("--loops", type=int, default=4, help="Decoder passes (4 = as released)")
    ap.add_argument("--int4", action="store_true", help="Hold the predictor's large layers at 4 bits")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mid", type=int, default=120, help="Vocoder hidden width (240 = as released)")
    ap.add_argument("--predictor", default="", help="vocoder: take the predictor from this checkpoint")
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    ck = torch.load(args.teacher, map_location="cpu", weights_only=False)
    ck = {k: ck[k] for k in ("predictor_config", "predictor_state_dict", "vocoder_config", "vocoder_state_dict",
                             "disc_state_dict") if k in ck}
    out = (shrink_predictor if args.part == "predictor" else shrink_vocoder)(args, ck)
    out |= {"step": 0, "model_config": out["predictor_config"], "model_state_dict": out["predictor_state_dict"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"[ok] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
