"""Give a trained model more weights without changing what it says, to train it further.

Each loop of the encoder or decoder gets its own copy of the shared weights (``--enc-layers``,
``--dec-layers``). The copies start equal, so the larger model starts where the small one ended
instead of from scratch, and it does the same work per frame. The vocoder gets wider hidden layers
(``--voc-mid``, ``--voc-head``) whose new units have no effect until they are trained.

Usage:
  python training/widen.py --ckpt out/keep/vn_clone_B_long.pt --enc-layers 4 --dec-layers 4 --out runs/bigger/start.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder


def widen_predictor(state: dict, cfg: dict, enc_layers: int, dec_layers: int) -> tuple[dict, dict]:
    """The same predictor with that many sets of weights per block. ``state`` must have one set."""
    if any(cfg.get(k, 1) != 1 for k in ("enc_layers", "dec_layers")):
        raise ValueError("this predictor already has several sets of weights")
    model = FlashV03Predictor({**cfg, "enc_layers": enc_layers, "dec_layers": dec_layers})
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(".more." not in k for k in missing):
        raise ValueError(f"not a v0.3 predictor: missing {missing}, unexpected {unexpected}")
    for block in (model.encoder, model.decoder):
        for extra in block.more:
            extra.load_state_dict({k: block.state_dict()[k] for k in extra.state_dict()})
    return model.state_dict(), model.config()


def widen_vocoder(state: dict, cfg: dict, mid_dim: int, head_mid: int) -> tuple[dict, dict]:
    """The same vocoder with wider hidden layers in its blocks and before its output."""
    model = FlashV03Vocoder({**cfg, "mid_dim": mid_dim, "head_mid": head_mid})
    new = model.state_dict()  # freshly initialized, so new units differ from each other
    for name, old in state.items():
        value = new[name]
        if value.shape != old.shape:
            if any(a < b for a, b in zip(value.shape, old.shape, strict=True)):
                raise ValueError(f"{name} would shrink from {tuple(old.shape)} to {tuple(value.shape)}")
            if value.shape[0] == old.shape[0]:
                value.zero_()  # a layer that reads the new units ignores them at first
        value[tuple(slice(n) for n in old.shape)] = old
    return new, model.config()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--enc-layers", type=int, default=1)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--voc-mid", type=int, default=0, help="Hidden width of the vocoder blocks (0 = as it is)")
    ap.add_argument("--voc-head", type=int, default=0, help="Width before the vocoder output (0 = as it is)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ck.get("predictor_state_dict") or ck["model_state_dict"]
    cfg = ck.get("predictor_config") or ck["model_config"]
    if args.enc_layers > 1 or args.dec_layers > 1:
        state, cfg = widen_predictor(state, cfg, args.enc_layers, args.dec_layers)
    new = {"step": 0, "model_config": cfg, "model_state_dict": state}
    if "vocoder_state_dict" in ck:  # keep the discriminator too, so vocoder training can go on from here
        voc, voc_cfg = ck["vocoder_state_dict"], ck["vocoder_config"]
        voc, voc_cfg = widen_vocoder(
            voc, voc_cfg, args.voc_mid or voc_cfg["mid_dim"], args.voc_head or voc_cfg["head_mid"]
        )
        new |= {"predictor_config": cfg, "predictor_state_dict": state,
                "vocoder_config": voc_cfg, "vocoder_state_dict": voc}
        if "disc_state_dict" in ck:
            new["disc_state_dict"] = ck["disc_state_dict"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, out)
    print(f"[ok] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
