"""Bounded fine-tuning experiments for the tuning agent: `tune status | run | choose`.

The agent picks numbers within LIMITS and nothing else. The network, its size and the
streaming export are fixed, so no experiment can make the model bigger or slower, and
nothing here writes outside the run folder named by FLASH_TUNE_RUN.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from tuning.measure import KEYS, ROOT, check

HOME = ROOT / "runs/harness"
CURRENT = Path(os.environ.get("FLASH_TUNE_CKPT", ROOT / "out/keep/vn_clone_B_long.pt"))
MANIFEST = Path(os.environ.get("FLASH_TUNE_MANIFEST", ROOT / "out/vi/clone_b/feats/manifest_with_feats.jsonl"))
UP = {"naturalness", "quality", "likeness"}  # the rest are better when lower
# name: (type, lowest, highest, default); the defaults trained the current model
LIMITS = {
    "steps": (int, 20, 400, 300), "lr-g": (float, 1e-6, 3e-4, 1e-4), "lr-d": (float, 1e-6, 3e-4, 1e-4),
    "w-mel": (float, 0, 45, 5), "w-spec": (float, 0, 10, 1), "w-wss": (float, 0, 30, 10),
    "w-utmos": (float, 0, 3, 1), "w-adv": (float, 0, 4, 1), "w-fm": (float, 0, 10, 2),
    "crop-frames": (int, 64, 192, 128), "batch-size": (int, 2, 6, 4), "seed": (int, 0, 9999, 0),
}
MAX_MINUTES = 8


def limited(name: str):
    kind, low, high, _ = LIMITS[name]

    def parse(text: str):
        value = kind(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}")
        return value

    return parse


def compare(new: dict, old: dict) -> str:
    """Mean of each measure with its paired change from `old`; ± is one standard error."""
    out = [f"{'measure':12s} {'current':>8s} {'new':>8s} {'change':>8s}   ±"]
    for key in KEYS:
        d = np.array([a[key] - b[key] for a, b in zip(new["lines"], old["lines"], strict=True)])
        err = float(d.std(ddof=1) / np.sqrt(len(d)))
        good = d.mean() > 0 if key in UP else d.mean() < 0
        word = "within noise" if abs(d.mean()) <= 2 * err else ("better" if good else "WORSE")
        out.append(f"{key:12s} {old[key]:8.3f} {new[key]:8.3f} {d.mean():+8.3f} {err:5.3f}  {word}")
    return "\n".join(out)


def baseline(split: str = "dev") -> dict:
    """Measures of the current checkpoint, kept until that file changes."""
    out = HOME / "baseline" / f"{CURRENT.stem}-{int(CURRENT.stat().st_mtime)}" / split
    saved = out / "measures.json"
    return json.loads(saved.read_text()) if saved.is_file() else check(CURRENT, split, out)


def checkpoint(run: Path, name: str) -> Path:
    if name == "current":
        return CURRENT
    if name == "start":  # a checkpoint prepared outside the loop, e.g. a retrained predictor
        return Path(os.environ["FLASH_TUNE_START"])
    path = run / "experiments" / name / "checkpoints/v03_s3_latest.pt"
    if not name.isalnum() or not (run / "experiments" / name / "measures.json").is_file():
        sys.exit(f"no finished experiment {name!r}")
    return path


def train(args: argparse.Namespace, start: Path, out: Path) -> None:
    cmd = [sys.executable, "training/train_vocoder.py", "--manifest", str(MANIFEST), "--out-dir", str(out),
           "--init-ckpt", str(start), "--init-predictor", str(start), "--init-disc", "--disc-size", "fast",
           "--smooth-joins", "--freeze-predictor", "--train-latent", "--no-init-voice-table",
           "--lr-voc-mult", "1.0", "--warmup-steps", "20", "--eval-every", "0", "--save-every", "100000",
           "--log-every", "50", "--max-minutes", str(MAX_MINUTES), "--device", "mps"]
    for name in LIMITS:
        cmd += [f"--{name}", str(getattr(args, name.replace("-", "_")))]
    env = {**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'src'}"}
    with (out / "train.log").open("w") as log:
        code = subprocess.run(cmd, check=False, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit("training failed:\n" + (out / "train.log").read_text()[-1500:])


def main() -> None:
    ap = argparse.ArgumentParser(prog="tune")
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("status", help="budget, current model and finished experiments")
    r = sub.add_parser("run", help="train from a checkpoint, then measure on 30 unseen lines")
    r.add_argument("--from", dest="start", default="current", help="current, or an earlier experiment such as e1")
    r.add_argument("--why", required=True, help="what you expect to change, and why")
    for name, (_, low, high, default) in LIMITS.items():
        r.add_argument(f"--{name}", type=limited(name), default=default, help=f"{low}..{high}, default {default}")
    c = sub.add_parser("choose", help="hand in one experiment, or current when nothing is better")
    c.add_argument("name")
    args = ap.parse_args()
    run = Path(os.environ["FLASH_TUNE_RUN"])
    budget = int(os.environ.get("FLASH_TUNE_BUDGET", "3"))
    done = run / "experiments"
    done.mkdir(parents=True, exist_ok=True)

    if args.do == "choose":
        checkpoint(run, args.name)
        (run / "choice.json").write_text(json.dumps({"choice": args.name}))
        print(f"handed in: {args.name}")
        return
    # One experiment at a time on this machine, whichever agent asks.
    with (HOME / "gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = baseline()
        used = sorted(done.iterdir())
        if args.do == "status":
            print(f"{len(used)} of {budget} experiments used")
            print("current: " + ", ".join(f"{k} {old[k]:.3f}" for k in KEYS))
            for e in used:
                if (e / "measures.json").is_file():
                    print(f"\n{e.name}: {(e / 'plan.json').read_text()}\n{compare(json.loads((e / 'measures.json').read_text()), old)}")
            return
        if len(used) >= budget:
            sys.exit(f"budget used: all {budget} experiments are done; choose one")
        start = checkpoint(run, args.start)
        out = done / f"e{len(used) + 1}"
        out.mkdir()
        (out / "plan.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "do"}, ensure_ascii=False))
        train(args, start, out)
        new = check(out / "checkpoints/v03_s3_latest.pt", "dev", out / "wavs")
        (out / "wavs/measures.json").rename(out / "measures.json")
        print(f"{out.name} (from {args.start}), {budget - len(used) - 1} experiments left\n{compare(new, old)}")


if __name__ == "__main__":
    main()
