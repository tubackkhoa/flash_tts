"""Run the self-improving voice tuner.

  python -m tuning.run check                 tools, files and login
  python -m tuning.run tune [--goals clean]  the Harness² loop (resumes where it stopped)
  python -m tuning.run final                 compare the chosen models on lines no agent saw
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from harness2.core.schedule import Namespace, mode_token, run_domain

from tuning.adapter import GOALS, LocalProposer, VoiceAdapter
from tuning.experiments import CURRENT, HOME, MANIFEST
from tuning.measure import DNSMOS, TEST, VOCAB


def ready() -> bool:
    import torch

    tests = {"claude on PATH": bool(shutil.which("claude")), "Apple GPU": torch.backends.mps.is_available()}
    tests |= {str(p): p.exists() for p in (CURRENT, MANIFEST, TEST / "text.jsonl", TEST / "wavs", VOCAB, DNSMOS)}
    if tests["claude on PATH"]:
        tests["claude login"] = subprocess.run(["claude", "auth", "status"], check=False, capture_output=True).returncode == 0
    for name, ok in tests.items():
        print(f"{'ok     ' if ok else 'MISSING'} {name}")
    return all(tests.values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("do", choices=["check", "tune", "final"])
    ap.add_argument("--goals", default="clean,natural", help=f"comma list, in order: {', '.join(GOALS)}")
    ap.add_argument("--k", type=int, default=1, help="improvement steps per goal; each costs 4 agent runs")
    ap.add_argument("--mode", default="sequential", choices=["sequential", "parallel"])
    ap.add_argument("--experiments", type=int, default=3, help="experiments per agent run, about 5 minutes each")
    ap.add_argument("--model", default="sonnet", help="Claude model that tunes")
    ap.add_argument("--improver", default="sonnet", help="Claude model that improves the tuner")
    ap.add_argument("--tag", default="", help="start a separate run under this name")
    args = ap.parse_args()
    goals = args.goals.split(",")
    if unknown := set(goals) - set(GOALS):
        ap.error(f"unknown goals {sorted(unknown)}")
    HOME.mkdir(parents=True, exist_ok=True)
    if args.do == "check":
        return 0 if ready() else 1
    adapter = VoiceAdapter(args.model, args.improver, args.experiments)
    mode = mode_token(args.mode)
    space = Namespace(adapter.spec.name, adapter.substrate.name, mode, args.k, None, args.tag)
    if args.do == "tune":
        if not ready():
            return 1
        if sys.platform == "darwin":  # keep the Mac awake until this process ends
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        prop = LocalProposer(adapter.spec.channels["proposer"], audit_dir=HOME / "improver" / str(space))
        got = run_domain("voice", goals, args.k, adapter=adapter, prop=prop, runs_root=adapter.spec.runs_root,
                         library_root=HOME / "library" / str(space), modes=(mode,), tag=args.tag)
        print(json.dumps(got, indent=1))
        return int(got["failed"] > 0)
    for goal in goals:
        # Harness² files every summary under the parallel name, whichever mode ran.
        base = Namespace(adapter.spec.name, adapter.substrate.name, "agg", args.k, None, args.tag)
        path = base.task_dir(adapter.spec.runs_root, goal) / "summary.json"
        sel = json.loads(path.read_text())["selections"].get(mode, {}) if path.is_file() else {}
        if not sel.get("ok"):
            print(f"## {goal}: no finished run")
            continue
        run = Path(sel["chosen_run_dir"])
        res = adapter.score(run, goal)
        print(f"## {goal}: {res['choice']} of {run}\n{res['table']}\n")
    print("Numbers cannot replace listening: compare the wav files in <run>/final/<choice> with runs/harness/baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
