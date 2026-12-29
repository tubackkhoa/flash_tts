"""The last check: one experiment against the current model on 75 lines kept out of tuning.

Usage: python -m tuning.final <run folder> <experiment, e.g. e3>
Look once, at the end. Tuning on these lines would make them useless.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from tuning.experiments import baseline, checkpoint, compare
from tuning.measure import check


def final(run: Path, name: str) -> tuple[str, list[str]]:
    """The comparison table, and the measures that got worse."""
    old = baseline("final")
    saved = run / "final" / name / "measures.json"
    if name == "current":
        new = old
    elif saved.is_file():
        new = json.loads(saved.read_text())
    else:
        new = check(checkpoint(run, name), "final", saved.parent)
    table = compare(new, old)
    return table, [line.split()[0] for line in table.splitlines() if line.endswith("WORSE")]


if __name__ == "__main__":
    print(final(Path(sys.argv[1]), sys.argv[2])[0])
