"""Cut the page's English word lists down to the words worth shipping (2.2 MB to 0.46 MB gzipped).

Kept: words the letter-to-sound rules read differently from the dictionary among the --common most frequent, every form
of the --whole most frequent (they change inside a sentence, and in capitals), words with several readings, and numbers.
Common words come out exactly as with the full lists; rare names may not. Output: out/uccharan_en/*.ucd, which
build_web.sh picks up. Run scripts/build_web.sh once and scripts/build_uccharan_web.sh first. Needs cargo, node, wordfreq.

  python scripts/build_en_lexicon.py [--also words.txt] [--check text.txt]
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("BUILD_DIR", Path.home() / ".cache/chotu-uccharan-build"))
SOURCE, TARGET = CACHE / "web-en", CACHE / "target-native"
NUMBERS = set("""zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion trillion
oh point first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth
sixteenth seventeenth eighteenth nineteenth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth
hundredth""".split())
PACKS = ("en-us", "kokoro-en-us")


def sh(*cmd, **kw) -> None:
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def update_sums(uccharan: Path) -> None:
    """Write the size and checksum of the two packs into packs.js, which the page checks downloads against."""
    text = (uccharan / "packs.js").read_text()
    for name in PACKS:
        b = (uccharan / f"data/{name}.ucd").read_bytes()
        text, n = re.subn(rf'("{name}": \{{\s*"sha256": ")[0-9a-f]+(",\s*"size": )\d+',
                          lambda m, b=b: f"{m[1]}{hashlib.sha256(b).hexdigest()}{m[2]}{len(b)}", text)
        assert n == 1, name
    (uccharan / "packs.js").write_text(text)


def phonemes(uccharan: Path, lines: list[str]) -> list[str]:
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "in.txt").write_text("\n".join(lines))
        sh("node", ROOT / "scripts/g2p_en.mjs", uccharan, f"{t}/in.txt", f"{t}/out.json")
        return json.loads((Path(t) / "out.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--common", type=int, default=50000)
    ap.add_argument("--whole", type=int, default=12000)
    ap.add_argument("--fallback", type=int, default=30000, help="Most frequent words kept in the second list (CMUdict)")
    ap.add_argument("--also", help="Text file whose words are all kept, such as the English words in Vietnamese text")
    ap.add_argument("--check", help="Text file: report how many words read differently from the full lists")
    args = ap.parse_args()
    from wordfreq import top_n_list

    if not SOURCE.exists():
        sh("git", "clone", "-q", "--depth", "1", "-b", "v1.2.2", "https://github.com/cB-Sigma/uccharan.git", SOURCE)
    sh("git", "-C", SOURCE, "checkout", "-q", "--", ".")
    sh("git", "-C", SOURCE, "apply", ROOT / "web/uccharan_web_en.patch")
    env = {**os.environ, "CARGO_TARGET_DIR": str(TARGET), "RUSTFLAGS": "-Awarnings"}
    sh("cargo", "build", "-q", "--release", cwd=SOURCE / "tools/lexgen", env=env)

    full, small = Path(tempfile.mkdtemp()) / "full", Path(tempfile.mkdtemp()) / "small"
    npm = ROOT / "out/web_npm/node_modules/uccharan"
    for d in (full, small):
        shutil.copytree(npm, d, ignore=shutil.ignore_patterns("data"))
        (d / "data").mkdir()
        (d / "package.json").write_text('{"type":"module"}')
        for f in (ROOT / "out/uccharan_web").glob("uccharan_wasm*"):
            shutil.copy(f, d / "dist")
    for name in PACKS:
        shutil.copy(npm / f"data/{name}.ucd", full / "data")

    also = set(re.findall(r"[a-z'-]+", Path(args.also).read_text().lower())) if args.also else set()
    rank = {w: i for i, w in enumerate(top_n_list("en", 300000, "large"))}

    def place(w: str) -> float:
        w = w.lower()
        if w in also:
            return 0
        if "-" in w:  # Wi-Fi is as common as its rarest part
            return max(place(p) for p in w.split("-") if p) if w.strip("-") else float("inf")
        return rank.get(w, rank.get(re.sub(r"'s$|'", "", w), float("inf")))

    lists = {n: json.loads((SOURCE / f"data/sources/misaki/us_{n}.json").read_text()) for n in ("gold", "silver")}
    words = sorted({w for d in lists.values() for w in d if place(w) < args.common})
    keep = {w for d in lists.values() for w, v in d.items()
            if place(w) < args.whole or len(w) < 3 or w.lower() in NUMBERS or (isinstance(v, dict) and place(w) < args.common)}
    work = Path(tempfile.mkdtemp())
    (work / "data/sources/misaki").mkdir(parents=True)
    (work / "keep.txt").write_text("\n".join(w for w, i in rank.items() if i < args.fallback or w in also) + "\n")
    env["LEXGEN_KEEP"] = str(work / "keep.txt")
    want = phonemes(full, words)
    for _ in range(6):  # leaving a word out can change others that were built from it
        for n, d in lists.items():
            (work / f"data/sources/misaki/us_{n}.json").write_text(json.dumps({w: v for w, v in d.items() if w in keep}))
        sh(TARGET / "release/uccharan-lexgen", "web-en", work, small / "data", env=env, stderr=subprocess.DEVNULL)
        env.pop("LEXGEN_KEEP", None)  # the second list does not change
        update_sums(small)
        wrong = {w for w, a, b in zip(words, want, phonemes(small, words), strict=True) if a != b}
        print(f"{len(keep)} entries kept, {len(wrong)} of {len(words)} common words read differently", flush=True)
        if not wrong:
            break
        keep |= wrong
    out = ROOT / "out/uccharan_en"
    out.mkdir(parents=True, exist_ok=True)
    for name in PACKS:
        b = (small / f"data/{name}.ucd").read_bytes()
        (out / f"{name}.ucd").write_bytes(b)
        print(f"{name}: {len(b):,} bytes, {len(gzip.compress(b, 5)):,} gzipped")
    if args.check:
        lines = Path(args.check).read_text().splitlines()
        total = changed = 0
        for a, b in zip(phonemes(full, lines), phonemes(small, lines), strict=True):
            a, b = a.split(), b.split()
            total += len(a)
            changed += sum(max(j - i, n - m) for op, i, j, m, n in difflib.SequenceMatcher(None, a, b, False).get_opcodes() if op != "equal")
        print(f"{args.check}: {changed} of {total} words read differently ({100 * changed / total:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
