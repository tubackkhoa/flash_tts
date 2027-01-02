#!/usr/bin/env bash
# Assemble the static web tester into out/web from a scripts/export_ctts.py directory.
# Usage: scripts/build_web.sh DIR8 [DIR4 [EN8 EN4]]   (an 8-bit export, then optionally a fast 4-bit one, and the same two in English)
# Run scripts/build_engine_web.sh first.
# Uses the Vietnamese + English phonemizer from scripts/build_uccharan_web.sh when out/uccharan_web exists,
# and the short English word lists from scripts/build_en_lexicon.py when out/uccharan_en exists.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
EXPORT="${1:?export directory}"; SITE="${SITE:-out/web}"; OUT=$SITE/new; NPM=out/web_npm; UCC=1.2.2
[ -f out/engine_web/flash_engine_fma.wasm ] || { echo "run scripts/build_engine_web.sh first" >&2; exit 1; }
if [ ! -d $NPM/node_modules/uccharan ]; then
  mkdir -p $NPM && (cd $NPM && npm init -y >/dev/null && npm install --silent --ignore-scripts uccharan@$UCC)
fi
rm -rf $SITE; mkdir -p $OUT/model $OUT/vendor/engine $OUT/vendor/uccharan/{dist,data}
cp web/*.js $OUT/
cp out/engine_web/{flash_engine{,_fma}.{mjs,wasm},chotu_wasm.js} $OUT/vendor/engine/
U=$NPM/node_modules/uccharan
cp $U/{index.js,packs.js,LICENSE,NOTICE} $OUT/vendor/uccharan/
# Vietnamese text has Latin letters, so the package fetches British English (0.6 MB) for it; the page reads English words itself.
sed -i.bak 's/^const LATIN = new Set(\[/&"vi", "vi-vn-x-south", /' $OUT/vendor/uccharan/index.js && rm $OUT/vendor/uccharan/index.js.bak
grep -q 'new Set(\["vi"' $OUT/vendor/uccharan/index.js
cp $U/dist/uccharan_wasm.js $U/dist/uccharan_wasm_bg.wasm $OUT/vendor/uccharan/dist/
if [ -d out/uccharan_web ]; then cp out/uccharan_web/uccharan_wasm{.js,_bg.wasm} $OUT/vendor/uccharan/dist/; fi
cp $U/data/{en-us,kokoro-en-us}.ucd $OUT/vendor/uccharan/data/
if [ -d out/uccharan_en ]; then
  cp out/uccharan_en/*.ucd $OUT/vendor/uccharan/data/
  python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "scripts"); from build_en_lexicon import update_sums; update_sums(Path(sys.argv[1]))' $OUT/vendor/uccharan
fi
cp "$EXPORT/vocab.json" $OUT/model/
python3 - $OUT/model "$@" <<'PY'
import json, shutil, sys, zlib
from pathlib import Path
out, exports = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:4]]
english = [Path(p) for p in sys.argv[4:6]]
LABELS = {"vn_trucly": "Trúc Ly (nữ, Bắc)", "vn_minhquan": "Minh Quân (nam, Bắc)",
          "vs_thuydung": "Thùy Dung (nữ, Nam)", "vs_adam": "Adam (nam, Nam)", "vn_clone": "Giọng Hà Nội"}
src = exports[0] / "voices"
bins = sorted(src.glob("v[ns]_*.bin"))
if not bins:  # four-voice checkpoints without names: rows are in training order
    bins = [f for f in (src / f"voice_{i}.bin" for i in range(4)) if f.exists()]
assert bins, f"no Vietnamese voices in {src}"
models = []


def add(folder, label, bits, export, **more):
    (out / folder / "voices").mkdir(parents=True)
    shutil.copy(export / f"chotu_v0_3_int{bits}.ctts", out / folder / "model.ctts")
    # GitHub Pages sends files gzipped (level 5): show what is really downloaded
    size = len(zlib.compress((out / folder / "model.ctts").read_bytes(), 5))
    models.append({"id": folder, "label": label, "download": size, **more})


for row in zip(["full", "fast"], ["Hay nhất, 8 bit", "Siêu nhanh, 4 bit"], [8, 4], exports):
    add(*row)
models.reverse()
for folder, label, bits, export in zip(["en", "en_full"], ["Siêu nhanh, 4 bit", "Hay nhất, 8 bit"], [4, 8], english[::-1]):
    voice = next((export / "voices").glob("en_*.bin"))  # the one English voice, which only fits this model
    add(folder, label, bits, export, lang="en", voice=voice.stem)
    shutil.copy(voice, out / folder / "voices" / voice.name)
# The first model of a language is its default: the fast 4-bit one when there is one.
(out / "models.json").write_text(json.dumps(models, ensure_ascii=False))
voices = []
for i, f in enumerate(bins):
    vid = f.stem if f.stem in LABELS else list(LABELS)[i]
    for folder, export in zip(["full", "fast"], exports):  # a voice file only fits the model it was exported with
        shutil.copy(export / "voices" / f.name, out / folder / "voices" / f"{vid}.bin")
    voices.append({"id": vid, "label": LABELS[vid]})
(out / "voices.json").write_text(json.dumps(voices, ensure_ascii=False))
PY
echo '{"type":"module"}' > $OUT/package.json  # lets node run the phonemizer check
cp LICENSE $OUT/; cp web/THIRD_PARTY.txt $OUT/
# Name the folder after its contents: a new release has new addresses, so no browser cache can hold it back.
V=$(cd $OUT && { find . -type f | LC_ALL=C sort | xargs shasum -a 256; cat "$OLDPWD/web/index.html"; } | shasum -a 256 | cut -c1-10)
mv $OUT "$SITE/$V"
sed "s/__VERSION__/$V/" web/index.html > $SITE/index.html
echo "\"$V\"" > $SITE/version.json
cp LICENSE $SITE/; touch $SITE/.nojekyll
echo "$V $(du -sh $SITE | cut -f1)"
