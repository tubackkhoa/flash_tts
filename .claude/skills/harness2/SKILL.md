---
name: harness2
description: Improve the Flash-TTS voice with measured experiments and carry the lessons forward, following Google's Harness² method (propose, probe, compose, reflect). Use when asked to optimize, tune or improve the TTS model or its sound quality in this repository, or to continue or explain such a run.
---
# Tune the voice, and get better at tuning it

Model size, streaming and speed are fixed: `tuning/tune` only changes training settings within limits.
The owner's order: natural reading without buzz first, likeness to the speaker second, words as clear as now.

1. **Read** `lessons.md` beside this file. Do not repeat what it already settled.
2. **Name one goal and one measure** (see the top of `tuning/measure.py` for what each means).
3. **Set up a run**: `export FLASH_TUNE_RUN=$PWD/runs/harness/<date>-<goal> FLASH_TUNE_BUDGET=4`, then `tuning/tune status`.
4. **Propose two different ideas**: one general (balance of the losses), one aimed at the goal. Write down what you expect.
5. **Probe** both from `current` with `tuning/tune run --why "..."`, 5 minutes each, in the background, one at a time.
6. **Compose**: combine only what the two probes showed to help, and run it. If neither helped, say so and
   test the opposite of the clearest result instead.
7. **Check once** with `.local/harness-venv/bin/python -m tuning.final $FLASH_TUNE_RUN eN`. Never tune on these lines.
8. **Reflect**: add to `lessons.md` what was tried, the numbers and what they mean, failures included. Fix any older
   lesson the new numbers contradict. Change this file when a step itself wasted time or misled you.

`within noise` is not progress. `naturalness` is also a training loss, so believe it only when `quality` agrees.
Never recommend a model whose `char_err` or `buzz` is WORSE; keeping the current one is a fine result.
Numbers cannot replace listening: put pairs of the same line in `out/listen/` and ask the owner. Do not replace
`out/keep/*.pt` or the web model until the owner has listened and agrees.

`python -m tuning.run` runs the same loop unattended with Google's own code. It costs 4 agent sessions per goal
from the owner's Claude quota, so use it only when asked.
