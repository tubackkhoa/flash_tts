# Lessons

Measures are on the 30 `dev` lines unless noted. Newest last.

- 2026-12-28, starting point `vn_clone_B_long.pt`: naturalness 3.60, quality 3.32, char_err 0.004, likeness 0.57,
  buzz 1.14, ripple 2.66. Teacher audio: 3.23, 3.13, 0.020, 1, 1.23, 1.02. The model already beats its teacher on both
  naturalness judges, so those have little left to give; ripple and likeness are the measurable gaps.
- 2026-12-28, `buzz` was picked by checking measures against samples the owner had labelled (`out/listen/re*`): about 4
  to 6 on the buzzy ones, 1 to 2 on the repaired ones. A measure of pitch-rate pulsing ranked them backwards and was dropped.
- 2026-12-28, training without UTMOS (`--w-utmos 0`): naturalness -0.26, quality -0.04, ripple unchanged. Keep the loss.
- 2026-12-28, `--w-spec 5 --w-fm 4`: ripple 2.66 to 2.52, nothing else moved. Going on with `10` and `6` gave 2.55, so
  loss weights level off about 5% below the start. Look elsewhere for ripple, and ask first whether it can be heard.
- 2026-12-28, "the pitch is too flat" was an artefact of tracker errors in the teacher data. Without outliers the range is
  0.156 against 0.159. Remove outliers before comparing pitch.
- 2026-12-28, 3.7% of voiced training frames had a false high pitch (Praat: 73% of them have none).
  `extract_features.py --clean-pitch` brings that to 0.2%; data in `out/vi/clone_b_pitch`. Retrained models, with a control
  on the old data: `runs/harness/2026-12-28-pitch` (e1 fixed, e2 control). The owner has not listened yet, and
  `tuning.final` has not been run.
- 2026-12-28, size is not the limit. Predictor with separate weights per loop (`training/widen.py`): 0.45M / 1.23M / 1.51M
  weights gave spectrum error 15.57 / 15.55 / 15.56 on unseen lines, while training error fell faster. A wider vocoder
  (mid 360, head 128) changed nothing either, after 400 steps. That holds for training on
  averaged spectrum targets only; see the joint runs below, where the larger predictor does help.
- 2026-12-28, train the predictor with `train.py --stage 3` (encoder too), not `--stage 2`: 15.63 to 15.57 at the same size.
- 2026-12-28, ripple comes from the vocoder's harmonic correction filter below 500 Hz, not from creak or breath noise.
  Cutting the filter there hurts naturalness (-0.3 to -0.5). Training 400 steps with `--w-ripple 30` works: 2.66 to 1.66.
- 2026-12-28, candidate `runs/bigger/v_ripple` (clean pitch data + stage 3 predictor + `--w-ripple 30`), final 75 lines:
  ripple 2.72 to 1.57, naturalness 3.63 to 3.67, the rest within noise, same size. These final lines are now used for it.
  Pairs for the owner: `out/listen/ripple*`. Not heard yet, so nothing in `out/keep` or the web model was replaced.
- 2026-12-28, the owner listened to `out/listen/ripple*` and prefers B (`v_ripple`), so lower ripple can be heard. Kept as `out/keep/vn_clone_B_smooth.pt`; the web model is still the old one.
- 2026-12-28, 1500 more steps from B (`runs/bigger/v_long`), 75 fresh lines: naturalness 3.73 to 3.78, ripple 1.64 to 1.72,
  rest unchanged. Not a clear win, so B was deployed to `out/web` (old build: `out/web_backup_2026-12-28`). The test lines
  are now all used; make new ones for the next final check. Stage 3 also moves durations: B reads about 5% faster than before.
  `runs/bigger/webcheck/drive.mjs` speaks lines through the real page in Chrome. The native engine still has the old voice.
- 2026-12-28, joint training on finished sound (`train_vocoder.py` without `--freeze-predictor`), 800 steps, predictor at
  lr 1e-4 with its encoder: every size broke words (char_err 0.001 to 0.045-0.066) and training error rose. Too fast.
  The larger predictor (`--dec-layers 4`, 1.23M) still beat the same-size control on all six; a wider vocoder lost 0.9 naturalness.
- 2026-12-28, the fix is `--freeze-encoder --lr-pred-mult 0.2 --w-pred 1` (400 steps): words stay clear. Larger against
  same-size: quality +0.039 +-0.014, ripple -0.19 +-0.10, rest within noise. Small but real on dev; not yet heard or checked on new lines.
- `out/vi/test2` holds 60 new lines for the next final check. Its wavs are only voice references: they say other words.
- 2026-12-28, larger model `runs/joint/big_m20` against B on the 60 `test2` lines (now used): quality +0.011 +-0.007, ripple -0.14 +-0.09,
  naturalness +0.025 +-0.013, all within noise, so the dev gain was not confirmed. Export int8-min 1.80 MB against 1.00.
  Pairs for the owner: `out/listen/size*`. A 2000-step run was stopped at the owner's request; they want to listen first, no
  more training or new recordings for now. B stays in the web build.
- 2026-12-28, the owner listened to C (`big_m20`) and finds it no better. Keep B; do not enlarge the model on this data.
- 2026-12-29, the project was renamed from Chotu-TTS to Dora-TTS and then to Flash-TTS (package `flash_tts`, env `FLASH_TUNE_*`). Older exports keep the `chotu_` or `dora_` prefix.
- 2026-12-29, speaking controls (`export_onnx.py --controls`), no retraining, 60 `test2` lines: defaults give the same samples as before.
  char_err 0.008 as is, 0.008 at speed 0.8, 0.025 at 1.25, 0.013 at +3 semitones, 0.009 at -3. +3 costs about 0.15 naturalness.
  Pass `--pitch-center 115.7` for this voice, or a changed pitch range also moves the pitch by 1.5 semitones.
- 2026-12-29, loudspeaker tuning (`inference/speaker.py`) on a simulated small speaker (400 Hz resonance, travel limit) with pink noise at
  0 dB: char_err 0.275 when just louder, 0.130 `small`, 0.085 `noisy`; 0.141 and 0.135 at equal loudness. No change in quiet. Not tried on a real speaker.
- 2026-12-31, 4-bit weights (`training/quant4.py`, groups of 32), 60 new lines `out/vi/test3` (now used): rounding alone took ripple from 1.63 to 3.44
  and naturalness from 3.67 to 3.47. After 800 vocoder steps held at 4 bits: naturalness 3.65, ripple 2.20, buzz and char_err as before; in the web
  engine 3.64 and 2.22. File 476 KB against 891 KB. Kept as `out/keep/vn_clone_B_4bit.pt`; the page offers it as a second model.
- 2026-12-31, raising the pitch on those lines costs naturalness (+2: -0.10, +3: -0.12 to -0.15) and `buzz` does not drop, though the owner hears less buzz.
- 2026-12-31, a 4.3M predictor from scratch overfits 9.8 hours of speech: held-out error is lowest near step 7000 and rises after. Use a short schedule.
- 2026-12-31, 5M model (4.3M predictor from scratch, best short schedule, B's vocoder widened to 0.74M and trained 3000 steps) against B on `test3`:
  naturalness +0.064 +-0.020, ripple +0.23 +-0.09 (worse), rest within noise, for about 6 times the size and 2/3 of the speed. The gain may come from
  the extra vocoder steps, not the size. The owner dropped it. Do not enlarge the model on this data.
- 2026-12-31, half the decoder's feed-forward width (`dec_ffn_mult: 1`), taught to copy B's outputs for 5000 steps with the encoder kept: level with B on all six
  measures, 812 KB against 891 KB at 8 bits, about 16% faster in the web engine.
- 2026-12-31, smaller 4-bit models on `test3`, against B: predictor from `training/shrink.py --int4`, then 1500-2000 steps of `quant4.py train_vocoder.py` with that predictor in front.
  Half feed-forward (432 KB): naturalness +0.004, ripple +0.02, char_err +0.004 (slightly worse), rest level. 2 decoder passes, quarter feed-forward, vocoder hidden 80
  (319 KB, twice as fast in the web engine): naturalness -0.065 +-0.017, rest within noise. 3 passes (321 KB): naturalness level, char_err +0.006 worse.
  Parts trained apart and then joined lose 0.12 naturalness: always finish with the joint vocoder run. Cutting the vocoder blocks from 240 to 80 without any training costs only 0.05.
  Kept as `out/keep/vn_clone_C_{8bit,4bit,4bit_fast}.pt`; the page offers the 8-bit and the fast one (the user preferred the fast one to the 432 KB one by ear).
- 2026-12-31, the engine's int8 kernel is slower than its fp32 one in plain Wasm SIMD (82 against 95 times real time); 8-bit files now run in fp32 there.
- 2027-01-01, English model in the owner's voice (5.8 h: Kokoro `am_michael` converted by Chatterbox-nano's S3Gen, 70% conversation). Conversion keeps the timing, so use Kokoro's own
  phoneme durations; `align_phonemes.py` collapses on English. Batched conversion left a loud burst at the end of clips until the padding was left alone and the end trimmed.
  60 unseen lines: large model naturalness 4.430, 0.1% errors; `shrink.py --ffn-mult 0.5 --loops 2 --int4` + vocoder 80 + 2000 joint 4-bit steps (296 KB gzipped): 4.392, 0.1%, ripple 1.99 against 2.27.
  Kept as `out/keep/en_clone_4bit_fast.pt`. Check `latent` in the log: the hidden channel to the vocoder had shrunk to zero in stage 3 and had to be refitted.
- 2027-01-01, page downloads, gzipped: phonemizer 347 to 264 KB (`opt-level = "z"`, two rare name lists out; same phonemes on all compared lines), English word lists 2.2 to 0.5 MB,
  and British English (0.6 MB) no longer fetched: the package asked for it because Vietnamese uses Latin letters.
- 2027-01-01, iPhone: Web Audio is silent when the ring switch is off. Set `navigator.audioSession.type = "playback"` before playing ("play-and-record" when the page also listens).
- 2027-01-02, web engine: the last scalar loops in SIMD (attention four keys at a time, glottal pulse as four stretches side by side, FFT of real data at half size) give 1.1 times the speed;
  fused multiply-add (relaxed SIMD) on top gives 1.4 times (4-bit 192 to 267, 8-bit 111 to 155 times real time in Node on the Mac). Same sound (over 75 dB on single sentences).
  Safari has no relaxed SIMD, so the page picks one of two engine files. The int8 kernel was also slower than fp32 with relaxed SIMD on the 8-bit model, and is gone from the Wasm build.
