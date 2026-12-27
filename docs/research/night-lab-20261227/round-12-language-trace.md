# Round 12 — complete native speech capture, exact formatting

Base `1c4a760c7f26fe6581be765cecfebda326ebfb00`. CPU synthetic actual Flat owners, torch2.6.0, single thread per benchmark, concurrent Night Lab. No production checkpoint, live learning, trainer, main, GPU or language-quality measurement.

## Retained: long receipt count formatter (E5 I2 C1 R1 = 11)

`capture_native_replay_cases` previously issued a per-tick conversion, reduction and increment twice for every requested physical zone receipt. Format already-owned CPU bool raster/exposure into exactly the same integer histograms in batches of at most 64 frames and 4 MiB bool raster cells. No sampling, no change to receipt rows or physical validation, no mutation or alias to input storage. Short receipts (<32 frames) retain original loop; heterogeneous/noncanonical records fall back to original loop (shape errors still raised). Mixed widths flush and start a new chunk. Accumulation is long integer, bounded by existing capture limits. Existing capture admission, physical ticks and score arithmetic unchanged.

Two paired timing studies:
- Actual 3×128 physical windows, fixed complete receipt, alternated reference vs candidate 4×5 per geometry (long 64-tick 6×12). Raw complete results/state/features/captured scores match on identical owner. Formatter-only packed/reference ratios: 3 ticks **0.55×**, 6 **0.53×**, 17 **0.33×** (not adopted); 64 **2.10×** (1.513→0.720ms).
- Separate actual 64-tick physical receipt formatter-only sweep, 6×20 reps, timings of prefixes explicitly not admitted as full physical captures. Packed at 64 frames **2.69×** (0.718→0.267ms). NumPy control 0.313ms; no added production NumPy dependency. Short prefix result noisy and nonuniform; threshold 32 conservatively excludes small windows. No end-to-end speed claim; allocation peak and G3/GPU are unmeasured.

## Rejected optimization: structural destination support hoist (E5 I1 C1 R1 = 9)

A same-dwell immutable Mesh permits hoisting target index cast, positive weights and destination arange to the first eventful physical frame, without changing contribution sums or structural predicates. Actual 3/6/17/64-tick timing ratios **1.02×, 2.03×, 0.93×, 0.70×**; variable concurrent CPU load and sparse winners (1/2/6/22) give no reliable benefit. The implementation is retained only in the probe, production validator remains byte-identical to base. Invalid activity, unsupported actual winner, bad targets and negative weight reproduce original exception and exact unchanged state. Capturing predictions in this diagnostic arm had identical feature, score, raw state and observation digests, including strict destination verification, but no robust end-to-end speed claim.

## Whole native capture fidelity

Actual native `capture_native_replay_cases` twice on one owner, one saved exact anchor, 2 complete cases with EOS, 6 positions, all 6 eventful, 40 physical ticks including 4 prefill, 36 physical zone frames. Strict destination support on, both using identical original support validator. Exact same batch and complete receipt content (only measured wall-clock field excluded, explicitly): zone exposure [36,36], spiking [12,12].

- Raw aggregate anchor and restored: `8632c27ae75a0f09cf642dee42a6d39c31cbe3017bcf2b60a41e86bf734f5478`
- Batch: `95067ecdce2b6dbf44823fe124ed7320e4ace87e6f2222c7292959cf8da80f3e`
- Complete non-timing receipt: `afcf9918e58c1e1ee526e5bc7dded29357e30685dde42c57b78f754472e0aee6`
- Physical zone evidence: `9a35ff2723b25ed3120b0437bd230f5424b55021c5f838f41a116059e5b2c8f1`

All per-frame tensors continue to have independent owned storage; tests mutate a returned frame's exposure/spikes/afferents/router buffer and assert that another capture and the organism remain unchanged. No clone is removed: existing `detach().cpu().clone()` includes an extra copy for a non-CPU owner, but replacing with cross-device copy is not adopted without GPU stride/content/ownership proof. `_zone_frame_rows_batch` stack+per-row clone is intentional independent-storage contract. No caching of untrusted physical receipts and no compression/sampling.

Artifacts: `round-12-language-trace-evidence.json` includes raw timing series (outliers preserved), both arms' exact raw state, outputs, receipts and full native hashes. SHA256 `f0eb9453520e14f6d19ba83c3bdbca96033091ce0a7410f9d4333a6a021f25b1`. Reproduce with `PYTHONPATH=$PWD:$PWD/tests /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round12_language_capture.py --dwell 3 6 17 --reps 4 --iterations 5`, separate `--dwell 64 --reps 6 --iterations 12` and `--counts-only`.

Tests: dedicated `test_nightlab_12_capture_format.py` exercises complete actual native capture, independent row storage, malformed support gates and no-state mutation; count 0/1/65/129, short-path selection, mixed/fallback error parity. Supplemental original capture batching, trace capture and RFNL rollback. No changed runtime-state schema.

Final results: 35/35 candidate across 10 dedicated +25 original tests; 11/11 dedicated after additional threshold/fallback test. Detached baseline original suite 25/25. Initial negative fixture incorrectly chose a silent last frame; fixed to select an actual native winner. Initial shared test-order run had one RFNL mismatch, clean rerun with isolated temp and restored test RNG passed; detached single test and baseline suite also passed. No failure hidden in final results.
