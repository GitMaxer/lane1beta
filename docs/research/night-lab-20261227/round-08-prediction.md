# Round 08 — predictive readout score integrity (legacy PC path)

Baseline b8313049d89285f1c2289bab0896d6671bea8397. Native module `PredictiveCodingCorticalReadout.score_candidates` is used by Flat only in its ngrams-enabled pathway before fusion at scale 2.2. The unified Mesh default does not depend on these legacy scores. Score integrity findings must not be interpreted as default language recovery or as a G3 runtime failure.

## Source-based reproductions

Actual owner seed42, vocab16, width64, topic=ones, L5=zeros, context(0,1,2). Baseline candidate [1,2] produces {1:-0.1410293877,2:0.03660210967}. Candidate [1.9,2.1] gives **same scores but under float keys1.9,2.1** because indexing columns casts IDs to long while the receipt preserves raw caller keys. A boolean context or candidate silently becomes an integer token; duplicate IDs collapse in the returned dictionary. Complex topic input discards its imaginary part in dtype conversion. Negative IDs fail late as an IndexError rather than admission. Lists of canonical integer IDs are the documented API.

A second numeric boundary: topic all 1e38 in FP32, remaining state ordinary. The unnormalized vector is finite but the L2 norm computation overflows; baseline F.normalize divides by infinity and returns an all-zero apparent state. Scores become {1:0.0,2:0.0}, indistinguishable as reported from legitimate zero evidence. NaN/Inf topic, selected embedding with overflowing norm, or corrupted selected projector column also return nonfinite or false scores rather than rejecting invalid evidence. Not a claim normal seeded checkpoint exhibits such extreme values.

## Minimal corrective boundary

Only the scoring path gains strict validation of raw integer indices (plain Python and NumPy integral scalar IDs, no booleans/floats/tensors), unique candidate identities, range, real tensor state blocks, finite representable L2 denominator and actual scores. Successful output uses the same arithmetic and candidate order. State builder shares the original concatenation via a private helper; its public normalized batch method calls the unchanged F.normalize, with no modification to any training loss, credit, parameter update, or scientific policy. For read-only scoring, explicitly reproduce F.normalize's norm/clamp/expand/divide sequence and retain norm validity. Pack its 0/1 validity into the existing score transfer instead of adding a separate CUDA scalar synchronisation. Legitimate all-zero finite state still returns zeros; empty candidate list still returns {}. Reject extreme unrepresentable state rather than silently pretending it is silence or inventing a normalization.

## Tests

- Baseline dedicated file before two autocast additions: **15 failed / 7 passed**. Candidate dedicated file with autocast additions: **24 tests passed**.
- Final `test_night08_predictive_score.py` + `test_language_review2_fixes.py` **33 passed**, 3.52s, includes existing legacy update rule/shape assertions.
- Separate narrower selector including v19 tests: **26 passed,39 deselected** (before added autocast tests).
- Exact paired parity: actual 256×50,257 predictive readout, four candidate counts 1,8,48,256; all raw score arrays, candidate IDs, owner exported SHA and entire receipt JSON byte-identical across baseline/candidate. SHA `cd0e893dcf1fb14533b3b24548793cca34524f18e9092e0ec23cf00e706b38c9`. Additional independent direct tests cover widths8/64/96, topic float32/64, NumPy ints, CPU autocast BF16/FP16, and exact state neutrality.
- Cost: eight alternating repetitions×300 actual score calls, 48 candidates, native-size legacy projector 256×50,257, 2 CPU threads. Final shared-host timing medians baseline0.28988ms, candidate0.52324ms (1.81× call cost, +0.23336ms). An earlier run of the first implementation measured 0.17231→0.23700ms (+0.06469ms). Variability indicates host-load sensitivity. Not an acceleration, no full-organism or GPU performance claim; CPU cost of additional checks is real. See raw repetitions in adjacent cost JSON.

Commands:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tests/test_night08_predictive_score.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night08_predictive_score.py tests/test_language_review2_fixes.py --tb=short
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tools/probes/night08_predictive_score_bench.py
```

E5 I2 C2 R1 = **10** for score admission and finite evidence (2E+2I−C−2R); lower impact because legacy opt-in path and numeric extremes. No need to prioritize ahead of active Mesh integrity. Additional *deferred* source observation: both local-learning methods have hardcoded 128:192 reverse-projection slices despite configurable d_token; not investigated further and not patched in this prediction-only assignment. No GPU, training launch, checkpoint, main, push or inference-control edits.
