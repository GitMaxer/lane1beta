# Round 07: evidence integrity and finite full-vocabulary diagnostics

Exact baseline 97aa3a3aab1ff2b5baf0ecd2a70e4e447c758b38, CPU PyTorch 2.6.0. No GPU, checkpoints, training launches or model weight changes.

## 1. Physical receipt amplification through malformed metadata

Native trace capture records one boolean winner and grounding receipt per actual clock tick. `observations_to_frozen_replay` previously admitted raw dataclass fields into a historical packing fallback, where tensor slice assignments can broadcast singleton flags and coerce types. Thus forged or corrupted metadata may survive the independent frozen replay validator, even if the feature and row-event OR are otherwise correct.

Reproduction on real `SparselyGatedCorticalMoE` (2 zones ×128, input64, seed19) with actual FF drive and a deliberately silent next tick (local refractory state). Native Mesh final-source count: 128 zonal destinations at tick1, zero at tick2. Two genuine physical frames consumed by actual `CoincidenceLanguageLoop.cortical_features` under `capture_native_observations`. Received metadata: ticks (1,2), winning/grounded (True,False), eventful True. Replace only metadata: winning=(True,), grounded=(True,). Baseline public assembly writes [[True,True]] for both fields; `_prepare` accepts this row as eventful. Replacing tick IDs by (1.0,2.0) or (1,2.5), or booleans by integer flags also coerces them. This is a conversion defect, not evidence that native capture naturally emits malformed rows.

Minimal patch validates metadata in the public assembly function before tensor packing: nonempty tuples, same lengths, exact nonnegative signed-int64 increasing tick IDs, plain bool flags, canonical winning/grounded equivalence and exact eventful OR. Private helper and its historical fallback are unchanged (including legacy benchmark tests). The original capture's grounded field is always equal to winning, because its native validator fails if there is any winner without same-tick cortical support. This validation is a structural consistency guard, not an origin certificate, and a well-shaped forged receipt cannot independently prove native provenance.

## 2. Finite logits and per-row CE, but infinite *reported* mean

At the existing read-only `score_full_vocab` and `raw_scaled_metrics` APIs, per-row finite validation was followed by an unguarded working-dtype mean. Controlled eight-row score matrix: feature x=1; two columns weights [0,1e38] FP32 or [0,1e308] FP64; target column0. Every NLL is finite (log partition centered), margin is finite negative. Baseline nevertheless emits mean NLL=inf, raw/scaled mean NLL=inf, mean margin=-inf. This is sum-before-division overflow, not an incorrect individual score. Both rank-cache modes fail. Extreme boundary, not a G3 normal-range claim.

Minimal patch uses the historical `float(values.mean())` first and only on a nonfinite result scales values by max absolute magnitude to compute the mean without overflow; unrepresentable result still raises. No extra scalar transfer on the ordinary path, since the float conversion already exists. This affects diagnostic reporting only; no optimizer loss, gradient, inference ranking or decoder arithmetic modified.

## 3. Tests and parity

Dedicated file `tests/test_night07_trace_receipt.py`: baseline evidence 9 failed, 1 passed; baseline numerical 4 failed. Final candidate 14/14 passes; focused eight-file gate **118 passed** in 41.49 s, exact ordinary raw receipts:
- Actual native 2-tick eventful + 1-tick silent observations, ragged replay assembly. Full native Cortex owner state SHA, complete batch payload SHA (incl targets, roles, padding, event flags, ticks), prepared output SHA all equal baseline/candidate. No state change from assembly. Byte-identical receipt JSON SHA-256 `44520555447e257cb0d73cb9d9dff5744b89ad3936df427df23f9fe5592f34d4`.
- Ordinary 16×516 read and deterministic 516×50,257 unit-column projector, masked silence positions, chunks4096/8192, cache and replay rank arms. Raw/scale=8 metrics, full-vocabulary CE, top1 and source SHA all byte identical before/after. JSON SHA-256 `7330fdd49604fc6ad7d1ffe80b5a2e5fcc24981381eaad0afc2fcb1d8dca3fe4`. CPU synthetic representative scoring geometry, not G3 language quality/performance.

Commands on exact baseline and candidate checkout:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tests/test_night07_trace_receipt.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tools/probes/night07_metric_parity.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night07_trace_receipt.py tests/test_trace_capture.py tests/test_wave15_capture_batching.py tests/test_trace_frozen_replay.py tests/test_wave34_language_math.py tests/test_trace_role_geometry.py tests/test_wave15_training_math.py tests/test_sll_bulk_objective.py --tb=short
```

Priority: receipt integrity E5 I4 C1 R1 = 15; finite diagnostic mean E5 I2 C1 R1 = 11 (2E+2I−C−2R). Neither patch asserts native language improvement, speedup, or fixes to free-generation control flow. No default scientific mechanisms changed.
