# Round 10 — signed batch eligibility and sparse projection boundary

Exact baseline 801dbae4789897b401818626866c82b080418c0c; CPU PyTorch 2.6.0. Focus actual matrix credit and gate semantics, not temporal synaptic law.

## Signed aggregate cancellation was mistaken for a quiet physical batch

A quiet shortcut in `GenesisSynapse.learn` evaluates only the maximum absolute *batch-mean* pre trace and error. In legacy standalone mode, if both means are <1e-6 the owner follows quiet elapsed-time aging and skips matched-example matrix eligibility. Signed nonzero events may cancel exactly in the means yet supply nonzero contact credit via the existing batch matrix product. Input vectors can be signed; positive and negative error is explicitly part of the rule. The integrated externally-clocked path already proceeds even when the shortcut predicate is true (no early legacy return).

Actual 3-pre × 2-post synapse, seed7, density1, initial z_pre=0, two examples:
- pre rows (1,-.5,.2), (-1,.5,-.2)
- error rows (1,-.5), (-1,.5)
- posts all ones, f_mod=.4, ACh default .5.
- Both raw means zero. Within-example credit of current rule with .6 pre factor and .75 eligibility factor is [[.45,-.225,.09],[-.225,.1125,-.045]].
- **Baseline standalone:** eligibility all zero, tag reference not ready, dw_mean=0. **Baseline external:** expected six nonzero eligibility entries.
- Real PDSR drive (no fake gate), first row's post block open and second row's closed. Same raw means, exactly half expected credit from first example. Baseline standalone loses it; external correct.

Minimal patch: for B>1 test the already computed per-sample pre-trace/error maxima for quietness. Retain the exact old singleton path, same 1e-6 threshold, same number of host scalar reads, existing outer-product/chemical/temporal update and external clock ownership. True quiet B>1 still takes the existing silence shortcut. Only previously falsely classified quiet batches reach their already-defined matrix rule. No claim of independent batched organism support (standalone synapse supports batch). No speed claim: batch reduction takes a larger input than aggregate reduction; B1 ordinary unchanged.

## Independent tests and exact ordinary parity

- Dedicated baseline 2 failures (both legacy forms), 3 passes. Dedicated candidate **5/5**. Includes native external controls and true quiet.
- Focused five-file gate **104 passed in 6.31 s**.
- Ordinary 24 actual learn calls: external/legacy × B1/B3 × 6 steps with silent start, mixed signed errors, nonnegative events, alternating real PDSR gate and no gate. Complete raw synapse-state SHA and full SynOut receipt SHA at each step exactly identical before/after (**48/48**, no exclusions). JSON artifact byte SHA-256 `cfa2964ce26fc45a8d20b7b7b2d45771ce0662a8fd83cd887506ca8a7cc5dc98`.

Commands, exact baseline or candidate checkout:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. /tmp/nightlab-cpu/bin/python tests/test_night10_synapse_matrix.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night10_synapse_matrix.py tests/test_v2_synaptic_transmission_audit.py tests/test_pdsr_projection.py tests/test_v20_cortical_clock.py tests/test_wave36_physics_integrity.py --tb=short
```

Priority E5 I3 C1 R1 = 13 (2E+2I−C−2R): direct loss of real matrix credit in a supported standalone batch operation; integrated clock already correct; no G3 occurrence claim.

## Deferred observation: PDSR closed-gate multiplication can leak NaNs

Actual 4×4 synapse, valid positive weight1 (declared bound0..2), finite input rows all 1e38, all apical blocks closed. Native telemetry-on path short-circuits and delivers exact zero. Telemetry-off computes the overflowing dense projection, then masks with multiplication: inf × 0 = NaN despite every gate closed. For ordinary negative finite input, telemetry-off multiplication may also deliver signed -0 while telemetry-on allocates +0. The sign difference means merely replacing multiplication with an unconditional positive-zero where is **not** byte parity with ordinary baseline.

This is reproducible with `tools/probes/night10_sparse_gate_boundary.py`, adjacent JSON. No default forward-path change in this round: proposed later candidate should produce silenced closed rows while preserving ordinary finite/signed-zero output (e.g. conditional signed zero using copysign for closure), separately validate opened-row finite output, quantify CPU/GPU hot-path dispatch cost, and verify exact physical receipts. This controlled extreme is not proof of G3 occurrence. E4 I3 C3 R2 = 7; defer until validation/benchmark. No GPU, checkpoints, main, push, external trainer or training launch.
