# Round 11 — eliminate one redundant post-tick gate reduction

Exact baseline `faa4ace382e2586f7304dc8d6f8a7d608ce16875`. CPU Torch 2.6.0; no GPU/G3/checkpoint/main/trainer changes, no equations, learning permissions or receipt schema changes.

## Verified gate reuse (E5/I1/C1/R0 = 11)

The actual integrated physical tick previously computed `chem.f_mod()` for raw post-tick gate and immediately recomputed the same value inside `self.modulator_bundle(core)`, which already supplies both `raw_f_mod` and effective `f_mod`. No intervening state mutation. Reuse those two slots from **one** fresh authoritative bundle. Does not skip the final bundle/admission on telemetry-off; changes no chemistry/ablation equation or receipt field.

Observed real 3×32 Flat with telemetry disabled and learning off: f_mod actual invocation count 3→2 per physical tick. New regression plus R09/R10: **39/39 passed**. Initial larger focused suite on the experimental combined candidate 97/97, two dedicated controls passed. Final gate-only [raw parity](round-11-chemperf-parity.json) reproduced identical full receipt bytes after removing the deferred intero component: 6/6 arms, two seeds × awake, actual NREM→REM crossing with metabolic mode calcium_costly and chemistry-off/telemetry-off; three rotating physical routes per arm (18 actual ticks per version) compared exact baseline methods extracted from pinned source, same original owner, exact restored anchor, full state digest and actual output at every tick. SHA256 parity JSON `435ce04fc191cf061cb75c3c2d021a77160d9bf5fd0dca49ef32cbb263c3a585`. No projection.

[Gate timing](round-11-chemperf-gate-timing.json): one actual 16×32 CPU Flat after a native tick, frozen owner, alternating order 32 pairs ×200 repeated calls, one discarded warmup. Old two-gate and new one-bundle paths return exact identical scalar pair and do not change runtime SHA. ON median **56.126→37.150 µs**, paired median 1.511×,32/32 paired wins. OFF median **85.137→60.695 µs**, paired median1.359×,27/32 wins. This isolates only the two-gate receipt block, not full physical tick. Earlier longer-block timings had substantial cloud scheduling noise, reducing block length improves pairing but still no end-to-end or T4 claim. The structural reduction is exactly one fewer standalone f_mod + CPU ATP finite-range reduction/mean for each native tick.

## Deferred interoception experiment (E4/I1/C2/R0 = 8, not promoted)

Actual _observe_cortical_load and _update_interoception both read active CPU zone calcium and spike-rate means before any new physical tick. Sharing same-tick values through an ephemeral local map (never serialization) gives exact native parity, including active/dormant routes. It would leave dormant read-only projections and CUDA computation unchanged. However [measured component timings](round-11-chemperf-deferred-timing.json) of observer+intero+gate on actual frozen frame were noisy and inconsistent across sizes: 4×32, 3 active, paired median 1.290× (7.332→5.545 ms); 16×32, 3 active, paired median 0.516× (3.560→6.107 ms). Eight alternating repetitions×100 calls, exact same-owner full state and gate pairs after each repetition. Wide per-repetition variance and contention preclude speedup claim. **Removed from production candidate**, not generalized as optimal. Standalone [optional experimental patch](round-11-chemperf-deferred.patch) against the final gate-only source, available for later quiet profiling. Apply only to a disposable candidate checkout with `git apply --unidiff-zero docs/research/night-lab-20261227/round-11-chemperf-deferred.patch`, then use probe --bench. No default observation-sharing mechanism added.

## Reproduction

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python tools/probes/nightlab_round11_chemperf.py` (parity); same command with `--gate` (short-block paired operation timing).

`PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests/test_nightlab_round11_chemperf.py tests/test_nightlab_round09_metabolic_admission.py tests/test_nightlab_round10_modulation.py`.
