# Round 02 physical owner — condition-number guard for calcium conservation

Base: `29cdbde601925be3d0eb444c9323f4ad04b4f243`; CPU PyTorch 2.6.0, Python 3.12. Research branch candidate, no GPU/G3/trainer/checkpoint/default chemistry or anatomy mutation. This investigates an exceptional numerical defect, not cognition or a new training mechanism.

## Falsifiable hypothesis

In a spike-free, refractory-suppressed interval, for the same held calcium clearance scale `k` and lifetime `τ`, the calcium survivor must equal `C0·exp(-k·dt/τ)` and agree with the existing passive idle projection. A spike emits **once** at the established comparator and adds 1 after the physical clearance. The existing active implementation forms `R=C0·exp(-dt/τ)`, `P=R·(-expm1(-(k−1)dt/τ))`, and subtracts `R−P`; this becomes ill-conditioned as `P≈R` even when the true survivor remains representable.

### Native reproduction

24 direct pool cases (B=1/3, FP32/64; 6 elapsed/tau/clearance combinations) used **actual** `USNeuronPool.step`, not an artificial scalar equation. Initial Ca=3, refractory=1, strong soma input 120, no stochastic noise. All raw suprathreshold cells qualified for refractory expiry; no actual spike fired, and refractory counter reached 0. Baseline examples:

| dt | tau | k | dtype | Baseline actual survivor | Analytic / idle projection | Relative error |
|---:|---:|---:|---|---:|---:|---:|
| 1 | .2 | 8 | FP32 | 0 | 1.2745062766e-17 | 100% |
| 1 | .2 | 8 | FP64 | 1.3877787808e-17 | 1.2745062766e-17 | 8.8876% |
| 1 | .3 | 8 | FP32 | 0 | 7.8692813090e-12 | 100% |
| 10 | 1 | 8 | FP64 | 0 | 5.4145541635e-35 | 100% |
| 1 | .2 | 4 | FP32 | 5.5879354477e-09 | 6.1834608673e-09 | 9.6309% |

Observed both active zones of a real reduced Flat `life.tick`, seed83, forced NREM in `scco_metabolic_mode='calcium'` with accelerated per-zone tau=.2, refractory=1 and Ca=3: actual context clearance=8, no spikes, chemistry tick1, both zones Ca=0 rather than representable 1.274506e-17. This fixture intentionally accelerates tau to reveal the edge; it is **not** evidence of this failure on normal tau=400 or a G3 checkpoint.

A related passive overflow defect: `dt=1e308, τ=1e308, k=8` in FP64 read-only projection produces zero with the old multiply-before-divide formula because `dt*k=inf`, although the true quotient is 8. The new projection and idle advance preserve actual `3*exp(-8)` without overflow.

## Candidate

Keep ordinary arithmetic and original pump removal receipt. When the subtraction amplification `exp((k−1)dt/τ)` reaches `1/sqrt(eps)` in the actual subtraction dtype, evaluate the survivor directly in its eventual output dtype (`promote_types(ca.dtype, spikes.dtype)`) before adding the genuine spike. For the common FP32/64 branch the pump removal receipt is bitwise unchanged; a restored half-precision prior trace computes exceptional branch pump work in the promoted owner precision. The range of strong-clearance values triggering the branch is explicit and dtype-specific; no new model parameters. For elapsed-time scaling only when the intermediate multiply overflows, divide first, preserving original usual arithmetic otherwise. This does not claim correction for all possible regulator states or every representable subnormal product when Python exp itself underflows.

### Result

Matrix baseline max relative error 1.0, candidate max 3.8913e-8, across all 24 cases. All existing physical spike counts, expiry counts, post refractory values and FP32/64 pump receipts exactly matched baseline. The new native integrated NREM regression preserves positive analytic Ca in both active zones, zero spikes, tick1; no new tick or coupling. Reduced precision prior calcium cases explicitly preserve residual in the promoted FP32 output without claiming full half-precision kernel compatibility. Strong-clearance actual spiking control checks one late increment. Negative baseline fixture verified. Data: [round-02-calcium-evidence.json](round-02-calcium-evidence.json).

## Validation and limits

- 17 new parameterized regression cases; selected suite `tests/test_night02_calcium_conservation.py`, `tests/test_calcium_metabolic.py`, `tests/test_v20_metabolic_i07_regressions.py`, `tests/test_dwell_refractory_continuation.py`, `tests/test_wave40_physics_event_admission.py`: **110 passed, 5 deselected, 15 subtests passed**. Initial full targeted gate 110 passed/5 failed; same five individually reproduced on a pristine `29cdbde` checkout: four missing legacy `reports/speech/SPEECH-004/run_experiment.py` and one uninitialized legacy neuromodulatory reference. No new failure hidden; same five explicitly deselected on rerun.
- 72 paired actual reduced 2×32 Flat ordinary native ticks (3 modes off/calcium/calcium_costly ×24; NREM requested after 12), plus 3 initial state SHA, each tick state/expiry receipt/spike SHA. Byte-exact stdout receipt digest `b7621ebf9f60f2c558c647fb62c309f0a53ea25244d312331fda0691c4ce13b0` for baseline and candidate. No projected fields. Repro: `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round02_calcium.py --parity`. Without --parity, reproduce the matrix.
- No G3/T4 evidence, no claims of useful generation or measured performance improvement. The ordinary active case retains the familiar rounded subtraction; the exceptional cancellation guard intentionally does not pursue small ubiquitous rounding differences. Dormant-zone biological ATP pump accounting and actual frequency of strong clearance remain independent questions.

## Ranking

E=5 (native and numerical proof), I=2 (rare configuration, no G3 occurrence established), C=1 (small conditioned correction), R=1 (normal paired parity, experimental extreme branch). Score 11. Verified research candidate for later review, not a change to the G3/pinned trainer source.
