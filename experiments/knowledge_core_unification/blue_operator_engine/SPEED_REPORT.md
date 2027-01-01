# BLUE — actual single-tick cost and empirical latency preference

Two fresh real Flat owner seeds 12161/12163, PyTorch 2.9.1+cpu,
exact HMT14 integrated blob 644ca0a5cdceb30d2744518e03688272de9d9a60.
5 arms ×3 shuffled repetitions ×40 true `_single_tick_cortical_step`
per seed = **1200 physical clock increments**, each increment verified,
both exact rollback. First 8 samples per repetition excluded for timing
(96 per arm/seed). Source C+ZAP bank constructed from same synthetic
conditional panel with real native BPE/SDR; same token IDs between seeds
but different input hash/owner seed. No GPU. Installed candidate bank
73,072 bytes (all four plans including common selector), stock different.
No language learning or full generation in this measurement.

| Arm | Reader µs 12161 | Total tick+read ms 12161 | Reader µs 12163 | Total tick+read ms 12163 |
|---|---:|---:|---:|---:|
|stock|6.1|8.159|6.8|10.599|
|original|428.5|8.887|440.7|9.407|
|tensor|455.5|8.387|563.1|9.591|
|phasor|541.3|9.537|538.4|9.001|
|hybrid|553.4|8.581|815.9|11.174|

Measured reader includes immutable geometry, selector and resonance
transport. Total includes actual physical tick. Timing variance and
concurrent CPU load mean differences of fractions of milliseconds do
not establish total-tick ranking. Reader rank is more informative:
fixed primitive count often prefers phasor over original, actual reader
latency does not. No claim measured energy; no GPU/Loihi measurement.

`calibrate_latency.py`: predeclared FIT owner 12161, held 12163 (same
lexical panel) 384 observations each, no HELD outcomes to fit.
Reference median abs error of scalar work count→latency 307.0µs;
per-plan FIT median 82.4µs; nonnegative separate term regression 84.2µs
(diagnostic post-choice only, highly collinear features, coefficients
**not** causal per-operation cost). FIT p90 exceeded in 33.1% held:
not a valid deterministic latency cap. Use arithmetic budget hard,
empirical latency cost optional statistical preference, recalibrate by
platform; not a native quality proof. 
Receipts: native_evidence_speed_12161_12163.json.xz,
native_evidence_speed_source_12161_12163.json.xz (source captured while
speed process active, file mtimes predate launch; not a pre-run signed
source snapshot), latency_calibration_summary.json.
Reproduce with HMT14 runtime on import path before repo checkout,
exact GPT2 assets and CPU thread cap:
```sh
python -m experiments.knowledge_core_unification.blue_operator_engine.native_operator_speed --assets <assets> --out <raw-json>
python -m experiments.knowledge_core_unification.blue_operator_engine.calibrate_latency --receipt <raw-json> --out <summary>
```
