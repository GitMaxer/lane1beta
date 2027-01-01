# BLUE — actual response geometry localization (offline held source)

Uses **the same** chart receipts 13217/13219 (5,424 actual ticks already
counted, **0 new ticks**). Source identity disjoint FIT48/CAL32/HELD32
within each owner. Raw `sent_input`, actual cortical `router_input`,
actual Mesh trace 4×128 and L5 read vectors. No reconstructed missing
telemetry and no lexical targets. Fit mean subtraction is frozen from FIT,
effective rank = (sum singular energies)^2 / sum squared singular energies
on HELD. Centering against FIT mean (not HELD mean) can yield rank 32
with 32 samples. Thus report effective rank rather than over-interpreting
raw numerical ranks. Correlation is between off-diagonal entries of
centered normalized source and response Gram on HELD.

| Stage | effective rank 13217 / 13219 | held variation fraction | source Gram correlation |
|---|---:|---:|---:|
|sent 64D|7.74 / 6.81|1.032 / 1.017|1 / 1|
|actual router trace|8.36 / 6.64|1.032 / 1.022|.952 / .948|
|actual Mesh trace|3.60 / 4.47|.0263 / .0211|.250 / .261|
|native L5 64D|2.27 / 1.26|.0468 / .0015|.212 / .335|

Mesh tick 1 entirely silent 32/32 held both owners; ticks 2–4 have
source variation only ~2–3% of raw norm, overwhelmingly common mode.
Mesh AB/BA transformed response is still physically distinct at every
HELD source in ticks2–4 (32/32 per owner), but raw distinction does not
establish usable geometric code. Earlier actual chart refusal is supported
by source-specific low-rank contraction from router → Mesh → L5, not
merely loss of raw input phase amplitude. This is observational localization
under a particular fixed owner and stimulus fixture, not a causal
proof about specific synapses/chemistry or unique bottleneck.

Detached ridge probe predicts the original 64D source from each physical
representation, lambda selected by independent CAL from predeclared grid.
HELD relative error to frozen FIT-mean baseline (1=mean):
- actual router trace .886 / .900;
- actual Mesh trace 1.006 / 1.011;
- native L5 1.011 / .999.
A ridge fit on source itself .524/.476, but exact identity mapping
would trivially recover source; this is a finite-observation learning
probe, not a bound on information. Nonlinear or trained neural readout
could differ; no linguistic target supplied and no native weights changed.

The appropriate next test is a **native causal intervention** calibrated
from observed downstream responses, with energy/dose, angle/Gram matched
sham and continuity of actual recurrent state. Do not equate wider input
geometry, extra dimensions or lower numerical collisions with meaningful
native acquisition.

Reproduce after restoring typed chart source receipts with
native_chart_probe (see NATIVE_CHART_REPORT):
```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.blue_operator_engine.audit_native_rank \
 native_chart_evidence_13217_packed.json.xz native_chart_evidence_13219_packed.json.xz \
 --out native_rank_localization.json
```
`native_rank_localization.json` includes hashes of packed receipt source,
per-tick rank, variation, continuity and CAL-selected ridge details.
