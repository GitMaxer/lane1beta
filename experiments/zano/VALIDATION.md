# ZANO Wave 17 validation

Observed local execution, not a verified checkout of this branch. Git clone failed DNS resolution. Local copies may differ from repository bytes.

- unittest discovery: 46 passed, 0 failures, 0.014 s.
- Graph chemistry 6, adaptive dynamics 7, metabolic wiring 8, living connectome 8, temporal connectome 8, sparse mesh 4, event scheduler 5.
- CSR beta warning observed.
- audit_long.py: peak 5.029670986367307e-07, final 2.597154650230138e-07.
- audit_tensor.py, single-thread CPU, FP64:

| N | scalar ms | tensor ms | ratio | max error |
|---|---:|---:|---:|---:|
|32|0.6082|0.0380|15.99|1.1102230246251565e-16|
|128|8.2020|0.0569|144.08|1.1102230246251565e-16|
|256|30.8230|0.1083|284.70|1.1102230246251565e-16|

These are primitive benchmarks, not native Flat speedups. No CUDA, full suite, unified tensor engine, or learning-quality validation in this run. Prior pass claims without execution logs should not be treated as evidence. Next gate: exact branch checkout, complete unittest discovery, unified engine ablations and scalar parity.

## Issue #17 admission repair — 2026-12-27 (exact checkout)

Base research HEAD `1c53820a688e066c67ec6a45eadcece232fb2c63`.
This section supersedes the earlier unpinned test counts, not native
acceptance. **144 PASS, 1 CUDA SKIP** at the final CPU checkout, including
22 new regression tests. No changes to native `ziwago/`, trainer, master
weights, or main. The old Wave28b replay remains pinned and independent.

### Fixed/verified in the experimental owner

- Tensor and scalar engine stage every result before commit; invalid drive,
  finite-input transport overflow, invalid initial values, clock mismatch,
  and invalid public diffusion now fail without advancing state. Tensor
  admission uses one aggregated host check per tick, including signals
  that might otherwise saturate to finite outputs. Trusted kernels remain
  separate. The scalar event heap is forked before proposal and committed
  only after validation.
- Ring history public lag/buffer/snapshot are copies; reset, validated
  restore, geometry and tick/cursor are tested. Private read views are
  synchronous-only. Sparse projection retains stable per-contact IDs even
  when CSR sums duplicate delivery coordinates; `with_weights` stages a
  new projection. The sparse reference explicitly uses delivery-time
  weights; the static scalar transport captures weight at emission. They
  are equivalent for fixed weights, not during in-flight plasticity.
- Canonical deterministic edge coloring + symmetric (Strang) split
  replaces input-order splitting. A 128-node chain uses **2 groups**
  instead of 127 consecutive groups. Coefficients cached for 1 ms; scalar
  topology schedule cached; tensor boundary checks fused. This is a new
  second-order integrator, not bitwise equivalence with old first-order
  diffusion, not exact on overlapping graphs.
- Explicit `observe` then `apply_credit` APIs separate pre/post activity
  from late signed external error and DA. Preserve older coincident-error
  functions as legacy experimental controls. 600 random scalar/tensor
  credit intervals agree to 1e-13; no native learning owner modified.
- Opt-in `Mesh(budgeted=True)` reserves ATP based on a causal load forecast,
  allocates actual per-contact proposals, charges accepted signed weight
  changes only once, and records receipt. Default historical control
  remains available. Predicted charge is not a measured biological law.
- Glial held intervals substep at ≤1 ms (explicit max interval guard);
  1/10/100 ms held-drive partition agreement at physical 1 ms resolution,
  preserving the one-tick onset lag. Arbitrary fractional-step semigroup
  and biological calibration are not claimed.
- Event search is bounded over representable integer ticks (2^53−1);
  scheduler owns its states/queue and accepts explicit target events only.
  No native interval skip permission. Consolidation splits large coupled
  coefficients into convex substeps, remaining in the state/target hull;
  no general mass-conservation or new retention claim.

### Reproducible CPU evidence

Run `python -m unittest discover -s experiments/zano -v` and
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python experiments/zano/audit_admission.py`.
CI runs both and uploads the audit JSON. CPU Torch 2.16.0+cpu, FP64.
36 configurations / 10,800 paired ticks, six state fields:
max scalar/tensor absolute error **1.4433e-15**. No CUDA check.

Overlapping three-node diffusion versus `torch.matrix_exp(L)`:
L2 error at 1/2/4/8/16 substeps = .00901743 / .00227047 /
.00056850 / .000142179 / .0000355481. Each refinement ~4x;
edge permutation/orientation exact in checked case, mass error ≤ 8.9e-16.
Glia D-serine at held activity .8 after 1000 ms now exactly .14788752814084236
for 1/10/100 ms partitions. Before fix values differed .14789/.14697/.13403.

Delayed credit: strict pulse then four zero-event intervals and a signed
external error; positive .2→.2030781674, negative .2→.1969218326,
trace-off .2 exactly. These are isolated reference results, not native
generation improvement. At 600 duplicate independent contacts, historical
unbudgeted owner requested .1463117 against .0595 available and accepted
all 600; budgeted owner spent .0595 and accepted 263 with one debit.
Pure allocator checked against exact rational cost on 250 random arms.

Full ZANO CPU tick, B=1, chemistry/metabolism ON, median 3 repeats
×160 measured ticks after 10 warmup ticks, fixed seeded signed graphs.
This includes admission, delivery, chemistry, metabolism and memory:

| N | scalar ms/tick | tensor ms/tick | scalar/tensor |
|---:|---:|---:|---:|
| 8 | .04853 | .22143 | .22× |
| 32 | .33132 | .21716 | 1.53× |
| 128 | 3.75662 | .26050 | 14.42× |

Intermediate uncolored symmetric implementation on the same fixtures took
7.17374 ms/tick tensor N=128, so coloring/caching/fused validation yielded
~27.54× within this diagnostic. The selected symmetric operator ordering
also changed; no exact across-version dynamical parity or native/GPU speed
claim. Small N is still slower than scalar.

### Remaining gates (do not promote whole branch)

- Actual Flat column glial intervention vs H2S factorial and native Mesh
  global NMDA ownership, causal locality before propagation.
- Actual GenesisSynapse/Mesh trace owner and signed delayed event receipts,
  trained native per-contact proposals, authorised ATP debit and rollback;
  toy references do not establish native benefit.
- Structural identity across *dynamic* topology, native Mesh max-winner
  semantics, GPU batching/memory/latency, true native exact equivalence.
- Native replay provenance/forgetting, role-transfer and coverage on new
  held-out families/seeds. External context banks remain research-only.
- Independent G3 A–G and scientific acceptance before activation.
