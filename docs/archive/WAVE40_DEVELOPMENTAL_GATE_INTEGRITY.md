# Wave40 — developmental gate transition integrity

Pinned baseline `eaf2911e40064092ed7d88f0cdbca49d07b4c025` (the selectively integrated swarm-audit fixes). CPU Python 3.12, PyTorch 2.6.0+cpu, pytest 9.2.0. No GPU run, no trainer or G3 checkpoint edits.

## Reproduced defects

1. ACL `step` wrote calcium/exposure/age before validating readiness. Four tiles, readiness width 3, 10 ms: raised shape error but left C sum 0.0007984042, G sum 0.0079840422 and age sum 40.0. Width 1 broadcast readiness to all four tiles; with exposure 300 and quota 25%, it falsely set three HARD states. NaN drive wrote NaN C/G; extreme finite exposure overflow likewise committed invalid state.
2. ACL `reopen([1.5, 1.5])` cast to tile 1 and returned count 2 while modifying one tile. ACL/DCC loaders admitted invalid numeric/state values, including NaN DCC age (next maturity/eta became NaN without invalid observation).
3. ACL and DCC FP32 clocks stuck at 16777216 when asked to advance by 1. DCC consecutive-ready int64 count can wrap from 2^63−1. DCC could materialize an infinite FP32 gate from finite Python configuration and publish it.
4. ACL C/G/age/state and even neutral off/phantom gates were initially CPU-owned, while real readout supplies GPU NMDA data; DCC now moves its readiness to input device, making ACL's independently CPU ownership especially problematic. This is a source-level defect; actual CUDA execution is unavailable.

## Integrated candidate

* Validate evidence (ACL readiness exact vector, finite range; drive dense real finite nonnegative, **not** capped at 1 because NMDA magnitude can exceed one) before writes. Stage candidate C/G/age/discrete state and gates, reject nonfinite candidates before publication. Off mode remains bypass; neutral gates are on the input device. On/phantom state migrates together only when valid transition commits. No new gate or closure equation.
* Check serialized state tensor dimensions, dense layout, dtype, finite/range, and common device before replacing owner. Explicit address validation/dedup in reopen; no integer truncation. DCC initialization follows actual tau device.
* Atomic DCC candidates and closure receipt publication. Elapsed counters retain original dtype until the next positive increment would stall/nonfinite; then use FP64 locally, or reject before publication if still not representable. DCC maturity/gain arithmetic retains original output dtype; closure-age receipt follows promoted clock. This is a progress guarantee, **not** a proof of exact accumulated elapsed time at sub-ULP increments. Saturate ready count rather than wrap at int64 max.
* DCC valid CUDA input observation predicates grouped into one host receipt (10 bool predicates). Previously individual finite/range checks required 10–12 reads. CPU emulation of packed vs direct verdicts agrees for valid evidence and 15 malformed cases. No end-to-end CUDA speed claim.

## Independent verification

- Exact original baseline reproduction above.
- Selected regression command: `python -m pytest -q tests/test_wave40_development_integrity.py tests/test_v21_acl.py tests/test_v21_acl_wiring.py tests/test_v21_dcc.py tests/test_v21_mca.py tests/test_wave39_local_regulator_integrity.py --tb=short` — **85 passed, 4 skipped** (all skips CUDA), 14.34 s on shared CPU. New file includes CPU-emulated packed predicates, bad input atomicity, finite typed load, reopen, clocks, saturation, and optional CUDA mode ownership/restore tests.
- Deterministic paired transition study: 250 calls in each ACL off/phantom/on (750 total), 7 tiles, arbitrary valid NMDA magnitude [0,2], nonuniform taus, changing dt, retention, sleep, actual closure and periodic addressable reopen. SHA-256 of every complete ACL/DCC state plus gate/readiness exactly matches baseline. Receipt series SHA-256 `ace9fbe64042ffc25c9fdd5f74f1aae114dfdec3c094b4b1b3178cc11aa68508`, final `8147a95528919ff8938a9314013dfce5e181bc4fb6aea7250fcbfe2a382af0c8`. Existing 80-step local regulator + 30-step legacy readout paired hashes also exact (`7109abefe69754ee930cca91c264fac8fe31098efd4092bd4f1c22d2f2ccbb78`, `98055ca35e3617598d1c7c4f192a68de6994a5d00a4998e35663b1c52597ad2e`). These are CPU fixtures, not G3 language or GPU parity.

## Research boundary: HARD gating and joint adaptation reserve

Do not activate the old branch's ACL HARD mask by default. It would multiply an additional zero-gate mask into the existing DCC effective-plasticity gate. A 25% reserve in each owner is not a joint reserve: if A/D are open tiles then |A∩D| ≥ max(0, |A|+|D|−N); at 25% each, lower bound is zero. For N=4, ACL can leave tile 0 open while DCC leaves tile 3 open, making every product zero despite both quotas passing. A future controlled experiment needs a jointly certified open reserve (and actual retention), CPU/GPU receipts for both masks, addressable reopen and causal held-out comparisons before changing the living gate. This patch leaves periodic diffusion, soft/HARD labels, calcium gain, DCC closure, quota and local learning equations unchanged for ordinary valid trajectories.

Homeostatic multiple-period catch-up remains a research proposal: repeating scaling using a *single* current sigma observation is not equivalent to observing intermediate physical trajectories; do not make a large unbounded elapsed-period loop in the native controller.
