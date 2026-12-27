# Round 03 — frozen chemistry reference: admission, not recalibration

Scheduled 2026-12-27 06:30 Europe/Sofia. Exact prior research branch
`82f315322ad0b1037086d3242b4d710b5edf67c9`. CPU Python 3.12,
PyTorch 2.6.0+cpu, pytest 9.2.0, local tiny actual Flat fixture; no
main, G3, checkpoint, GPU, trainer or native wiring changes.

## Falsifiable hypothesis

A complete frozen chemical operating point is necessary for the native
relative neuromodulation contract. If a single reference channel is
missing or corrupt, the existing consumer must refuse to interpret the
fallback as genuine physiological neutrality; valid complete references
must retain exactly the same raw gain, actuation, native output and
runtime state. This is an integrity question, not a new optimum for a
chemical concentration, language distribution or learning mechanism.

## Actual prior behavior

`ZiwagoPureSynapticDialogueOrganismV14._raw_neuromod_gains()` previously used
`float(getattr(..., nominal))`, broad conversion fallback to nominal values,
then Python `min/max` around raw expressions. Observed on an actual tiny
Flat owner with the genuine default chemistry and a frozen initial
reference:

- NaN ACh -> **cortical_gain=2.0 and readout_gain=2.0**, plausible maximal
  excitation/recall rather than invalid evidence. A single corrupt sensor
  can thus create a valid-looking receipt for downstream use.
- NaN saved `retrieval_budget_gain` -> NaN relative gain. Zero saved
  multiplicative denominator was replaced by `or 1.0`, making a corrupt
  persisted reference silently appear valid; subnormal positive or out-
  of-range values also fail the documented realizable raw gain envelope.
- Actual `_language_tdr_context_scores` with 16 registered tokens,
  `tdr_candidate_budget=8`, `tdr_pool_a=tdr_pool_b=4`, frozen nominal reference,
  and NE raised from .3 to .6: budget_gain **1.25**, budget **10**, proposals
  `{12,13,14,15,16}`. With **only** the reference retrieval scale removed,
  the same real TDR path silently calculates gain **1.0**, budget **8**,
  proposals `{13,14,15,16}`; valid context token12 disappears. Other raw
  channels remain unchanged. This is an actual addressed retrieval change,
  not merely a formula example, nor evidence of G3 language degradation.

## Minimal candidate

Only `ziwago/organism/flat.py` changed. Require real finite actual
ACh/NE/DA/5HT in the existing scalar `[0,2]` range when live gains are
requested. The raw equations, saturation bounds and operation order on
admitted values are unchanged. The six required frozen reference values
must individually lie within their existing realizable raw output
bounds. Scale channels are strictly positive; additive threshold/EOS
channels validly admit zero (including signed zero) and use subtraction.
No `get(key,current)` recalibration or `or 1.0` denominator fallback during
live use. Unknown extra channels are not consumed. Reference validation
is read-only and no serialized field is added.

Explicit `apply_restore_migrations` remains the only admitted missing-
channel backfill: absent reference is allowed there, partial valid
reference initializes only missing channels from restored current
chemistry with the existing visible report; existing invalid reference
entries (including a nonmapping object) reject **before unrelated
migration writes**. A malformed native or already-restored snapshot is
not a request to choose a new chemical operating point. The TDR path
clears its previous receipt only after chemical-reference admission, so
a failed attempt does not erase the preceding valid observation.

This does not validate semantic provenance of a numerically valid complete
reference, freeze arbitrary external writers, or redesign checkpoint
migration. In particular older partial `core` runtime snapshots may retain
a constructor-created reference because normal `_apply_runtime_state_snapshot`
preserves absent fields; deciding whether that reference or a restored-
current backfill is intended remains a separate explicit legacy migration
policy. No exact-G3 seed or source reference was examined. Nor does this
patch change the ablation equations or enable chemistry-dependent effects
where the existing consumer is disabled.

## Tests and controls

`tests/test_nightlab_round03_chemistry_reference.py`: **22 passed** on
candidate; independent prior checkout with the test copied to `/tmp`
(to prevent candidate import path leakage) yielded **19 failures, 3
positive controls passed**. Cases include malformed actual axes, each
reference channel/type/range, the real lost-TDR-candidate counterexample,
previous TDR receipt identity, two successive actual failed
`pure_neural_generate_response` calls on a single owner with full state
SHA restoration, legacy migration failing before other owner writes,
explicit missing-channel backfill, and genuine non-nominal frozen
neutrality plus deviation. No test fixture replaced measured chemistry.

Previous 8-file targeted gate, baseline and candidate separately:
**85 passed, 6 subtests passed** each, no failures or skips (includes
prior control, migration, native generation, VTE, and Wave40 chemistry
integrity). Counts overlap the wider root gate; do not sum them twice.

The observed isolated method CPU microbench (actual owner,
`neuromodulatory_gains`, 6 alternating 20k-call repetitions after warmup,
one thread; baseline methods from exact git source) measured median
4.1002 µs baseline vs 7.5291 µs candidate, **+3.4289 µs per call** on this
fixture. This is admission overhead, not a speedup, GPU benchmark or
whole-generation throughput estimate. No new tensor scans, transfers,
GPU sync or cache reuse; each call validates the mutable reference.

## Secondary finding: process-local cache stamps and parity

The first independent cross-process paired probe has 12 native runs
(two seeds × nominal / deviant / zero / upper / legal non-nominal
calibration / explicit chemistry ablation). All initial complete SHA,
gain vectors, real TDR proposals, TDR receipt/full post-TDR state SHA,
returned response digests (only external wall `latency_ms` excluded),
and physical tick counts (18; ablation 14) matched. All final raw SHA
were different across processes. Direct complete encoded runtime-tree
comparison of one actual pair identified **exactly seven differences**, all in
`core._apical_episode_cache.memory_stamp.items`: six Python object
identity values, one tensor address. No physical or learned state
mismatch in that inspected pair. Such process-local stamps already
exist in prior source; this is **not** evidence that the present patch
changes native dynamics. No cache code changed. Separate cache identity/
serialization investigation is recommended later; never silently
project arbitrary state fields or weaken checkpoint integrity.

To remove that confound rather than hide fields, rerun with the **same
actual owner** and exact snapshot anchor. The probe extracts the three
changed live methods from the exact pinned prior git source (no method
mocking of physical outputs) for the first arm, runs real TDR and native
generation, restores the same instance's original full runtime state,
then runs the candidate methods. All **12/12** same-owner paired runs have
exact anchor/restored SHA, all actual gain/TDR/raw response fields (except
external wall latency), physical tick counts, and **full final raw
runtime state SHA identical without any field projection**. All compared
final trees had no mismatch paths. [Probe](../../../tools/probes/nightlab_round03_chemistry_reference.py)
and [receipt](round-03-chemistry-parity.json), actual receipt SHA256
`87026ce8191b25d4e4dad9189cfb275b8fbddb207777c86b9c2051f3f738fc0a`.
Command: `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/nightlab_round03_chemistry_reference.py --same-owner`.
Hashes are specific to that process's observed cache pointers; equality
within each pair, rather than a universal pointer hash, is the outcome.

## Disposition and rank

**Verified low-cost integrity candidate**, not a new scientific gate or
model-quality intervention. E=5 (real consumer, reproducible baseline
failures, native rollback and paired state parity), I=4 (relative
reference can alter actual retrieval selection or hide invalid evidence),
C=1 (small scalar admission; no expensive per-zone reductions), R=1
(strict rejection of malformed legacy state requires explicit migration,
normal valid state unchanged). Suggested priority score `2E+2I-C-2R=15`.
Impact is the possible integrity consequence, not evidence that the actual
G3 checkpoint has a corrupt reference. No useful-language improvement,
GPU parity or speedup claim. The process-local cache observation is a
separate research issue, E=4/I=3/C=3/R=3 (score5, deferred); preserve
existing raw integrity evidence and diagnose cache ownership independently.
