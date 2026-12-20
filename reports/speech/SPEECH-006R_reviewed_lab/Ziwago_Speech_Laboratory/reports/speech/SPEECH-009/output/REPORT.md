# SPEECH-009 evidence report

## Status

**Overall: PARTIAL. A: PASS_A. B: NOT_RUN_AFTER_HARNESS_ERROR. C: NOT_RUN_BY_PRIORITY.**

Exactly one protected tensor/Mesh job was launched, and it was not retried. The process used the pinned Windows Job Object limiter. The limiter reports a 4.01 GB RAM cap, 40% CPU cap (6 of 16 logical CPUs), and a 0.98 GB memory peak. The preflight cap was 3737005260 bytes. CUDA devices were hidden before Torch import; Torch reported CUDA not initialized and all inspected Mesh/SLL tensors were on CPU. No checkpoint or full organism was created. Production source hashes match before and after the job.

The job completed six A fixtures in 7.881 seconds, then stopped in the diagnostic harness before the controls or B. The harness raised `NameError: name 'MeshSample' is not defined` in `run_mesh_controls()` at the unbound `MeshSample` name. The six A rows were already fsynced individually to `cases.jsonl`; no result was lost. The runner had a 105-second internal deadline. A separate parent 120-second watchdog was not armed; this is recorded as a process-control limitation, although the attempt ended in under 8 seconds. Because SPEECH-009 allows one job and says not to retry, B and controls remain NOT_RUN.

## A — real Mesh versus offline oracle

All six fixtures passed actual `CorticalSynapticMesh.integrate()` parity against the supplied NumPy oracle: activity, source tags, winner zones, zonal eligibility, recurrent eligibility, and immutable snapshots. Maximum absolute discrepancies were 7.03e-08 for activity, 6e-08 for zonal traces, and 2.52e-08 for recurrent traces. Actual `learn()` matched the local-step reference after row normalization within 3.83e-08 zonally and 4.39e-08 recurrently.

The actual joint weight update improved the fixed linear replay objective on all six synthetic fixtures. This is only the objective defined by the supplied oracle, not token NLL or evidence of useful speech. Recurrent weight deltas were substantially smaller than zonal deltas in this tiny setup. Isolated recurrent finite differences were negative beyond the 1e-8 resolution threshold for seeds 20261256, 20261266; seed 20261214 was an additional near-zero negative (-4.66e-9). The exact offline recurrent sensitivity was zero for seeds 20261206, 20261267. Thus A validates implementation against the declared local rule; it does not validate that the recurrent rule is an improving gradient.

Finite-difference and dense temporal sensitivity results are retained solely as offline research references. They were not applied to Mesh weights or used as a live learning rule.

## B — SLL to real Mesh

**NOT RUN.** The harness error occurred before SLL/Mesh route cases. There is no evidence in this package about SLL's actual temporal credit reaching the Mesh, `MeshPlasticitySample` alignment through SLL, apical receivers, or real zonal/recurrent weight changes through the SLL route.

## Controls and C

Missing/duplicate/out-of-order sample controls, sparse subset `[0, 2]`, zero-credit, zero-slot, prune-reject, and sparse transpose controls were not run: the error occurred before their first record. Optional bounded-credit study C was also not run. No production edits were made.

## Pure validation and provenance

The supplied oracle tests passed 5/5. The append-only evidence writer tests passed 4/4, including a schema-sized mock Mesh pattern record and durable earlier rows after serialization rejection. Python compilation passed. The SLL production source matches pinned hash `ec10fd…30c4`; the reviewed SLL copy matches `e5daf2…fc3ee` and differs only in the laboratory-gated S008R normalization-VJP block. Production SLL was executed; the candidate remained lab-only and was not promoted.

See `cases.jsonl` for raw inputs, frames, traces, credit, update deltas, per-seed errors, and the exact traceback. `preflight.json`, `source_manifest.json`, and `limited_run.log` preserve resource and source provenance.

## Next recommendation

**More real-Mesh validation.** First repair the harness signature (`MeshSample` must be passed into `run_mesh_controls`) under a newly authorized run. Then complete B and its route/sample controls. A bounded-credit policy or a causal temporal eligibility candidate should wait until the actual SLL→Mesh signal and its update effects have been measured.
