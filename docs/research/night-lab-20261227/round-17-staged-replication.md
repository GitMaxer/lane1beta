# Round 17 — independent replication of staged provenance and rollback

Pinned cumulative base `7e72626fd730b9c0cef1be363265b69b188d6f8e`; exact pre-R16 provenance source `0c79da9d3798c06abfe514c7b555b0cef2665e96` loaded from Git into an isolated temporary namespace. CPU PyTorch 2.6.0; real tiny Flat 2×32 owners, no G3/checkpoint/GPU/main/trainer/runtime source edit committed. E/I/C/R 5/5/1/0=19 (independent evidence of already-fixed rollback defect; no new fix proposed). Both prior/current methods share the actual current package-source fingerprint; scope is method comparison against the same anatomy, not source identity interchange.

## Independently reproduced, stronger same-geometry rollback witness

R16 originally showed wrong slot rollback from decoder→Mesh raises a key error and leaves actual staged decoder weights installed. The new independent experiment instead uses **two distinct actual cortical slots with the same geometry and keys**. A valid changed candidate for cortex/0 increases one mutable FF slow-weight coordinate by .01; actual owner payload verified on stage entry. Body then mutates caller export `slot_id` to `cortex/1`. Prior restoration copies the original cortex/0 backup into cortex/1 with no key/shape error; only its subsequent candidate validation rejects. This corrupts **both** cortical owners despite reporting an error. Current pin restores the actually installed cortex/0 and never touches cortex/1.

| Actual owner | Before SHA prefix | Prior after | Current after |
|---|---|---|---|
| cortex/0 | `206aa6a7f15a` | `fd22a615a6aa` (staged candidate remains) | exact original |
| cortex/1 | `6a019906ff68` | `206aa6a7f15a` (wrong backup copied) | exact original |
| Mesh | `fdc156ec6c2b` | exact original | exact original |

Prior actual aggregate SHA `901990fdd806…` → `4ff94479fdde…` despite `HandoffError: Candidate digest/anchor/rule binding mismatch`. Current aggregate exactly `901990fdd8066b81d1da506c6236b758eedf8cf699d0b89b0d2eaea522623113` and explicit artifact drift rejection. These are isolated disposable owner experiments, no G3 damage claim.

## Separate changed Mesh rollback: error precedence and contract limitation

Actual Mesh changed candidate exchanges .05 mass between two positive entries of a normalized connection row, preserving exact support. Entered staged payload `428b850d…` vs original `fdc156ec…`. Body deliberately rewrites export slot to cortex/0, inserts a non-data object in candidate manifest and throws RuntimeError. Current direct-stage restores changed Mesh weights exactly and emits artifact drift error, full runtime SHA exactly restored. In second variant also deliberately mutates an independent non-slot chemistry field (`process_s=.31`), outside rollback-safe caller contract. Current Mesh restored exactly, but actual full runtime differs and reports **Original stage state not restored after artifact drift**. This is correct error precedence, not an automatic total-organism recovery claim: direct-stage only owns module rollback, and caller must use the existing protected evaluation for physical mutations.

Exact data identity, not Python references: a transient artifact cost-field change restored before exit, or replacing a tensor reference with an exact clone, is invisible to boundary data pins as designed. This is not a callback-code sandbox; only durable data identity at checked boundaries is attested. No proof of hidden training methods, data labels, or runtime callback conduct.

## Actual package source pin and ordinary raw parity

Standalone probe adds a harmless temporary unimported Python file **only in this detached checkout**, changing actual package source SHA `71888ba724e08…`→`5582b3c1721a…`. With unchanged real original snapshot and candidate, preflight rejects before any projector owner version increment. Removing file restores exact original package SHA; the same original candidate stages successfully and raw runtime SHA matches. The temporary source file is removed in `finally`, never committed. This verifies source pin admission independent of runtime-state identity. Source identity covers existing hashed Python package files, not hardware/machine libraries; it is not a trusted platform attestation. When artifact drift triggers fallback branch, saved raw state/module digests are guaranteed independently, but the normal source verification error is not separately diagnosed there; still a rejection. No release authorization.

The R16 independent ordinary-parity procedure is repeated against this cumulative tree: actual tiny logits, token choices, physical source-frame tick IDs, endpoint reports/score and gate details, original/restored raw state. Exact normalized report SHA `ac4c43bc5fdcc03a7c6784e51d803c4813bc2450fd62cdf254bf406f1caa4ed3` in both arms. Exclusions limited to incomparable measured wall-clock and additive full artifact provenance fields, which are independently checked against actual inputs. No weakened raw-state comparison or evidence of useful language generation.

## Measured verifier overhead, separate from physical warmup telemetry

Read-only CPU microbench actual export+candidate pairs on pinned tiny owners, 3 warmups/40 measured checks; full verify 1 warmup/5 observations. Time is median ms, p10/p90 for hash-only. Actual owner raw snapshots unchanged. Contended host; full verify includes current source and full runtime hashing, not just artifact check. No performance improvement claim or GPU/G3 extrapolation.

| Pair | Distinct tensor bytes | `_check_staged_artifact_pins` median [p10,p90] ms | `verify_original` median ms |
|---|---:|---|---:|
| Actual decoder | 8,256 | 0.349 [0.313,0.584] | 68.9 |
| Actual Cortex/0 | 40,960 | 0.624 [0.549,0.890] | 240.2 |
| Actual Mesh | 3,456 | 1.129 [0.383,7.073] | 322.6 |
| Synthetic 516×8192 two FP32 matrices + token IDs | 33,816,576 | 29.842 [28.858,32.008] | N/A |
| Synthetic 516×50257 two FP32 matrices + token IDs | 207,460,896 | 1031.520 [567.832,1376.012] | N/A |

Synthetic rows are **not valid module artifacts** and only measure the same artifact-hash implementation on CPU data trees with those dimensions; large result very noisy under host load, not a full G3 measurement or linear estimate. Rehashing both complete module artifacts at each callback can become a substantial evaluator overhead. Resist version-only/cheap fingerprint fast paths because they would weaken exact raw content integrity; future optimization should benchmark immutable owned artifact lifecycle and detect all acceptable mutation channels before replacing full verification.

Actual no-drift staged trial instrumented exact `_staged_artifact_pins`: 23 calls totaling **57.11ms**; physical fit warmup callbacks each ran a true native tick [1,2], independent wall-time sum **0.240400469s** vs reported **0.240418195s**. Measured overlap of digest spans with either warmup callback **0**. Original raw state restored. End-to-end staged trial total 7.552s (all evaluation/report/rollback costs, not the physical warmup cost). This validates timing attribution, not an acceleration claim.

Reproduce in isolated checkout (standalone modifies/removes temporary source marker): `PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python tools/probes/nightlab_round17_staged_replication.py`. Output raw SHA256 `5281ef08ee135fe6ca146013598c1ce71a43379a2b8a43593a82550469bef9fd`. Added independent regression tests include same-geometry wrong-slot witness, changed Mesh and independent non-slot drift, data identity and measured callback non-overlap; existing R16 provenance tests also run. No runtime edits.

Dedicated R17 tests 4/4 passed; combined prior R16 provenance regression was run after the probe.
