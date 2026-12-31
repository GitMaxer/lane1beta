# Y294 — atomic factual-source batch acquisition of recurrent history

Optional extension to Y291: qualify each unique HKB source in one page-batched read, independently compare the exact factual field/role/facet and source-slot witness, then stage all source revisions and compressed dual-lane payloads. Publish one canonical archive root only if **all** operations succeed in the same live HKB epoch. Scope, evidence, logical revision and exact per-record payload checks remain unchanged. Duplicate keys, stale proof, invalid late trajectory, stale plan, and epoch changes fail closed. No native learning, no new fact authority, no external receipt authentication.

Three existing Y272 owner reconstructions, exact 256/512D memory generation and source pins confirmed. 105 source revisions (35 per owner), 450 actual archived trajectories (3,600 previous native ticks), 12 HKB page decodes across three batches. Sequential Y291 and Y294 batch operations produce **identical canonical roots, source signatures and record IDs**, 1,382,400 exact historical FP32 coordinates. A late duplicated record after staging 34 valid revisions leaves all 1,382,400 coordinates and prior issued read plans untouched across three independent owners; same-value witness revision subsequently removes exactly the affected source, preserves 1,327,104 other coordinates. Six late-failure or revoked-read refusals. A unit test additionally checks duplicate-key refusal, stale issued plan after successful batch, exact independent factual qualification parity.

| Owner seed | Sequential median | Atomic batch median | Speed ratio |
|---|---:|---:|---:|
| 21701 | .4286s | .2666s | 1.61× |
| 21703 | .4069s | .2405s | 1.69× |
| 21707 | .3950s | .2488s | 1.59× |

Three alternating runs per owner, whole admission including compression and proof qualification; no synthetic duplicated data necessary for this result. This is a local component optimization and atomicity upgrade, not a whole-organism performance claim. Preserve existing per-source Y291 API and default. [Implementation](batch.py) · [Measured receipts](results.json).
