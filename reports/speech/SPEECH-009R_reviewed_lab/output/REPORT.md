# SPEECH-009R evidence report

## Result

**Narrow task status: PASS for B route/numerical contract and direct Mesh controls.** This does not establish trainability, useful speech, token-NLL improvement, or completion of all G3.2. Architect-accepted SPEECH-009 A was not rerun.

Exactly one protected CPU model-job was launched through the provided Windows launcher. The launcher reports exit code `0`, one attempt, no retry, and a 120-second parent watchdog that did not trigger. The runner completed in 3.110 seconds. Resource preflight cap was 2,939,374,796 bytes (minimum 2,000,000,000); the limiter log is preserved. Its Windows Job Object config was verified to use kill-on-close, hard per-job/process RAM caps, a CPU hard cap, and suspended start until assignment. CUDA was hidden with `CUDA_VISIBLE_DEVICES=-1`; runner checks confirmed CPU tensor placement and CUDA uninitialized. No checkpoint or full organism was created.

## B — SLL → temporal credit → actual Mesh weights

All three matched OFF/ON pairs passed. Initial E/T/W/Z/R/topology hashes, forward features/scores, ticks, and event masks matched between arms. OFF produced no receiver calls or weight changes. ON produced the following synthetic local updates:

| Scenario | Pair | ON status | SLL E/T/W delta norms | Mesh Z/R delta norms | Credit max abs error |
| --- | --- | --- | --- | --- | --- |
| mixed | True | scored | 3.13e-05 / 0.00021 / 0.064 | 2.4e-06 / 9.69e-07 | 1.709811019764279e-09 |
| sparse_0_2 | True | scored | 3.13e-05 / 0.00021 / 0.064 | 1.77e-06 / 8.55e-07 | 1.6647150528729948e-09 |
| recurrent_only | True | eventless | 0 / 0 / 0 | 0 / 0 | n/a |

`E` is `mesh_vector_encoder`, `T` is `temporal_encoder`, `W` is the token projector, and `Z/R` are actual `CorticalSynapticMesh` zonal/recurrent sparse weights. The mixed and sparse ON arms updated both Z and R above the task's observed threshold `1e-7`; recurrent deltas were `9.69e-07` and `8.55e-07`. Both actual Z/R changes matched the local-step oracle within `2e-6`. The three B pairs were identical in forward behavior across learning OFF/ON.

For `sparse_0_2`, only eligibility indices `[0, 2]` reached Mesh learning, chemical sample ticks aligned with those frames, and the denominator remained 4. The captured credit matched the pinned legacy S008R reference (maximum absolute errors approximately `1.71e-09` mixed and `1.66e-09` sparse; both below `2e-7`). Relative errors were below `2e-4`; masked eventless ticks had exact zero credit.

The recurrent-only arm contained nonzero retained Mesh activity (norm `1.92758`) but no final zonal source. SLL correctly returned `eventless`: ON had zero E/T/W/Z/R deltas, no apical receiver calls, and no Mesh learn call. The OFF arm was also unchanged. This validates the event gate; it does not demonstrate token credit from a recurrent-only event.

Apical projections and dendritic gate values matched the sparse transpose reference within `4e-10` in the two eventful ON arms. Receivers were mock `ColumnReceiver` objects only. **No actual cortical column synapse was updated or evaluated.**

Normalization VJP remained lab-only and OFF. The applied SLL credit is the pinned legacy reference. No dense sensitivity, bounded-credit candidate, training run, or quality metric was used.

## Direct Mesh controls

All 7 controls passed: missing, duplicate, and out-of-order chemical samples rejected before weights/update counters changed; zero-credit and row prune-reject were within `2e-7` row-normalization tolerance; sparse forward/transpose inner-product error was `7.45e-8` (`≤1e-6`). The zero-slot control initialized 12 zonal and 6 recurrent vacant slots and verified their structural masks stayed unchanged. Existing nonzero weights were still allowed to adapt (maximum absolute changes `1.39e-3` zonal and `1.07e-3` recurrent); this tests no-sprouting, not a no-update rule.

## Provenance and limits

- Pure tests: 12/12 passed; package and source pins matched.
- Mesh SHA-256 before/after: `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`.
- Production SLL SHA-256 before/after: `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`.
- Verified limiter SHA-256: `e3ea714399b1fbcd56e6a2814d55ed55e9a72e3043951d62b9b3af09512a6ee7`.
- Production files and physiology were not changed; no checkpoint loaded.
- Raw append-only event/input/arm/control rows, child stdout, limiter log, launch ledger, preflight JSON, exact task scripts, oracle/reference, and hashes are included in this archive.

All values use synthetic inputs and tiny in-memory weights. PASS applies only to the route/numerical contract. It does not show useful generation, a speech NLL gain, or that these local updates improve held-out behavior.
