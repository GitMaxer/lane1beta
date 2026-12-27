# Round 05 — Native inter-column configured-map delivery audit

**Baseline:** `1014387981514d5516d19dea74137038d3a5aade`. **Decision:** retain as an offline diagnostic only. No `ziwago/`, trainer, checkpoint, main, default ring topology, physical parameters, or learning rules changed.

## Hypothesis and contract

The native `SparselyGatedCorticalMoE.step` comment says "Read every configured incoming edge", but it constructs candidates from the ring predecessor offsets `(cid−1, cid−2) mod Z`, then looks up those keys in `inter_column_32x32`. The external grouped connector projection (`grouped_external_cortex.connector_matrix`) and `ColumnSurrogate` instead enumerate the actual configured dictionary. Native default construction creates exactly the same ring family, so the two definitions agree in ordinary geometry; the mismatch concerns an explicitly modified anatomy, not automatically every existing organism.

A non-default, valid non-ring connector stored in the native dictionary can be counted by the external model but be invisible to the actual physical cortical tick. Hypothesis: an explicitly configured 0→3 block physically receives no prior-tick zone-0 event despite a valid destination and nonzero reference contribution. The hypothesis is falsified if `connector_edges_used` contains that key or the target's actual feedback receives the expected increment.

## Experiment

Reduced native Flat, CPU PyTorch 2.6.0, seed 314, four zones × 32 cells, B=1; ordinary physiology/routing internals with explicit route lock. All original connector weights zeroed **only in the witness fixture** to isolate the linear path, while native workspace feedback remains active. A valid 32×32 connector at key `(0,3)` has every weight 0.25, no duplicate block contacts. The real neuronal step emits 32 zone-0 spikes after a controlled soma initial condition; no mocked spike outputs. Native route sequence [0,1] → [2,3] → [2,3]. Learning off and frozen-map SHA revalidated at every receipt.

- Actual prior tick 1 emitted `[32,0,0,0]`.
- Tick 2 read edges `(2,3),(1,3),(1,2),(0,2)`. Configured `(0,3)` ignored, despite active physical receiver 3.
- Independent FP64 block contraction yields exactly +8 per receiver coordinate, L2 = `8*sqrt(32) = 45.254833995939045`. Grouped matrix block L2 = 8. This is a linear omitted-path witness, not a simulation of the complete altered dynamics.
- Target-3 feedback norm at tick 2 = 0.20438361167907715 with or without the explicit connector. Actual feedback, spikes, Mesh activity, final source and complete cortical-column/Mesh-owner byte hashes match the no-edge control on all three observed frames.
- On tick 3 the same omitted configured edge still appears in the structural discrepancy report, but its source was dormant on tick 2, emitted no physical event and omitted reference contribution is exactly 0. The audit never recycles the earlier spike.
- Positive control: place those same 0.25 weights on the ordinary supported `(0,2)` key instead. Native target 2 feedback increases by +8 at tick 2 (absolute tolerance 1e-6); target 3 unchanged. Consequently the observation is not caused by a generally inaccessible feedback vector.

The separate warmed same-owner branch experiment first takes eight ordinary ticks to materialize all lazy native paths, forces the controlled source soma state, exports a full anchor, runs the control, restores the exact hash on the **same instance**, then adds the test connector and runs the witness. Warm anchor and restore SHA are both `a728d3501f20baefb51c5d359a4afa4186beaeb155a0f532a60b43f00d96f51f`. Nine real source spikes on tick 9 imply +2.25 per destination coordinate, L2 12.727922061357855; native tick 10 still omits (0,3). Tick 11 source is dormant and the omission has zero contribution. All three native output/physical-owner hashes again match the no-edge control. The same-owner branch is not checkpoint reload masking a missing event; it is an isolated matched-anatomy intervention experiment whose raw pre-intervention anchor equality is verified.

## Why this remains diagnostic

The code currently constructs a fixed ring topology and does not specify a public dynamic inter-column topology-edit admission/serialization/migration API. A one-off generalization to arbitrary incoming dictionaries would authorize a new physical wiring policy, including ordering, feedback timing, self-edge policy and structural credit semantics. This is not justified by a custom witness alone. All existing default organisms remain unchanged. Current recommended action: gate any future non-ring external model with a physical-delivery coverage report; reject or explicitly label an unrealized configured edge before interpreting weight transfer. Only after an explicit topology contract exists should one consider native traversal of every admitted incoming edge, preserving the historical ring summation order for every old edge.

The audit is CPU-only, single-batch, requires genuine adjacent unaggregated native frames and an immutable connector-map hash, validates receipt counts and unique edge identities, destination exposure, true binary source events and owner ticks, and separates omitted nonzero contribution from omitted-but-silent wiring. The audit does not mutate connectors, even through the native `forward` telemetry side effects. It reports FP64 linear reference; it does not claim exact extra-path floating-point integration, latency, throughput, biological fidelity, G3/GPU outcome or any language quality benefit.

## Tests and reproducibility

```bash
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round05_connectors.py --parity
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_nightlab_05_connector_receipts.py tests/test_wave34_wiring_integrity.py \
  tests/test_wave34_mesh_delivery_audit.py tests/test_v20_cortical_sleep_plasticity.py
```

Actual targeted result: **54 passed, one unrelated pytest deprecation warning**, 15 new test cases. 10 ordinary seeded route sequences ×12 ticks: **120/120** exact whole-runtime SHA and physical output/owner hashes with versus without observer (2×32, 3×64, 4×32, 5×64, 8×32, seeds 11 and 314); zero nonzero omissions in all 110 adjacent frame pairs. A targeted ordinary 3×64 test separately verifies that every expected key has a use receipt at the active destination. Evidence: `round-05-mesh-evidence.json`. Observer-free parity runs use the same pinned runtime source, which is not edited in this candidate.

Cold snapshot nuance investigated independently: the standard `load_runtime_state(snapshot)` defaults to `remove_missing_attributes=False`, preserving newly created lazy attributes; a strict cold restore with `remove_missing_attributes=True` returned the original full SHA `468b27954ed3988a5cc4c0e01e39c9db985c3fbe78869988d0237dc4740f3cc5` and no tree differences on the same core. Protected evaluation already explicitly requests the latter. This is an API distinction, **not an evaluation rollback defect**.

**E/I/C/R (0–5): 5/2/1/0, score 13** using `2E+2I−C−2R`. Exact native evidence strong; currently limited impact to explicit custom topology; low bounded CPU diagnostic cost, no live risk. No absolute G3 or trainer efficacy claim.
