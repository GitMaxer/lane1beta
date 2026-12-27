# Round 05 — physical route identity admission and ownership

**Baseline:** 1014387981514d5516d19dea74137038d3a5aade. CPU PyTorch 2.6.0; exact detached worktree. Two adjacent integrity failures found on the active native Cortex/Integrated owner boundary, not a change to the routing algorithm or training.

## Reproduced defects

1. **Returned route receipt aliased live owner state.** With a real three-zone, 32-neuron Cortex, seed 121, run `m.step(torch.ones(8), route_lock_ids=[0,1], learn=False)`. The baseline result's `active_expert_ids` and `m._last_active_ids` are the *same mutable object*: [1,0]. Appending 99 to the returned list changes the serialized owner SHA. The subsequent ordinary `step` fails `IndexError: index 99 is out of bounds for dimension 0 with size 3`; cortical clock = 2, Mesh clock remains 1. Direct `route_top_k_columns` itself also leaks the list. Even a seemingly harmless edit of a list can therefore change the native lag-router state.
2. **Admission can convert non-identities into physical identities.** At the real tiny Flat driver's `life.tick`, list [torch.tensor(False), torch.tensor(True)] is silently converted to [0,1], completes a physical tick and changes state SHA. Other examples: NumPy bool scalars, integral-valued float scalars; `life.present` accepts all of these *and* non-list/tuple dict/set/mask routes because it first performs `list(route_lock_ids)`; direct `tick` already rejects outer dict/set/tensor. Native forced-route masks are therefore interpreted as numeric zone identities, and arbitrary dict keys or unordered sets can become an ordered forced route. This is a declared integer-ID contract, not an accepted mask API.

Patch: retain a private copy of the active route in the router. Define one shared pure `validate_route_lock_ids` and call it in present, tick, and direct Cortex admission, before normalizing the input or advancing any physical owner; retain valid Python/NumPy integer lists and tuples, preserve length/range/uniqueness. No force-lock semantics, gate computation, ordering, weights, topology, physiology, or default learning changed. Deliberately reject previously accepted undocumented floats and tensor scalars; use explicit integer IDs instead. A bool mask is never treated as zone IDs.

## Independent tests and exact ordinary parity

Fixture: real tiny Flat (native 2×32, 64 input, seed19) and real standalone 3×32 Cortex (seed121), no mocked electrical frame, CPU only. Deterministic random seeds and actual `life.present` / `step` entrypoints. Dedicated regression file is also a runnable parity probe. Its 21 tests exercise raw invalid controls, exact unchanged exported state SHA and clocks, no torn-state latch, ownership isolation and next-tick liveness, valid NumPy integer tuple.

- Baseline dedicated suite: **17 failed, 4 passed**, same test file, as predicted.
- Candidate dedicated suite: **21 passed**. Final focused gate (last command below): **122 passed, 1 CUDA skipped**, 15.54 s.
- Ordinary paired probe: 5 actual Flat windows (2 ticks each; locked/unlocked, plastic/frozen), then 5 Cortex ticks (different valid routes; plastic/frozen). **20/20** hashes match (10 complete outputs, 10 complete runtime states, not excluding any field). Full JSON bytes equal with SHA-256 `1253d600c5d816c0aa02408722eb2e60a6e4e1a73d2620ff5d6dd7d7d477e43b`; see adjacent JSON.
- Wider suite initially including `test_dwell_refractory_continuation.py`: 131 passed, 1 CUDA skipped, 5 failed, 15 subtests passed. The exact baseline separately reproduces all 5 same failures in that file: 4 missing historical `reports/speech/SPEECH-004/run_experiment.py`, 1 missing explicit neuromodulatory reference in legacy training fixture; baseline 9 passed / 5 failed, 15 subtests passed. These are not candidate regressions.

Commands, using exact candidate or baseline checkout as respective cwd:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tests/test_night05_routing_identity.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night05_routing_identity.py --tb=short
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night05_routing_identity.py tests/test_wave40_router_telemetry.py tests/test_v20_temporal_i11_regressions.py tests/test_v20_cortical_clock.py tests/test_night02_mesh_recovery_exposure.py --tb=short
```

## Boundaries and priority

- Receipt isolation: E=5 I=4 C=1 R=1, score 15 (2E+2I−C−2R).
- Raw identity admission: E=5 I=3 C=1 R=1, score 13. No unsupported claim of occurrence on exact G3.
- Separate direct MoE batch check: freshly initialized three-zone owner takes B=2 input through first route selection but first column fails `soma_spikes must have shape [2,32]`; public integrated organism consumes one finite flattened sensory vector and does not expose a batch-of-organisms owner. Treat this as a deferred batch-owner admission/semantics question (not proof of working batched native dynamics). Do not broadcast old events or fabricate equivalent independent recurrent states. No patch in this round.
- No GPU, checkpoints, training, main, push, or default scientific mechanism modifications. Only CPU fixture evidence.
