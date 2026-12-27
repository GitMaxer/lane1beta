# Round 12 — avoid redundant overlap before-images, preserve rollback identity

Exact baseline 1c4a760c7f26fe6581be765cecfebda326ebfb00; CPU PyTorch2.6.0. Scope runtime restore's overlap preflight, not checkpoint format/owner architecture.

## Actual source of redundant allocations

`_prepare_overlap_safe_sources` protects snapshot tensors sharing destination storage with a possibly different receiver field. The baseline uses `copies.setdefault(id(saved), saved.detach().clone())`. Python evaluates the clone argument even when the owner ID is already present; repeated references to the same saved tensor therefore allocate/copy full redundant before-images, then discard them. It is not safe to eliminate the first copy: crossed receivers may overwrite the snapshot's original storage before a later field is restored.

Actual native reproduction: real tiny Flat, two 262,144-element FP32 tensors x/y (1 MiB each), added controlled shared core fields a=x, b=y and seven references to y in an alias list. Public lightweight `export_runtime_state(reuse_tensors=True)` preserves x/y source identities. Swap destination a=y, b=x and replace current alias list with independent destination tensors. Call actual `load_runtime_state(..., remove_missing_attributes=True, _transactional=False)` (internal restore seam, no on-disk backup). Instrument only clones of x and y storage. Baseline clones [1,8], candidate [1,1]. Both must still protect two independent source owners. Raw complete exported runtime SHA before expected restore and both final receivers equals `1681d5d3065d22bd78a2af7228df7d202802f5c03623d6575e45b4eb3d350a48`; alias multiplicities [1,8], destination version deltas [1,1] exact. The original source storage may be overwritten by the crossed restore exactly as before; we compare to pre-mutation expected digest, not a post-mutation snapshot alias.

Change is one explicit memo-membership guard before storage lookup/clone, keyed by saved tensor object identity, exactly the existing first-clone rule. No merging by backing storage address (views can cover different bytes), no removal of necessary clones, no snapshot format or restore policy changes. A previously exact matching saved/current owner still gets copied if another occurrence later needs overlap protection. Independent source views and raw signed-zero/NaN payloads tested.

## CPU measurements

Controlled same-size x/y with 24 repeated saved aliases: 26 theoretical/actual source copies → 2 (24 MiB transient copy allocation/traffic eliminated per preflight). Does **not** imply lowering peak retained memory by 24 MiB, because baseline redundant temporaries are short-lived. The saving is allocation and copy volume, in this specific overlap-heavy graph.

Two-thread CPU, eight alternating repetitions×8 isolated preflights / ×2 actual native tiny Flat restores, same source relationships, exact full state and alias identities after each actual restore. Actual runtime measurement excludes setting up the snapshot and excludes transactional disk backups; includes public validation and all native restore sections.

| Scope | Reference median ms | Candidate median ms | Speedup |
|---|---:|---:|---:|
| Isolated overlap preflight | 25.66795 | 6.11329 | 4.19871× |
| Actual tiny Flat restore, artificial heavy source overlap | 168.59468 | 124.61301 | 1.35295× |

Shared-host timings noisy (raw repetitions included), deterministic allocation-count reduction is the primary evidence. No claim for ordinary no-overlap restore, standard full G3 or GPU. Unchanged no-overlap code only performs a membership check when visiting each tensor, all actual clone semantics identical.

## Tests

Dedicated baseline **3 failures, 1 pass** (clone-count assertions), all baseline identity/raw-state assertions pass. Candidate **4/4**. Includes native public Flat restores with 2 and7 aliases, crossed direct source swaps with signed -0 and a noncanonical NaN payload, distinct overlapping source views not merged. Actual native receipt including versions and alias identities in adjacent parity JSON.

Commands:
```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tests/test_night12_snapshot_overlap.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=tests:. /tmp/nightlab-cpu/bin/python tools/probes/night12_snapshot_clone_bench.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /tmp/nightlab-cpu/bin/python -m pytest -q tests/test_night12_snapshot_overlap.py tests/test_v22_checkpoint_memory.py tests/test_runtime_paths.py tests/test_wave12_runtime_portability.py tests/test_rfnl_rollback_repro.py tests/test_wave34_native_generation_rollback.py --tb=short
```

Priority E5 I3 C1 R1 = **13** (2E+2I−C−2R): exact allocation and overlap-heavy owner savings, not a general snapshot acceleration. No GPU, checkpoints, main, push, external trainer or scientific/default state rule changed.
