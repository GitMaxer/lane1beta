# Deep P1: detached immutable selected-resource history

**Local integration proposal; no runtime owner integration.** Base `5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f` (native runtime SHA `ba151fefaf358d163ac48210134d3de54ee6be99ccc4cec94e3b61bd4ccf87b1` unchanged). Research inspiration: exact Deep branch #42 `6990a2144d48ebe8288675fbf3962b93e69c4141`, `ziwago/research/{resource_owner_timeline,tensor_tree_history,streaming_owner_history}.py`. Those mechanisms depend on wider tree/archive/owner operations; this deliberately does not import, replace or qualify them. It is a standalone exact-value reference for a fixed subset of resource tensors before a future owner-history integration is considered.

## Contract

* Fixed explicitly named flat fields, exact supported dense CPU dtype and shape, canonical generated source/geometry/time-period/byte-order manifest. Source SHA is an external identity label, not authentication. Absolute nonnegative integer observed ticks strictly increase; gaps are retained as gaps, never reconstructed. Retrieval is exact only at a retained observed tick.
* Input tensors must be plain contiguous exact-sized storage with zero offset, not views, with no overlapping supplied spans. Nonfinite values and noncanonical boolean bytes reject. Capture checks version and storage stability in the staged operation. Caller must be quiescent; there is no guarantee against an invisible external alias, DMA, concurrent caller or mutation that bypasses Torch version tracking. No owner/checkpoint/archive/parser API or file access.
* Typed immutable raw byte content deduplicates only on exact dtype/shape/bytes, including signed zeros and subnormals. Hash collision alone never authorizes reuse. Independent returned tensors own their storage; neither caller mutation after append nor retrieval mutation changes stored observations.
* Invalid/over-budget append is rejected before logical state commit; the capture limit is checked before any byte copy. Explicit discard releases only unreferenced blobs; it does not rewind the last observed tick. No implicit eviction. Hard protective limits are 64 MiB retained logical bytes/capture bytes, 4096 frames, 32 fields. Defined retained logical bytes = unique raw payload + canonical header + 8/tick + 32/field reference + per-blob metadata (50 + 8×rank). The accounting is not Python allocator/object, transient copy, caller storage, Torch allocator or whole-process RSS. Temporary append memory is not bounded by the retained-content budget.

## Evidence (public synthetic CPU tensors only)

Focused suite: **25/25 PASS** in 0.11 s (outer elapsed 0.616 s, peak process RSS 252,096 KiB including Python/Torch/test runtime, not a memory-savings claim). Reference randomized coverage, scalar/int/bool/FP32/FP64 raw bytes, signed zeros/subnormals, ownership, overlapping storage, geometry/source/tick/limit rejection, transactional failed/retry and simulated hash collision/version mutation were tested. One unrelated dependency deprecation warning.

Synthetic benchmark (seed42, one thread): 128 observed frames, 3 fields, 384 exact retrieval comparisons per mode. All 768 comparisons and all survivors after explicit half-prune were exact. Naive raw payload reference 1,179,648 B per mode.

| pattern | unique payload bytes | defined logical retained bytes | after explicit half-prune logical bytes |
|---|---:|---:|---:|
| repeated 4-state resource values | 33,792 | 48,055 | 41,399 |
| changing resources, constant mask | 1,049,600 | 1,080,231 | 540,839 |

Repeated geometry yielded 24.55× lower defined logical retained content than naive raw payload; unique mode gave only 1.09×. These are selected synthetic data ratios, **not** whole-owner/archive/process memory, performance or native equivalence. No GPU, checkpoint, native integration or default behavior tested or changed. Timing is descriptive only, no claim of speedup. See `synthetic.json` for counters and exact sizes.

Run `python -m pytest -q tests/test_immutable_resource_history.py` and `python -m tools.probes.benchmark_immutable_resource_history --out /tmp/immutable-resource-history.json` from the repository with Torch/NumPy installed (benchmark writes the explicitly requested synthetic JSON output; primitive itself has no file API). Source is detached in `tools/probes/`; no native tests or runtime paths changed. Future separate gates would need actual selected native resource provenance, explicit ownership/quiescence and lawful readback, real resource repetition/retained accounting, host/GPU behavior and transient cost, before any live-owner adoption.
