# V6 reduced-fixture tensor payload audit

**As of 2026-12-11 05:08:47 UTC.** Static source-derived estimate only: no model was constructed, no checkpoint was loaded, and Torch was not imported for this audit. This does not substitute for an RSS/commit peak measured inside the protected model process.

## Scope inspected

The registered disposable fixture in `runner_v6/fixture_v6.py` constructs a two-column cortical route with `n_columns=2`, `neurons_per_column=32`, `n_in=64`; SON width 32; a six-token SLL output dictionary; 64-dimensional plateau readout; 32-word predictive readout; and the default integrated-organism subsystems. It creates the real GPT-2 BPE/VSA encoder. It does **not** call the full `Core` constructor or load a checkpoint. Production is unchanged.

## Selected exact dense tensor payloads

The following byte counts are direct shape arithmetic from the pinned constructors (float32=4 bytes; boolean/int8=1; int16=2). They cover named dense arrays only, not allocator, Python objects, transient operators, module imports, or all small runtime state.

| Component | Fixed shapes / calculation | Payload |
|---|---:|---:|
| Three cortical synapses per column | `2 × (32×64 + 32×32 + 32×32) = 8,192` edges; 11 float32 plus boolean mask, int8 scaffold, and two int16 edge fields = 50 bytes/edge | 409,600 B (400 KiB) |
| Shared branch-kernel cache | `_branch_kernel` is LRU-cached; unique input widths 64 and 32: `(64² + 32²) × 4` | 20,480 B (20 KiB) |
| Hashed VSA encoder | `8×256×32` float32 micro-weights | 262,144 B (256 KiB) |
| VSA output projection | `64×2,048` float32 | 524,288 B (512 KiB) |
| VSA base-token index | `2,048×8×5` uint8 plus 8 int64 offsets | 81,984 B (80.1 KiB) |
| Hippocampal core weights | 118,784 float32 entries from configured `EC=64, DG=256, CA3=128, concepts=32` matrices | 475,136 B (464 KiB) |
| SLL projections | `32×256 + 256×128 + 516×6` float32 | 176,224 B (172.1 KiB) |
| SON reservoir/readout named matrices | `32×8 + 32×192 + 32² + 3×32 + 3×32` float32 | 30,464 B (29.8 KiB) |
| Plateau readout fixed projectors and SDR usage | `16×64 + 256×64 + 64×64 + 2,048` float32 | 94,208 B (92 KiB) |
| Predictive readout | `32×64 + 256×32 + 32` float32 | 41,088 B (40.1 KiB) |
| Bio-RWKV K/V/R matrices | `3×64²` float32 | 49,152 B (48 KiB) |

Subtotal for these selected known arrays: **2,164,768 bytes (about 2.06 MiB)**. The value is intentionally an inventory subtotal, not a total-process estimate; small vectors, interneuron matrices, optional bookkeeping and transient activations are not included.

Two design details matter for interpreting the resource gate:

* `SBCVSAShardedHippocampus` stores its declared 9,600-episode capacity in Python dictionaries and lists; constructor inspection shows those containers start empty, so that capacity is not preallocated as a dense tensor.
* The tokenizer/VSA code uses sparse base-token indices and a 65,536-weight hashed microbank, not a `[50,257, 2,048]` dense lexical table. Its Python vocab/merge maps and eventual SDR cache have separate object-memory costs; the source caps the word-SDR cache at 8,192 entries (a theoretical payload ceiling of 64 MiB if every entry holds a full float32 2,048-vector), but this estimate does not assert that the run reaches that ceiling.

## Resource conclusion

The visible persistent neural tensors in this reduced, checkpoint-free fixture are small compared with the fixed **2,000,000,000-byte protected process-cap floor**. Therefore the currently closed gate is not explained by the declared matrix dimensions alone. The unknowns are Python/Torch import commit, tokenizer/object overhead, temporary forward allocations, and Windows Job Object accounting; these require an actual protected run and must not be inferred from this static audit. The independent host-availability floor remains **5,500,000,000 bytes** and is unchanged. Do not bypass either threshold based on this estimate.

## Python tokenizer object measurement (05:13 UTC)

`audit_v6_tokenizer_object_memory.py` reconstructed the fixture's duplicate Python tokenizer indices from the exact project assets in an isolated Python 3.14.6 process under the fixed `limited_run.py` 13% RAM / 30% CPU cap. It retained three 50,257-entry vocab maps (worker, VSA, fixture), two inverse maps (VSA and fixture), two 50,000-pair merge-rank maps, and 48,208 merge-child entries. `tracemalloc` reported **54,380,769 current bytes** and **55,691,577 peak Python-heap bytes**; the limiter reported **0.15 GB process peak**. The script imported no Torch and instantiated no model. The raw result `v6_tokenizer_object_memory_v2.json` includes SHA-256 pins for vocab, merges, tokenizer, VSA source, fixture and TRAIN plan; the three tokenizer-asset hashes match `train_plan_v6.json`. Run log: `v6_tokenizer_heap_v2_limited.log`. This narrows the non-Torch tokenizer-object contribution, but cannot estimate Torch import, tensor allocator, or protected model RSS.

## Source pins used

* `runner_v6/fixture_v6.py` — `6163559b5453375b7d4e98017abceaa2b0285db43e82b8d8f8de6b84185a1f8a`
* `output/v6_project_overlay/ziwago/cortex/spiking_language.py` — `ec10fd775190e054d8d54dd34248126f29aa3d9ef346637b30eae6e6e45130c4`
* `output/v6_project_overlay/ziwago/cortex/moe_cortex.py` — `491adf2654d8a3ed27e5bc0e41b8dc8f40de91f3a3095164c727cc4628b47231`
* `output/v6_project_overlay/ziwago/core/synapse.py` — `5963267340054c417213cfe8b700cda968ca09323b8e314849f537bd38a85d20`
* `output/v6_project_overlay/ziwago/memory/hippocampus.py` — `69d6944cb226998f44561268c12e060d158ef62e2ace2ce48c711a6aabaa302f`
* `output/v6_project_overlay/ziwago/cognition/language/readout.py` — `04833d672425952b63516a92054a59b47fb73b11654dd4a1db09091a1c06c5ae`

No scientific arm, seed, physiology, production source, checkpoint, limiter, or model slot was changed or consumed.
