# Exact evaluation throughput and bounded native lexical retention

2026-12-27. Current main at intake [`cad6c5d7aba3f75a7682516649ec79fb3de0924f`](https://github.com/GitMaxer/lane1beta/commit/cad6c5d7aba3f75a7682516649ec79fb3de0924f), after combined research promotion/packed SLL readbacks. Source `flat.py` evaluation code unchanged relative to `1a055539`, but physics/runtime changed elsewhere; historical benchmarks were on earlier SHA and are not combined. Fresh disposable real Flat `16×1024`, public GPT-2 BPE/VSA, stock physics, automatic routing, no master/private data, no production source change. All experimental instrumentation owner-scoped, reversible and disabled outside this standalone probe.

## CPU: private lossless synapse compression vs direct tensor snapshots

Actual `pure_neural_generate_response` under production `evaluation_context(external_backup_cache=...)`, 4 original short prompts, three real BPE candidate IDs (red, blue, EOS), seed71, CPU PyTorch 2.14.1+cpu, 2 threads. Candidate `unpacked_cpu` changes only private transient `export_runtime_paths(... pack_synapses=True)` to `False` in disposable process; ordinary source logic, validation, version guards, disk before-images, exact runtime and RNG restore remain. No compressed representation is skipped in restore; ordinary snapshot clones replace it. Each evaluation checks full runtime digest equals the same original anchor (hash time excluded from timing). Both arms 4/4 exact before-image restores and 4/4 identical raw committed decision traces, response, finish and physical tick count. First cold-cache window reported in receipt, median of subsequent 3. No GPU extrapolation or production activation.

| CPU warm evaluation | Stock lossless packing | uncompressed private snapshots |
|---|---:|---:|
| Median wall s | 3.089 | 2.075 |
| Enter s | 0.569 | 0.584 |
| Native decode s | 1.693 | 0.678 |
| Exact rollback exit s | 0.793 | 0.798 |
| Peak observed process RSS MiB | 2551 | 3304 |

**1.49× whole-evaluation speed, ~2.50× native decode**, +753 MiB RSS, full state/outputs verified. Not an increase in cortical learning rate or change in physiology; practical opt-in when memory budget allows, not a universal default. CPU cProfile of one separate stock pass: 192 `zlib.compress` calls (~.673 s inclusive), 7,305 `torch.equal` (~.450 s), 16 overlap safety preflights (~1.0 s inclusive), 384,769 runtime-tree load calls. Profile adds instrumentation overhead; timings not additive. Focus next on GPU byte-equality dispatch and avoiding unnecessary snapshot traversals without weakening storage alias/rollback invariants.

Native regression tests under the temporary CPU unpacking intervention: `test_wave28_restore_integrity.py`, `test_wave34_native_generation_rollback.py`, `test_phase1_tick_atomicity.py` — **14 passed**, including pending-credit and exact restore contracts. Not the entire suite. Raw `cpu-full-evaluation.jsonl`, `cpu-full-evaluation.stderr`, `cpu-unpacked-contract-tests.log`. Scope of the optimization is private runtime snapshots only, not public checkpoint format. `exact_eval_comparison.py` reproduces both arms.

## GPU and actual lexical baseline

Additional CUDA batched byte-comparison test and CPU native lexical acquisition/retention are underway. No claimed GPU acceleration or established baseline until results are verified.
