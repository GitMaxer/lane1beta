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

## T4: batched exact byte equality preflight (negative speed result)

Same current main, actual 16×1024, 4 prompts, seed71, T4 free Colab. Disposable wrapper preserves **original overlap safety preflight** and only precompares independently-owned contiguous CUDA current/saved bytes, source storage disjoint from all live restore targets and target not shared by another live view. Per-pair exact bytes (NaN payload/signed zero included), scalar booleans collected into bounded stacks of 128, one host copy. On actual reuse, validates weakref object identity, both _version values, shape, dtype, device, stride, storage offset and data pointer; any changed/unknown/alias/packed/noncontiguous/host pair falls back to native equal. Single-owner restore only; no concurrent raw-storage writers supported. Does not skip validation, version checks, disk backup, restoration, or error paths. CUDA unit probes: exact signed zero/NaN payload difference, mutation after preflight via normal version change, overlapping view exclusions, swapped source restore all passed. Four native free traces and full runtime digests exactly match stock, all 8 evaluations restored same anchor.

| T4 warm median 3 of 4 | Stock | Batched byte comparison |
|---|---:|---:|
| Total evaluation s | 3.184 | 3.362 |
| Enter s | 1.045 | .913 |
| Decode s | .933 | .818 |
| Restore exit s | 1.295 | 1.652 |
| Peak GPU allocated MiB | 2928.06 | 2928.29 |
| Max process RSS MiB | 2897.8 | 2911.5 |

Batched exact equality makes 28,520 precomparisons across 67 preflights, 257 packed host reads, 28,485 cache hits and 55 native CUDA fallbacks. But **~5.6% slower** in this short warm mixed workload; additional Python tree traversal, kernels and identity guards exceed the sync savings. Do not activate. Both arms exact same native results, so scientific conclusion is about implementation cost, not changed physics. The per-eval forensic full-state SHA-256 takes an additional 7.68–8.90 s on this T4 host (separate from measured evaluation); cold disk before-image 1,425,014,784 bytes per cache, 1 miss +3 hits. Raw GPU cProfile: `locate_versioned_tensors` 464,021 total traversals (~1.554 s cumulative under profiler), `disable` 366,031 (~1.489 s), `torch.equal` 7,306 calls (~.344 s), full tree validation ~.836 s. Thus target redundant diagnostic traversals rather than GPU comparator batching. This explains why many exact digest checks on remote GPU are disproportionately expensive; do not turn off restoration or mutation guards. One isolated T4 runtime deleted, active count 0. `gpu-full-batch-evaluation.jsonl`, guard and stderr record all results.

## First acquired and retained exact native lexical skill at 16×1024

`native_lexical_retention.py`: real public GPT-2 BPE, current main `cad6c5d`, native stock Flat, seed71 CPU, five actual candidate output IDs (green/yellow/orange/purple/EOS). Disjoint original train and heldout text templates; each relevant color appears explicitly in each prompt, so this is a **constrained lexical identification/copy test**, not arbitrary semantic relationship or full-vocabulary language. Same native query prefill, physical Mesh output, native SLL features and W; no external inference decoder. Existing opt-in `mesh_recovery_extra_windows=1` applied equally to physical teacher capture and actual public greedy generation. CPU uses verified uncompressed private snapshots, exact read-only rollbacks; no forced spikes, no production checkpoint. No heldout rows enter any fit or retained statistics.

Learn A (green/yellow), then capture B (orange/purple) from the exact same physical owner with trained A readout. Fit A-only, B-only and cumulative sufficient-statistics A+B separately using native `LocalProjector` ridge=.1, frozen W between evals. Twelve genuine train events (6 colors and 6 EOS) for each family; A fit only train, B same. Cumulative sums FP64 Gram/cross/counts only, no A raw input/feature replay during consolidation. W is the **only** state changed by fitting, non-W full-state SHA remains identical across the entire experiment. No learned vocabulary growth from evaluation. All stage runtime digests restored exactly, all selected responses and physical ticks retained. Stats footprint here ~2.05 MiB for 516×516 FP64 Gram, 516×5 cross, 5 counts, excluding object metadata; no claim about full 50k dense cross scaling.

| Actual free content + learned EOS | A before fit | after A fit | B-only fit | cumulative A+B |
|---|---:|---:|---:|---:|
| A train | 0/6 | 6/6 | 0/6 | **6/6** |
| A heldout/new wrappers | 0/4 | 4/4 | 0/4 | **4/4** |
| B train | not measured | not measured | 6/6 | 6/6 |
| B heldout | not measured | not measured | 3/4 | 3/4 |

**A exact acquired =10/10; B-only retains 0/10, accumulated A+B retains 10/10 (including 4/4 heldout), with the same B outcome 9/10.** This is an actual native free response plus learned EOS retention measurement with nonzero acquired-skill denominator, not a component/teacher forced proxy. All A+B free rollouts terminate through learned EOS; one B heldout selects wrong color in both B-only/cumulative. Measured A train 26 / heldout 18 physical ticks after A and after cumulative; B train 27/heldout16; the B-only A responses still terminate, but wrong color. Full corpus scaling, learned hidden/hippocampal adaptation, unrestricted 50,257-token competition, relation/role composition and biological lifelong retention remain open. This test deliberately freezes non-W state and uses three-output A plus two not-yet-trained B columns; it does not claim whole-organism memory or semantic understanding. It is a useful verified positive baseline for expanding the lexical panel and then native plasticity/effective retention with robust heldout contrasts. Peak RSS 3343.1 MiB (Linux guard exit0). Exact receipts `cpu-full-lexical-native-retention.jsonl.gz`, `lexical-native-retention-summary.json`, source `native_lexical_retention.py`.

## Safer optimization: defer diagnostic path discovery and skip only primitive leaves

The GPU profile points at two traversals of hundreds of thousands of nodes, not just device equality calls. [`lazy-diagnostics-proposal.diff`](lazy-diagnostics-proposal.diff) is an **unapplied** two-part source proposal against `cad6c5d`: move `locate_versioned_tensors(snapshot)` from every successful entry into `if changed_before_restore` (the error-report/repair path); early return in `disable` only for exact scalar builtin types and `torch.Tensor`, which the existing code does not patch anyway. Keeps all backup capture/authentication, version and strict-content guards, pending credit checks, full snapshot validation and restoration unchanged. If a violation occurs, diagnostic path resolution still runs before attempted repair, and retained artifact semantics remain. CPU `lazy_unpacked_cpu` combines this separate diagnostic optimization with private unpacked snapshots (memory cost remains).

| CPU warm native eval, exact restored state | First same-process series | Corrected harness rerun |
|---|---:|---:|
| stock | 3.430 s | 3.197 s |
| lazy path scan only | 3.075 s | — |
| lazy path + primitive leaf short-circuit | 2.816 s | 2.588 s |
| lazy + unpacked private CPU snapshots | 1.804 s | 1.691 s |

Every arm 4/4 exact output+native decision+ticks and whole runtime digest restoration. Corrected CPU `lazy_scalar` reduces warm median ~19.1%, memory ~2546 MiB unchanged vs stock 2549; combined ~47.1% lower wall (1.89×), memory +739 MiB. CPU enter .575→.326 s. No output/source changes or default activation. Warm medians based on three windows, short single-seed fixture, no general confidence interval. T4 same host actual stock 2.986→2.808 s lazy scalar (~6.0% lower), enter .867→.451 s, 4/4 exact in each, peak ~2928 MiB GPU and ~2675 MiB RAM unchanged. Both T4 free runtimes deleted; active count 0. GPU battery of per-eval full digest still ~8–9 s separate; gain is on actual evaluation, not forensic hashing.

### Fail-closed mutation contract and harness correction

Initial transient patch compiled source using a copy of module-global bindings. On the full selected CPU regression set this produced **51 passed, 1 failed**: fault injection replaces `_write_runtime_tensor_backups` at runtime to corrupt the backup, but copied globals masked the injected writer; the expected corruption diagnostic did not fire (ordinary version guard did abort and restored intact backup). Untouched wave38 test module 6/6 passed. This is a **test harness defect**, not evidence that production checksum logic failed. Fixed the transient patch compiler to use the original live module globals by compiling under a temporary unique function name and removing that name after binding; retained exactly the proposed source transformation. Corrected harness ran all **52/52** selected tests (strict nonversioned content mutation, backup corruption/retention, pending credit, alias/owner exchange, exact rollback, path diagnostic) and repeated full CPU benchmark above with normal-path equality. GPU benchmark normal-path measurement used the first wrapper (no injected corruption); its native output/state agreement is verified but the corrected wrapper's fault-injection battery was run on CPU, not on T4. No silent reclassifying the initial failure. Raw failure/stock/corrected test logs, CPU initial and corrected receipts and GPU lazy receipts included.

**Recommendation:** review small lazy diagnostic proposal first (no memory growth); keep CPU unpacked as explicit memory-budgeted experiment. Reject GPU byte-comparison batching as tested. Avoid repeated whole-state digest on every ordinary probe only if using existing per-case transactional guards and explicit stage-level/spot-check verification; never disable native rollback or version/strict guards to improve timing. This independent testing branch does not promote source changes.
