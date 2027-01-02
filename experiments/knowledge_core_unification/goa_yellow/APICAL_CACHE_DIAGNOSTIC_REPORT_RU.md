# GOA-YELLOW – apical cache ownership and separate diagnostic equivalence

## Read-only stock audit

Pinned current stock source (GOA-yellow `089f0884`; source blobs unchanged from prior runtime checks):

- `ziwago/organism/flat.py` `947a807c9b37cfa88b89627b2d444132a089575d`
- `ziwago/cortex/moe_cortex.py` `090676bc97cb4fca1d0b8289bf65e7743ab3c237`
- `ziwago/cognition/language/readout.py` `54dfef530bb2d56eaf2d9f72819e63b93be94e60`
- `ziwago/cognition/language/parts/readout_math.py` `120a08d9e16ded256a140f378d7be3593ea1ed36`
- `tests/test_nightlab_round04_apical_cache.py` `954e62483395da91e7907ab91be42f839d71f9ae`

`Flat._language_apical_memory_stamp` stores exact tuple `(dependency_name, id(tensor), int(data_ptr()), shape, dtype, _version)` for six dependency tensors or `(name,None)`. Ordinary full-runtime export includes `_apical_episode_cache` with that exact serialized stamp. A full snapshot restore can restore historical cache dict bytes but **not** the process-local `_APICAL_CACHE_ADMISSIONS` proof of the new dict/cache owner. Stock live reuse requires exact cache object, weak readout and all source tensor refs, PID, threshold, device, same query bytes, same current stamp, exact trace signature. Restored dictionary is rejected on this gate even when old id/data_ptr/version happen to match; fallback does real `resolve_episode_pole` against current tensors and current threshold, then obtains actual episode trace/status. Returned trace copied, not mutable owner alias. `load_runtime_tree` may keep a current tensor when shape/etc compatible or create fresh tensor when necessary; allocator IDs are *significant for live cache invalidation*, **not safe to ignore in runtime**. No optimization or stock schema changes proposed.

Existing actual CPU Round04 stock test suite: **12/12 passed** (3.10s), includes ordinary hit, threshold changes, invalid threshold refusal, trace mutation, copied receipts, forged restore with matching stamp, trace conflict/pruning, exact valid rollback and one test reaching actual physical stock Mesh path. These tests are stock provenance, not GOA efficacy evidence.

## Diagnostic equivalence only (`apical_cache_diagnostic.py`)

`capture_requalified_cache(core,query)` requires exact actual stock Flat/readout and finite 64D query, paused owner. Observes the genuine existing `resolve_episode_pole` call via temporary symmetric read-only spy: exactly **one real fallback**, then same-query lookup with **zero further real resolver calls**. Already-hot cache refuses capture (no measured fallback). Stock first lookup may update its own cache; full noncache state, clock and untouched second-hit full snapshot verified exact. The current stock weak owner/readout/source admission, PID, threshold, device, query key and receipt signature plus actual resolver-returned pole/resonance are checked. Snapshot serialized stamp must equal the exact live stamp and known six-row schema; each tensor row checked against its expected dependency name/shape/dtype/version.

Only then a **separate diagnostic digest** is produced from a shallow copy of the exact snapshot path `_apical_episode_cache.memory_stamp`, replacing *only* slots 1/2 (`id`, `data_ptr`) of each verified tensor stamp with explicit markers. No live state or original serialized data is modified. Both full raw before and after snapshot hashes retained separately. Tensor content, ordered source names, shape, dtype, **version**, query bytes, threshold, trace/status/resonance, full remaining runtime, RNG, clock all stay in the comparison. `compare_requalified_cache` compares already observed capture records; not authentication of arbitrary externally manufactured records, never use as a parent pin, acquisition receipt, cache lease, physical efficacy proof or execution authorization. It does not normalize historical cache receipts before actual requalification, and does not retrospectively declare earlier full-state mismatch equal. The temporary method instrumentation is restored; no physical tick, HKB read, source mapping, plasticity or native hook.

## Actual stock tests

`test_apical_cache_diagnostic_optional.py` uses existing disposable actual Round04 fixture. **2/2 tests passed** (2.311 s):

1. Initial cold fallback→hit, already-hot capture refusal (exact state unchanged), content-identical fresh tensor replacement invalidates weakrefs/stamp and forces actual new fallback→hit. Full raw post SHA differs, allocator-only diagnostic SHA equals; exact source content/query/receipt/threshold/clock. Same-owner full restore verified raw pre hash exact and fresh stock fallback→hit, requalified diagnostic equality. 3 actual fallbacks + 3 subsequent hits, each hit adds zero resolver calls.
2. Full forged historical trace snapshot restores exact raw bytes with old stamp; first stock lookup actually falls back and recovers correct trace `[3,4,5]`, second hits. Forged **before** SHA retained separately, and only corrected **after** state compares diagnostically equal. Raising threshold to reject same query changes receipt/status, diagnostic unequal; lowering reopens. In-place value-preserving `add_(0)` source mutation keeps tensor content and query/receipt equal but increments `_version`: actual fallback and diagnostic unequal (version not masked). Real stock trace update `[8,9]` forces fallback and diagnostic unequal. No physical tick attempted (explicit tick-denial observer); no claim of semantic proof or local event production.

The preceding two-source stock readout remains an independent negative: 0/32 read Events eventful, 0/2 dose-comparable wrong-source causal comparisons; exact initial/restore parent, actual physical repeat 2/2, but final full-state mismatch for one query due two allocation-stamp ints. **Do not use the diagnostic digest to promote that mismatch to raw equivalence or physical utility.** It only shows why such process-local metadata can be distinguished from actual current retrieval receipt in a separately measured requalification. Test is optional stock CPU; no GPT2 assets/weights required.

```bash
GOA_RUN_STOCK_NATIVE=1 GOA_STOCK_TEST_DIR=tests \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
python -m unittest experiments.knowledge_core_unification.goa_yellow.test_apical_cache_diagnostic_optional -v
```
