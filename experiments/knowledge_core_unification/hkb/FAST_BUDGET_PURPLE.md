# PURPLE · Structural Gram planner and bounded ephemeral cache

Detached acceleration of `BudgetMemory` from `BUDGET_PAGES_PURPLE.md`; persistent page codec, address/provenance semantics, objectives and byte budget unchanged. `FastBudgetMemory` is a separate experiment, not the default and not native integration. No runtime, main or shared multidimensional changes. The stock allocator is a direct equivalence oracle, not a held-data target.

## Mechanism and proof boundaries

1. Structural cache keys consist of width, codec, ordered exact address/mask signature and per-cache binding seed. Cache instance is tied to current owner namespace and seed; replacing untrusted memory or changing seed/namespace discards it. Source proof contents, field values, query labels and test outputs never enter the geometry cache. Raw columns are read-only. Source refresh remains the existing source scan and exact pin validation. Every newly admitted page still uses `HybridPage.unbind()` with exact SVD/rank/condition/residual checks and exact source witness values. Cache is never authority; even a bad cached candidate cannot produce authorized output.
2. For each sorted start and width, append bound Gram by blocks `[[G,AᵀB],[BᵀA,BᵀB]]`. In hybrid mode the reserved ordinal anchor count grows from `n` to `n'`: subtract `ΔᵀΔ` where `Δ` contains newly reserved rows of prior relational columns, then append cross/new Gram on remaining rows. Normalize by `width/(width-n')`; direct anchors are separate identity. Thus prior column construction and prior inner products are reused. Condition certificate uses Gershgorin upper/lower bounds; any two-column correlation above `(κ²−1)/(κ²+1)` yields an interlacing lower bound on full condition. For ambiguous candidates, Cholesky of `G-shift I` with an explicit backward residual bound certifies `λ_min(G) ≥ shift−eps`, where shift exceeds Gershgorin upper /32². If this fails, evaluate Gram eigenvalues with conservative FP margin; near threshold use exact stock SVD. The FP margin `1e−8 ||G||∞` is an engineering guard, not a formally machine-certified interval. Empirical decision equivalence and exact selected-page SVD are separate safeguards; a rare false conservative refusal has not been ruled out in all numerical regimes.
3. Exact serialized page cost = `8*width + len(empty page envelope) + Σ(slot_wire_bytes + 1)`. Minimum suffix cost = `2048*ceil(4*unknown_facets/256) + Σ(slot_wire_bytes+1) + one envelope` for each nonempty bucket. Here `unknown_facets` means the number of known paired facet records remaining, each four raw coefficients; no future field value enters selection. Prune impossible prefix/suffix budgets and reserve lower bounds for untouched other groups. Pareto retain exact original ordering/byte/work objectives; compact backpointers avoid retaining a separate full path tuple per prefix state. No approximate beam or changed admission capacity.
4. Bounded ephemeral read-only-column LRU charges array bytes plus serialized structural key bytes; scalar condition LRU uses a canonical SHA-256 digest of the complete structural signature, a fixed 32-byte key plus 8-byte scalar. Defaults 8 MiB + 1 MiB. Full tuple-key cache remains an explicit ablation with 4 MiB scalar budget. Digest collisions are assumed cryptographically negligible; even a collision cannot establish a fact because selected pages undergo exact verification, but it could affect allocation choice or refusal. Python object overhead, shared Walsh basis, temporary Gram/Cholesky/eigen BLAS workspaces and DP node objects are not included in that cache accounting; measured fresh-process `ru_maxrss` gives aggregate high-water of all source/backend/workspace/OS allocations. `peak_prefix_arrays_modelled` counts old/new matrix arrays during append (including views, conservatively), `peak_prefix_live_bytes` counts both width accumulators, and `peak_chol_arrays_modelled`/`peak_eigen_arrays_modelled` count visible intermediate arrays. These peaks are distinct, not an exact simultaneous process peak. Decision cache stores only scalar condition/refusal; no per-layout factor retained after planning. `planning_accounting()` is mutable instrumentation of a shared ephemeral cache across trusted generations, not part of immutable memory digest.

## Exact replay and source stress

### Prior-panel exact replay

All 12 arms (three original seeds × two mask regimes × two objectives) reproduced the old planner byte-for-byte across acquire/growth/revocation: **36/36 generations**, **1,044/1,044 exact live positive reads +72/72 negative**. Previous-world replay is not a new independent corpus. Observed medians (seconds, three seeds):

| regime/objective | cold old→fast | growth old→fast | revoke old→fast |
|---|---:|---:|---:|
| sparse_skew/latency | 1.972 → 0.070 | 2.272 → 0.055 | 1.947 → 0.038 |
| sparse_skew/memory | 2.045 → 0.075 | 2.270 → 0.061 | 1.924 → 0.049 |
| mixed/latency | 1.793 → 0.590 | 0.758 → 0.243 | 0.172 → 0.059 |
| mixed/memory | 1.807 → 0.660 | 0.758 → 0.280 | 0.173 → 0.061 |

Sparse tight suffix budget cuts 276 width candidates, leaving 50 structural condition decisions; mixed has 426 decisions and no byte prunes. This explains the much larger sparse speedup without changing the optimization objective.

### Independent real source-registered stress

Three new seeds: 20411 (100 records, 50 dominant), 20417 (300 records, 72 dominant), 20431 (1,000 records, 72 dominant). Dominant scope combines 1–8-facet records and rare contexts; remaining 24-record buckets mix 2–64 facets. Two declared source witness groups per record; actual `KnowledgeBody` writes and current pin validation, not native physiological evidence. Budget chosen from cold stock HKB footprint +4,096 B; fixed through revision, new source insertion and revocation. Every pair of planners has identical admitted pages/generation bytes at each phase (12/12). Both decoded **5,603/5,603** complete expected source-backed fields across all stress phases, zero extras; max absolute reconstruction error ≤7.22e−15. Actual read entry-point samples: old 409 positives +17 negatives, fast 411 +15 (sample selector later expanded to explicitly include revoked address and deduplicate negatives), all exact; final fast direct revoked checks report missing. Every measured adaptive generation stayed within its declared byte budget.

| source records | cold old→fast (s) | revision old→fast (s) | growth old→fast (s) | revoke old→fast (s) | persistent cold bytes | process max RSS old→fast (KiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 18.292 → 4.945 | 0.028 → 0.021 | 16.029 → 1.843 | 15.179 → 0.412 | 107,609 | 48,516 → 72,916 |
| 300 | 41.165 → 11.724 | 0.058 → 0.076 | 26.719 → 2.341 | 26.239 → 0.483 | 442,328 | 56,888 → 82,908 |
| 1000 | 91.347 → 30.266 | 0.217 → 0.218 | 27.035 → 2.503 | 26.332 → 0.636 | 1,663,364 | 100,600 → 126,764 |

At 1,000 records: cold **3.02×**, growth **10.8×**, revoke **41.4×** faster; same-mask refresh unchanged (source scan and exact rewritten page, no planner work). Fast revision retained 734/735 old page objects; growth retained 731; revoke retained 722. Exact source postings scanned 1,214→1,214→1,216→1,215: **not** a source-index refresh optimization. Maximum observed process peak is 126,764 KiB vs old 100,600 KiB; the new cache/workspace overhead is real even though persistent bytes are identical. These are single-CPU-thread measurements on a shared parallel research environment, not isolated production latency.

| source count | cold structural decisions | Gershgorin accept | Cholesky accept | eigen solves | exact SVD boundary fallbacks | warm cumulative cache hits / decision evictions | measured peak column + decision modeled bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 3,812 | 529 | 3,009 | 274 | 0 | 5,540 / 0 | 8,386,939 + 192,960 |
| 300 | 7,616 | 1,346 | 5,539 | 731 | 0 | 9,118 / 0 | 8,388,202 + 349,520 |
| 1000 | 15,368 | 3,959 | 9,561 | 1,848 | 0 | 9,118 / 0 | 8,388,174 + 659,600 |

At 1,000 records the largest measured prefix append array model is 11,841,496 B, both-width live array model 7,334,760 B, Cholesky temporary array model 6,528,640 B (distinct peaks, not simultaneous exact sum). Candidate decision cache fixed digest avoids repeated long tuple keys. In the historical full-key Cholesky stress, 300/1,000 records had 13,143/20,873 decision evictions and zero warm hits despite 4 MiB model cap. Final digest mode has 9,118 hits and zero evictions at both sizes, with peak scalar modeled 349,520/659,600 B respectively. Final revoke times 0.483/0.636s vs full-key 5.989/6.044s. All generation hashes match across those variants.

### Cache pressure (layout only, 100 structural records, fresh seed 20501)

All four configurations select exactly the same cold and insertion-plan digest and costs (128,073 B →128,215 B). This panel changes only cache policy; all use final Gram/Cholesky geometry. One repeat per policy; timing not statistically replicated.

| cache | cold s | warm s | peak column modeled B | peak decision modeled B | process RSS KiB |
|---|---:|---:|---:|---:|---:|
| none | 4.615 | 4.766 | 0 | 0 | 59,304 |
| small | 4.665 | 2.194 | 2,092,331 | 187,440 | 62,908 |
| default | 4.470 | 2.208 | 8,387,016 | 187,440 | 68,268 |
| full | 4.545 | 2.076 | 8,387,016 | 4,003,841 | 70,056 |

Small 2MiB column /256KiB decision cap is attractive for ≤100 records (similar warm speed, lower RSS than default). Full-key mode retains the same decisions at 100 but consumes ~4 MB modeled decision-key bytes vs compact 187 KB. At 300/1,000 use the measured default 8 MiB + 1 MiB unless a different cache resource budget is requested. Zero-cache mode retains exact plan but warm latency is close to cold.

**30/30 combined focused tests** (4 fresh fast-planner tests). New tests compare 614 candidate accept/refuse decisions across random and repeated masks, exact old/new Pareto layouts under six budget/objective combinations, generation and source after revision/revocation, compact/full digest equality, explicit cache eviction and foreign seed refusal. Stress replay and all raw measured records aggregated in `fast_budget_results.json` by `fast_budget_collect.py`. Largest tested catalog 1,000 records with 72-address dominant bucket; no exhaustive 1,000-address single-bucket worst-case bound.

Reproduce from repository root with Python/NumPy:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.hkb.test_distributed experiments.knowledge_core_unification.hkb.test_hybrid_pages experiments.knowledge_core_unification.hkb.test_budget_pages experiments.knowledge_core_unification.hkb.test_fast_budget_pages -q
python -m experiments.knowledge_core_unification.hkb.fast_budget_replay
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 100 20411 stockplanner
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 100 20411 fast
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 300 20417 stockplanner
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 300 20417 fast
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 1000 20431 stockplanner
python -m experiments.knowledge_core_unification.hkb.fast_budget_stress 1000 20431 fast
for config in none small default full; do python -m experiments.knowledge_core_unification.hkb.fast_budget_cache_probe "$config"; done
python -m experiments.knowledge_core_unification.hkb.fast_budget_collect
```

This is planner, persistent-format and source-lifecycle research only. No HKB improvements over exact direct flat addressing, no native Flat, spikes, natural free HKB answer/EOS or learned Θ improvement. No activation/default change. High-cost largest bucket remains a bottleneck; no claim of unbounded scalability or certified worst-case FP behavior.
