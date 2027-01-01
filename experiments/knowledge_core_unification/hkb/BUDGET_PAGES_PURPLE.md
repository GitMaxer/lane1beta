# PURPLE · Budget-constrained mixed-width HKB allocation (detached)

Extends the prior experiment `HYBRID_PAGES_PURPLE.md` without editing its implementation or stock HKB/UKC. No runtime promotion; actual CPU tests on the same typed-atlas `KnowledgeBody` source protocol. Never infers authority from a decoded geometry; source facts must corroborate it.

## Planner

Candidate pages are chosen using **only source-qualified addresses, masks and binding seed**, not their measured field values, query distributions, held-out labels or future edits. Each candidate reserves exact serialized payload and directory bytes, considers 256D/512D and both ordinary Walsh binding and systematic ordinal/relational splitting, and rejects non-full-rank or condition >32. Multi-slot occupancy maximum is 90%; a valid singleton may occupy its full width. For every coarse bucket `(scope, time, predicate, from_role, to_role)`, the planner sorts addresses and computes nondominated contiguous partitions. Different contexts may share pages *within a bucket* to prevent singleton fragmentation; exact contextual identity still binds every address. It combines bucket Pareto frontiers under a global hard budget. The default objective is a deterministic dense-solve work proxy (equal per-address reads plus cross-context update cost), and `optimize='memory'` instead minimizes serialized bytes and uses work only as tie-breaker. The frontier is optimal only over these contiguous candidate partitions and explicit cost proxy, not arbitrary combinatorial layouts or actual wall time.

On acquisition the planner first selects a layout, then encodes current source facts, decodes and checks exact field values before publishing a generation. Revisions preserving the address/mask set retain the old layout and rebuild only changed page proofs; layout-changing growth/removal replans the touched bucket(s) with the remaining budget. Untouched buckets are not moved to make room. Reuse an identical old page only if source slot proof, address/mask, dimension, mode and trusted prior generation all match. Budget failure raises an explicit refusal; previous generation is stale after source changes and cannot provide stale answers. No silent loss/truncation or partial admission. Refresh still scans every relevant Atlas posting even for source-only changes; report `source_scan` explicitly.

A proof-independent geometry cache is bounded at 512 entries and stores scalar conditions/refusals only; no decoded field or target. Budget accounting covers serialized signal, directory, generation, epoch—not total resident memory, owner source storage, shared Walsh basis, Python overhead, candidate matrices or SVD temporary workspace. Thus this is a persistent-format byte constraint, not an actual RSS or compute guarantee. The separately measured cold planning cost is substantial; never call the algorithm on a hot read path. Direct levels inherit the systematic-coordinate erasure weakness.

## Experimental protocol

Three independent seeds 19121, 19139, 19157 in each synthetic regime; the two regimes reuse seeds but generate different content and mask schedules. `sparse_skew`: 28 addresses, 1–8 facets, 17 in a dense context and 11 rare contexts. `mixed`: 28 addresses with 1–64 facets and uneven contexts. Both have 22 addresses under lab and six under independent archive scope. Initial 28 positive addresses and 3 negative probes (two future keys, one wrong context), then one correction plus two actual new context records (30 positive and 1 negative), then revoke both receipts of a different observed address (29 positive and 2 negative). This gives **522 positive and 36 negative decisions per complete method on six worlds**. Every source event uses two declared groups and actual typed-HKB write/read; not natural linguistic evidence or native cognition.

Controls: existing stock256/512, earlier domain-local HybridMemory 256/512 with .90 cap, current dense AffineMemory 256/512, exact flat address control with source verification. Tight adaptive budget is the minimum serialized cold stock 256/512 footprint; slack is +4,096 B. Budgets fixed *before* future correction/insertion/revocation. Equal-budget interpretation must mark conventional methods whose actual serialized generation exceeds the budget as overbudget, not pretend their accuracy was achieved under the cap. `budget_compact` uses the same tight budget and objective memory. No oracle-based budget tuning.

### sparse_skew

| Method | cold bytes | after growth bytes | cold read ms | cold build ms | growth refresh ms | reused page objects | over tight (9 phases) |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock256 | 12345 | 12615 | 2.331 | 13.68 | 13.41 | 1 | 9/9 |
| hybrid256 | 28891 | 33279 | 4.988 | 14.79 | 11.23 | 11 | 9/9 |
| affine256 | 8264 | 8534 | 6.504 | 15.80 | 16.35 | 0 | 0/9 |
| stock512 | 12341 | 12611 | 9.555 | 27.42 | 31.02 | 0 | 6/9 |
| hybrid512 | 53467 | 61951 | 6.521 | 15.92 | 13.32 | 11 | 9/9 |
| affine512 | 8262 | 8532 | 23.252 | 29.16 | 31.88 | 0 | 0/9 |
| flat | 7344 | 7870 | 0.098 | — | — | — | 0/9 |
| budget_tight | 10339 | 10609 | 3.269 | 2034.39 | 2228.64 | 0 | 0/9 |
| budget_slack | 14455 | 14725 | 1.676 | 1910.88 | 2306.76 | 2 | 9/9 |
| budget_compact | 10328 | 10598 | 10.539 | 1974.86 | 2220.74 | 0 | 0/9 |

### mixed

| Method | cold bytes | after growth bytes | cold read ms | cold build ms | growth refresh ms | reused page objects | over tight (9 phases) |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock256 | 34962 | 37286 | 2.317 | 50.94 | 21.76 | 10 | 6/9 |
| hybrid256 | 41312 | 45704 | 1.388 | 40.94 | 9.30 | 17 | 9/9 |
| affine256 | 24731 | 25005 | 4.684 | 49.49 | 34.91 | 5 | 0/9 |
| stock512 | 49290 | 49564 | 6.423 | 95.86 | 40.66 | 7 | 9/9 |
| hybrid512 | 65855 | 74343 | 4.149 | 100.01 | 26.73 | 14 | 9/9 |
| affine512 | 24721 | 33200 | 26.880 | 121.45 | 177.12 | 0 | 2/9 |
| flat | 20857 | 21963 | 0.141 | — | — | — | 0/9 |
| budget_tight | 33044 | 33318 | 2.252 | 1793.45 | 732.02 | 7 | 0/9 |
| budget_slack | 37160 | 37434 | 1.950 | 1782.80 | 17.62 | 13 | 9/9 |
| budget_compact | 24771 | 27103 | 15.423 | 1824.32 | 46.46 | 3 | 0/9 |

All ten methods (including the three budget policies) recovered 522/522 positives and rejected 36/36 negatives, zero wrong answers and zero positive refusals. Each adaptive policy completed 18/18 phases within its own budget. `budget_slack` is deliberately compared against the tight threshold above and is not an equal-budget method.

Sparse tight uses three hybrid 256D pages (10,339 B versus 12,341 B stock512: −16.2%); old fine-domain HybridMemory occupies 28,891 B. Mixed tight uses fourteen hybrid 256D pages (33,044 B vs 34,962 B stock256: −5.5% and old HybridMemory 41,312 B). Compact uses one 256D plus one 512D in all three sparse worlds, and two 256D plus four 512D in all three mixed worlds. The compact mixed footprint (24,771 B) is close to affine (24,721–24,731 B) but slower than affine256; HKB flat remains smaller and much faster. Compact sparse saves only 11 bytes over tight but incurs ~3.2× read latency. Prefer explicit latency behavior under a budget rather than silently minimize page-directory bytes.

The first compact experiment revealed tag-length bias: ASCII `bound` was one byte shorter than `hybrid`, thus the byte objective favored the slower bound codec at identical payload. Corrected with fixed-size numeric codec IDs and reran all six worlds; results above are from the corrected version. The planner still pays seconds for cold candidate geometry (not a hot-path optimization). In the sparse panel the actual posting scans are 40→44→43; mixed 39→43→42. This is not localized source-index refresh, only localized page recomputation.

### Independent revision-only panel

Three additional seeds 19301, 19309, 19319; six repeated revisions per owner across target identities in two scopes. Every method recovered 504/504 current source-backed fields, no incorrect or refused positive. Median observed update times and page identity reuse:

| Method | update ms | reused / total pages | serialized bytes | geometry cache misses during revisions |
|---|---:|---:|---:|---:|
| stock | 6.326 | 3/4 | 12337 | 0 |
| hybrid | 9.905 | 11/12 | 28883 | 0 |
| planner | 6.700 | 3/4 | 12389 | 0 |
| flat | 2.824 | — | 7336 | 0 |

The planner performs no new conditioning-layout probes in these 18 same-mask revisions and rebuilds one of four pages, despite scanning 40 source postings each time. It is comparable to stock and faster than the earlier fine-domain hybrid here, but the exact flat source-controlled baseline remains strongest. Cold allocation and scope-changing growth remain bottleneck.

Mixed widths: a separate source-backed positive control with three random 31-facet fields in one bucket and one 1-facet field in an unrelated bucket verifies one 512D + one 256D page under 7.5KB; a 6KB budget refuses. The same 31-facet masks initially attempted did not produce an admissible layout under that cap; this was not fabricated into successful recovery. The named six broad benchmark worlds need not select 512D merely because widths are available.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest experiments.knowledge_core_unification.hkb.test_distributed experiments.knowledge_core_unification.hkb.test_hybrid_pages experiments.knowledge_core_unification.hkb.test_budget_pages -q
python -m experiments.knowledge_core_unification.hkb.budget_pages_benchmark
python -m experiments.knowledge_core_unification.hkb.budget_revision_probe
```

26 focused tests (6 fresh budget tests). No native Flat states, spikes, natural free output or EOS; no evidence of improvement to actual cognitive semantics, no new global weights or learned access operators. Keep isolated research mode, not default runtime. See `budget_pages_results.json` for raw rows from CPU measurement.
