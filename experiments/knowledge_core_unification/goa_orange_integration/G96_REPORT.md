# G96 — one-current-support explicit FPE projection batch
G95 repeated each 18-read orientation support qualification before each held source projection. G96 shares only within one owner/journal epoch; each explicit held query has identical individual numeric and source-proof output, no persistent source lease, no target read or fractional lift. Preflight bounded explicit inventory, role, time, depth, source overlap, aggregate raw size and read cap. Any relevant source revision invalidates support; mutation during a batch refuses. A current support proof is not a native owner proof.

18 controlled actual HKB panels (3 seeds, 2/9/24 facets, 32/128 phase planes), 2/4/6 held query batches, alternating serial and batched trials 3 repeats: 648/648 exact G95 per-query results (216 per single repeat). Metrics below sum one median-duration / read-count inventory per panel; multiply calls/bytes by 3 for all timed trials.

| Queries | Serial vs batch HKB calls | Serial vs batch source bytes | Aggregate speedup |
|---:|---:|---:|---:|
| 2 | 684 / 360 | 1,593,910 / 839,142 | 1.65x |
| 4 | 1,368 / 396 | 3,188,468 / 924,164 | 2.69x |
| 6 | 2,052 / 432 | 4,783,020 / 1,009,180 | 3.41x |

53/54 panels faster, and all 6-query panels faster. Exact cold and revision/refusal checks passed. This is measured detached current-source projection speed, not native throughput or learned semantics; G95 induced orientation remains the controlled hypothesis. No HKB writes.
Reproduce: `python -m experiments.knowledge_core_unification.goa_orange_integration.benchmark_batch_fpe_alignment`.
