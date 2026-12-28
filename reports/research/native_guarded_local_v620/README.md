# V620 – Directional old-trace margin guard

Independent seed 6093, same fixed B/mixed replay schedule and full vocabulary as V619. Both split and guarded arms restore one exact post-B owner. The new guard observes 26 actual A training-only physical features (162 capture ticks, per-event receipts in JSON) on that owner and caches their full score table. For each rank-one write, clip the nonnegative step by both source-column norm cap and the earliest protected pairwise margin crossing. Verify actual rounded margins, repair the cache only in the changed column, and check full cache parity on normal exit. This preserves an instantaneous finite teacher-trace floor, not the heldout physiological trajectory. No inference-time filter.

| Arm | Stage | A /12 | B /18 | U /12 | Cumulative replay ticks | Scored token credit | Local changed-column slots | Guard-limited attempted steps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Split | B1 | 9 | 0 | 0 | 69 | 13 | 14 | 0 |
| Split | B4 | 12 | 1 | 0 | 240 | 52 | 46 | 0 |
| Split | mixed | 4 | 0 | 8 | 560 | 138 | 107 | 0 |
| Guarded | B1 | 12 | 0 | 0 | 69 | 13 | 13 | 3 |
| Guarded | B4 | 12 | 0 | 0 | 237 | 52 | 37 | 8 |
| Guarded | mixed | 3 | 0 | 0 | 557 | 138 | 89 | 58 |

**Negative result:** the same unguarded rule preserved A at B4, but new B acquisition was only 1/18 versus V619's 10/18. Guarding improved immediate A retention to 12/12 after B1 but blocked B acquisition; after mixed rehearsal, it retained just 3/12 A and refused zero U explicitly. All 58 limited steps acted on EOS in CONTINUE (suppression attempts), not content. The guard preserves its finite local trace conditions but does not solve physiological or heldout interference, and it can lock shared termination in a bad state. All 18 B mixed outcomes are eventful immediate EOS in guarded; these are wrong, not abstentions. In split mixed all 18 B were nonempty wrong. No automatic release.

Both arms preserve exactly 50,238 untouched columns and unchanged native source inventory/payload, with exact within-run anchor restoration. The separate pre-acquisition A feature archive is 26 × 516 and verified. Old post-B guard captures are receipt-verified at execution; no assertion that these separate guard tensors are independently archived.
