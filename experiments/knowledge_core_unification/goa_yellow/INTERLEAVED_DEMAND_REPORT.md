# GOA-YELLOW · Interleaved guard activation

Optional detached variant; previous wait-all demand implementation and negative benchmark remain unchanged. Actual HKB Ultimate Map is the only evidence authority. No positive output until all required guard/body conditions are qualified by independent full proof and final live Map validation.

## Mechanism

Instead of waiting for every guard before constructing the active trie, immediately activate a truly unguarded path or one whose actual closed functional guard observes its required value. Other guards remain unresolved. Missing guard is epistemic unknown, not observed negative. A contradictory actual closed guard/body slot can stop the demand search for refusal; an independent semantic replay still decides whether that refusal is valid.

Each newly activated path creates only new trie children. For a new child, schedule transitions only from the actual previously reached frontier of its parent. Closed old prefix transitions are not replayed. A previously terminal active prefix retains its frontier only if a longer declared path could later extend it; this eligibility comes from the explicit law paths, not owner geometry. State insertion, new-child activation wakes, transition scheduling and row target propagation are all charged. A pending slot shared by guard and body has one key with multiple consumers. Deltas expose phase, consumer count and declared-path depth/remaining-hop metadata, no hidden future topology.

Six tests passed including exact pinned HKB oracle, late guard activation adding exactly one new child to prior terminal, shared guard/body one closure, encountered actual conflict while another guard remains pending, open-world missing guard, pooled caps and prior identity.

## Fresh mixed-guard scarcity panel

72 independent actual HKB Maps in six strata (12 seeds each, 55000+): costly duplicate guard + unguarded actual conflict, late prefix extension, broad branching, early guard conflict, all guarded, and guard/body shared slot. 4536 equal-total logical-budget evaluations; **zero wrong definitive outputs**. Both interleaved and wait-all use the exact same lease, HKB law/pin checks, final proof/live verification, and three prospective fixed proof-reserve controls 1/4,1/3,1/2. Strong direct trie control uses 1/3 and1/2 allocation, with independently qualified path variant separately recorded.

| Total budget | Best interleaved batch | Best wait-all batch | Best direct path-trie |
|---:|---:|---:|---:|
| 128 | 0/72 | 0/72 | 1/72 |
| 256 | 2/72 | 10/72 | 20/72 |
| 512 | 29/72 | 31/72 | 51/72 |
| 1024 | 51/72 | 51/72 | 68/72 |
| ≥2048 | 72/72 | 72/72 | 72/72 |

Unrestricted median end-to-end logical work interleaved563, wait-all538, direct path344. Early guard conflict at cap256: interleaved2/12 vs wait-all10/12. Late prefix extension at cap512: interleaved4/12 vs wait-all6/12. Costly guard+body conflict remains unresolved in both batch variants through cap1024; direct trie8/12 at1024. The intended ability to activate/demand independently exists, but **batch interleaving does not improve semantic closure by itself**. Its extra state scheduling and frontier retention cost outweigh avoided waiting. Keep optional experimental substrate for priority scheduling, not default or evidence of better intelligence. Independent agenda tests, if performed, belong to their own prospective panel.

## Reproduce

With externally supplied exact HKB Ultimate core source SHA-256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`:

```bash
GOA_HKB_ULTIMATE_CORE=/path/hkb/core.py python -m pytest -q experiments/knowledge_core_unification/goa_yellow/test_interleaved_demand.py
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_interleaved_demand --hkb-core /path/hkb/core.py --json interleaved_demand_metrics.json
```

All measured costs are detached logical operation units, not ATP or physical compute. No source embedding, new fact, native execution or global geometry.
