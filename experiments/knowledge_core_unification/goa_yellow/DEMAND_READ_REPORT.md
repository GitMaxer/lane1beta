# GOA-YELLOW · Reserve-aware recurrence and incremental product demand

These are optional, detached readers of the exact owner HKB Ultimate Map, not native speech, energy, learning or physical execution. Exact external core [a262b357b](https://github.com/GitMaxer/lane1beta/blob/a262b357b862b295c8ecb9396e82ceeb407b2b15/hkb/core.py), SHA-256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`. HKB remains the sole fact and law authority; no new HKB observation, global geometry or copy of the owner's map.

## Reserve-aware actual recurrent proof

`budgeted_recurrent.py` protects exact final-verification work **before each proof round and each expansion**. The previously tested query-local lease is optional; strong ordinary targeted controls either meter actual indexed row-count previews or conservatively reserve worst-case rows and new slots. Both validate current actual HKB law typing and fit-version pins, start only with the head slot, discover unresolved slots from the real proof engine, and independently validate the final view. A proof from an older unconsumed expansion cannot be returned as a current result. The ordinary and leased trusted extenders preserve all old closed slots; no arbitrary expansion callback is accepted. Three test methods sweep actual HKB strata, modes, cap boundaries and direct-fact/stale-pin controls.

Fresh 128 actual synthetic Maps (80 short, 48 multi-law branching/shared/disjoint/guard/conflict; seeds45000+/47000+). 4608 equal-total-cap evaluations, zero wrong definitive; all recurrent final validations verified (including unresolved results). Actual HKB `read` is the semantic oracle. Long results:

| Cap | Lease | Best ordinary recurrent | Best direct path-trie |
|---:|---:|---:|---:|
| 512 | 2/48 | 2/48 | 14/48 |
| 1024 | 12/48 | 15/48 | 15/48 |
| 2048 | 15/48 | 15/48 | 19/48 |
| 4096 | 28/48 | 30/48 | 46/48 |
| 8192+ | 48/48 | 48/48 | 48/48 |

Unrestricted long total median logical work: lease3697.5, strongest ordinary row-cap3688, path-trie2271 (independently plan-qualified path3294). Short lease median200.5 vs ordinary209.5 vs path104. At cap256 short lease64/80 equals best ordinary64 vs path76. **No end-to-end semantic reason to enable lease by default**; long scripted engineering closure throughput is a separate demonstrated benefit. Actual upstream HKB direct reader remains a stronger semantic-only option for known declared laws; its internal proof cost is not captured by GOA's logical meter.

## Incremental demand/product-state operator

`demand_engine.py` discovers missing exact slots, **not proofs**. Head and guard closures first; currently all active guard decisions are closed before compiling the active trie. Guard decisions already closed are immutable and not rechecked. A product state is (explicit trie prefix position, actual subject). Each state/prefix transition is processed once; if the next slot is absent/truncated, it waits under its specific (subject,predicate) key. When a new exact closure arrives, only that key's waiting transitions wake. Missing is open-world absence; observed functional conflict blocks continuation. Shared product states deduplicate reachability, not witness paths or source independence. Final proof obtains full witness/provenance independently.

General/untrusted view update validates the full old edge prefix and closed slot identities. Optional trusted delta mode is used only inside the same-process runner immediately after the trusted exact lease or ordinary extender, requiring prior view **object identity**, same owner/generation/scope, append-only new rows/slots, and only targeted old truncated positions may change. It validates delta entries, not an arbitrary external receipt. The final independent live Map validation and one full semantic proof remain mandatory; no authority follows from the cached frontier or hash.

Optional incremental agenda interface emits metered upsert/remove events when exact pending-key consumer counts change; phase, waiting count, min remaining body hops, max reached body depth derive from declared trie/actual admitted product states, not hidden owner topology. A delta-only mode omits full pending tuple materialization, metered requested O(K) membership validation does not scan all pending keys. Default batch reader pays no agenda metadata/event overhead. Selector work is an explicit part of the pooled budget.

`demand_read.py` holds a prospective proof reserve and exact final validation reserve while incrementally extending. It performs **at most one independent semantic proof** over the final current view, never treating intermediate demand state as proof or authority. A definitive result requires closed demand (or actual decisive conflict), independent full semantic replay and final live validation. Unresolved/budget failures stay unqualified.

10 tests pass (actual pinned HKB, full oracle and cap sweeps, monotone forgery refusal, trusted prior identity, shared slot consumers, closed guard reuse, partial wake without pending scan, delta-only agenda metadata, one proof and single-slot selector).

## Fresh comparative demand experiment: negative as default

128 fresh actual HKB synthetic Maps (80 short, 48 long multi-law/branching, disjoint seeds51000+/53000+), 7680 equal-total pooled evaluations. Zero wrong definitive outputs. All 128 unrestricted trusted-delta vs general independent-prefix variants have exact final slot/edge and semantic oracle parity. Long median demand work 1029→1010.5 and total3846→3789 (trusted delta removes redundant prefix checks; not an authority change). Short median demand45.5 vs general48, total201.5 vs207.

Controls: strongest dynamic repeated-proof lease/ordinary-preview/ordinary-rowcap, direct path-trie with 1/3 and1/2 extraction reserve, independent plan-qualified direct path. Demand uses lease proof reserves 1/4,1/3,1/2 and ordinary 1/3; all choices fixed before outcomes. "Best" only reports the best fixed control at that cap, not an adaptive oracle policy.

| Family / total cap | Best demand | Best recurrent | Best path-trie |
|---|---:|---:|---:|
| Short 128 | 24/80 | 24/80 | 64/80 |
| Short 256 | 72/80 | 64/80 | 75/80 |
| Short 512 | 75/80 | 80/80 | 80/80 |
| Short ≥1024 | 80/80 | 80/80 | 80/80 |
| Long 512 | 2/48 | 0/48 | 12/48 |
| Long 1024 | 14/48 | 14/48 | 14/48 |
| Long 2048 | 14/48 | 14/48 | 17/48 |
| Long 4096 | 26/48 | 28/48 | 44/48 |
| Long ≥8192 | 48/48 | 48/48 | 48/48 |

Unrestricted long median work demand3789 vs strongest recurrent3717.5 vs path2361.5. Short demand201.5 vs recurrent200.5 vs path104. Demand reduces full proof evaluations to one (versus repeated proof rounds) but bookkeeping, local delta/product-state work and repeated extension overhead cancel the advantage. At short cap256 there is a limited benefit over recurrent control, below direct path. **Retain as experimental alternate mechanism and a substrate for priority scheduling, not default or evidence of improved intelligence.** No result here demonstrates native readout or energy efficiency.

## Reproduce

With exact separately obtained read-only HKB core:

```bash
GOA_HKB_ULTIMATE_CORE=/path/hkb/core.py python -m pytest -q \
  experiments/knowledge_core_unification/goa_yellow/test_budgeted_recurrent.py \
  experiments/knowledge_core_unification/goa_yellow/test_demand_engine.py \
  experiments/knowledge_core_unification/goa_yellow/test_demand_read.py
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_budgeted_recurrent --hkb-core /path/hkb/core.py --json budgeted_recurrent_metrics.json
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_demand_read --hkb-core /path/hkb/core.py --json demand_read_metrics.json
```

All logical costs are transparent detached operation units, not FLOPs, wall-clock guarantees or ATP. Metrics retain failed admission/unknown/hypothesis denominators. No native state or upstream source payload.
