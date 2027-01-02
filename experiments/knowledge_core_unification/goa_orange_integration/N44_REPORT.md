# N44 — independent G90 frame-pool audit and opt-in phase pair/multi-scope plans

Exact G90 initial c0c94d5f7716161779a659fa8a181da0a183242b; root
correction fc5d99d034431e16cae1fcbb61b15d0a7be7e18f. Changes developed
in separate detached worktree from corrected pin. Only existing
experimental GOA geometry modules changed; no native/core/HKB
implementation/graph changes or persistent source cache. 4/4 new
independent tests, **15/15 combined** G90/G85/G86/N43 regression.
No execution/source/native authority.

## Initial lifecycle/binding audit and corrected G90

Initial private CurrentFacetScope cache hit bypassed pool.guard.
An already cached private scope could return old proof after
pool.close() or observed journal mutation (existing public batch
final guard already prevented stale return). Fixed root fc5d99d0:
guard every cached current read and after actual frame serialization.
Independent closed cached scope/foreign owner/nonallowed packet/
journal mutation tests fail closed. Mid-serialization mutation and
after-last-read mutation also tested; no batch result returned.

Initial batch hash omitted actual anchor/query frames when a plan
refused before model/decision. Root now binds sorted actual canonical
query+Frame digests even on refusal. Independent partially observed
rank query same-value source revision changes actual Frame SHA/
batch hash despite same no-model refusal status. Global raw inventory
now preflight before any per-plan parser; adversarial >16MiB combined
raw input confirmed parser not invoked.

Actual typed fixture forward and reverse queries with identical
underlying source pins remain distinct canonical source reads and
Frame proofs. Same query alias current Frame shares. Original
four heterogeneous plans: 13 logical→7 actual reads, seven actual
Frame serializations. Exact all individual results, query/role
source proof and bytes/inspected. Original-v1 batch binding
independently reconstructed. Invalid later plan, insufficient
global budget, foreign owner refuse before source reads. Cold owner
revalidates only its own current data; caller serializes against
writers, not a durable lease or concurrent adversarial sandbox.

## Added explicit PhasePairPlan and MultiScopePhasePlan

Extend existing heterogeneous dispatcher with two new opt-in plan
types. G85 refactored shallowly into _pair_preflight and same
_pair_from_scope implementation; existing public issuer calls
those functions. No duplicated numerical geometry. N43 takes
private exact _CurrentFramePool optionally; per-scope field proof,
source/model/decision digest, atom/representation identity and
individual logical accounting remain as standalone.

All four plan types use aggregate raw preparse, full per-plan
preflight, union of exact canonical query packets and global
source read budget before any I/O. Same packet may serve local
different chart or representation without source re-read, but
representation/typed role does not collapse. Physical pool caches
actual Frame bytes/digest/size for one caller-serialized batch only.
Existing G90 old-only batch output and exact v1 binding unchanged.
New extended batch uses v2 with new plan/result tags, ordered
phase recipe/model/decision or pair-specific exact plan/receipt
binding, same sorted actual frames and accounting.

A refused G85 individual phase pair returns None. Batch preserves
that exact individual result, counts the attempted logical read
from validated scope, includes exact declared pair plan and actual
pooled Frame in v2 binding. Two repeated refused pair plans:
(None,None), two logical source reads versus one actual, same-value
partial source revision changes batch hash. No phantom model or
numeric geometry added to refused pair.

Actual mixed five plans (compact, rank, phase pair, multi-scope
phase expression, reverse rank): 14 logical→7 actual, seven
Frame.wire. All standalone outputs and hashes exact, including
N43 same physical query separate local chart distinct atom. Invalid
later pair/scoped plan and global cap deny pre-I/O. Whole owner
unchanged; cold issue exact current proof on its own owner.

## Measured controlled benchmark

3 generated actual HKB owners × 4 phase dimensions (8/32/128/256)
× 3 precision depths (3/8/16) = 36 panels, three alternating-order
repeats, five heterogeneous operations each. **540/540 exact
individual outputs**, all exact cold batch reissues. Both arms
execute actual stock HKB reads, identical per-plan geometry and proof.

| Count across 36 panels (each repeated 3 times) | Serial | Pooled |
|---|---:|---:|
| Actual source calls | 504 | 252 |
| Actual Frame.wire serializations | 900 | 252 |
| Actual canonical query + Frame bytes | 654528 | 327216 |

50% actual source read/byte reduction, 72% Frame serialization
reduction, no numerical/proof difference. Three repeats multiply
both counts; cold exact controls extra outside timing. Aggregate
elapsed speedup 0.979× (near-neutral/slightly slower), median
0.944×, 9/36 faster under this modest workload. No total wall time
or process memory/RSS superiority claimed. Timing includes actual
source and proof construction, both instrumented identically.
Proof accounting overhead and per-plan preflight remain. Source
read reduction is useful but not equivalent to CPU/energy benefit.

All results are current typed geometry diagnostics. No global
source authority, external factual join, learned semantic output,
native receiver lease or physical tick inferred. No runtime edits.
