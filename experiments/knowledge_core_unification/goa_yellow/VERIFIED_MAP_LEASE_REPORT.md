# GOA-YELLOW · Query-local verified immutable Map lease

## Scope and trust boundary

An optional in-process optimization for repeated targeted graph expansion against the **same actual immutable HKB Map object**. Issue only after independent current-view validation and exact pinned HKB code binding. Bind the actual owner, Map object identity, generation, scope version, a unique query-token object, and the original validated local GraphView object. The view hash checks later mutation; it is **not authority**. Equal hash/equal version on a different Map object does not permit reuse. Different query token, foreign view object, Map.revise, changed code binding, changed owner/scope pin, or mutated receipt refuses. The lease is local and nonportable; a trusted owner must supply its real current Map. This is not a security sandbox against malicious arbitrary in-process monkeypatching, nor a way to resurrect archived evidence.

No owner fact-table copy, new HKB fact, geometry, native execution or global cache. Query-local bounded slot metadata, exact refs, adjacency and distances derive from already validated evidence. Incremental requests are only from base-reachable subjects and declared roles. Previously closed slots are never replaced. Newly reached subjects become targets on a later round. Each newly retrieved functional/nonfunctional group is atomically accepted or unresolved. If new edges shorten a prior local path, metered transactional distance relaxation propagates through already admitted adjacency; exhaustion commits neither a partial group nor partial distance update. A mandatory independent **final current-view reread and distance parity check** retires the lease. No output is a physical execution permit.

The pooled logical meter charges initial live verification, identity/code/token checks, query-local slot/edge/role/distance indexing, actual new HKB lookups/rows, incremental reachability, and final independent verification. Bounded view tuple assembly/hash bookkeeping is not wall time, consistent with ordinary extraction receipts.

## Safety and parity

7 tests pass against exact source-pinned HKB Ultimate, including same-version/different-Map rejection, actual revision, foreign token/view identity, mutated delivered receipt, final retirement, exact cap sweeps, shorter-path propagation, atomic relaxation refusal and dynamic final reserve. 40 fresh actual HKB random cyclic maps ×8 rounds, 3168 cumulative slot checks, exact ordinary/lease local slot and edge parity; final independent distance parity 40/40.

## Short declared-law recurrence: no default promotion

120 fresh actual HKB Maps (10 strata ×12, seeds39000+); 3600 paired equal-total logical-cap evaluations against actual HKB semantic oracle. Both recurrent arms start with minimal head extraction and same charged HKB typing; ordinary re-verifies base each expansion, lease charges issuance and incremental metadata/reachability, both require independent final live check. Fixed final-budget reserves 1/4 and1/3 of actual remaining units. The path-trie control is the existing direct scoped plan + current proof read. **Zero wrong definitive outcomes**; all unrestricted decisions exact.

| Total cap | Best fixed lease definitive | Best fixed ordinary reverify | Path-trie |
|---:|---:|---:|---:|
| 128 | 36/120 | 36/120 | 96/120 |
| 256 | 60/120 | 60/120 | 113/120 |
| 512 | 113/120 | 113/120 | 120/120 |
| 1024+ | 120/120 | 120/120 | 120/120 |

Unrestricted median total work **lease246 vs ordinary245**. Median repeated extension cost **46 vs62.5**, but issue21 vs10 and final44.5 vs30.5 cancel the savings. Do not activate lease for short known-law queries. Actual upstream HKB direct reader may be cheaper still for semantic-only requests; no replacement of HKB authority.

## Longer engineering exploration: amortization does pay

Separate prospective panel: 40 fresh actual HKB cyclic maps, 16 scripted target rounds per fixture, 1274 requested slots total. Identical requested (subject,predicate) sequence, frozen by separate unrestricted setup, not learned decisions or hidden answer rewards. Four arms receive equal pooled total caps including seed extraction, issue, extensions and explicit final validation:

- ordinary fixed final reserve 1/3;
- lease fixed reserve 1/3;
- ordinary conservative dynamic reserve: exact current local final-work shape and worst-case K new slots/n rows, charging local slot-status bookkeeping;
- lease dynamic reserve: exact projected final-work shape before each atomic admission.

The lease's fixed reserve can over-admit local evidence then lack independent final verification. **That negative is retained**, not treated as partial success. Dynamic reservation prevents the new slot admission if remaining total cannot fund final current-slot and distance verification. For a valid incomplete local view, final ordinary verification work is `2E+3S+C+R+Q` (E edges, S slots, C closed slots, R declared roles, Q seeds). Lease final adds 4 logical identity units and `2N` distance comparison units. The dynamic bound follows actual current/projected shape; the final independent verifier still runs.

960 equal-total evaluations, unrestricted exact slot and edge parity on all 40. Only **independently final-verified current requested slots** counted:

| Total cap | Lease dynamic | Lease fixed | Best ordinary | Lease dynamic final verification |
|---:|---:|---:|---:|---:|
| 512 | 512/1274 | 0/1274 | 364/1274 | 40/40 |
| 1024 | 1162/1274 | 587/1274 | 587/1274 | 40/40 |
| 2048 | 1274/1274 | 1274/1274 | 883/1274 | 40/40 |
| 4096 | 1274/1274 | 1274/1274 | 1266/1274 | 40/40 |
| 8192+ | 1274/1274 | 1274/1274 | 1274/1274 | 40/40 |

At 512 fixed lease final verification 0/40; at 1024 20/40, unlike dynamic reserve 40/40. Unrestricted same requested graph median total work: fixed lease1023.5, dynamic lease1072.5, ordinary fixed3299, ordinary conservative dynamic3557.5. Fixed lease reduces logical work about 3.22× for the exact same long requested slots; dynamic lease about 3.08× versus ordinary fixed while protecting final in lower budgets. This is an **engineering closure-throughput** result, not a demonstration of semantic reasoning, learned operator utility, physical energy savings or native adaptation.

Recommendation: keep as optional same-owner long-query engineering mechanism, dynamic final reservation required under constrained work. A separate prospective learned routing gate should decide when expected recurrent length/graph growth justifies issuance; no blanket enablement, particularly not for short direct HKB or fixed-path queries.

## Reproduce

With externally obtained read-only exact HKB source [a262b357b](https://github.com/GitMaxer/lane1beta/blob/a262b357b862b295c8ecb9396e82ceeb407b2b15/hkb/core.py), SHA-256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`:

```bash
GOA_HKB_ULTIMATE_CORE=/path/hkb/core.py python -m pytest -q experiments/knowledge_core_unification/goa_yellow/test_verified_map_lease.py
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_verified_map_lease --hkb-core /path/hkb/core.py --json verified_map_lease_metrics.json
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_lease_exploration --hkb-core /path/hkb/core.py --json lease_exploration_metrics.json
```
