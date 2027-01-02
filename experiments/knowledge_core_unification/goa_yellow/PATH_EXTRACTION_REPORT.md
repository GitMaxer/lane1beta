# GOA-YELLOW · Directed path-plan extraction

## Contract

This is an opt-in, detached read-only operator over **one current HKB Ultimate Map**. It does not create HKB facts, infer negative facts from missing slots, validate scientific laws, create geometry, train a native neuron, or issue a physical readout lease. The exact HKB dependency used for the real-API tests is the standalone release [a262b357b, hkb/core.py](https://github.com/GitMaxer/lane1beta/blob/a262b357b862b295c8ecb9396e82ceeb407b2b15/hkb/core.py), SHA-256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`. No HKB source is vendored into GOA.

The declared plan contains owner, immutable Map version, scope version, context, subject, head role, explicit finite ordered chains, optional guards and law-version pins. First close the actual head slot. Close functional guards atomically and omit inactive paths; an observed conflict blocks that branch rather than choosing an alternative. A stale law pin is retained as a plan refusal. The active role sequences form a query-local trie. The frontier is a product state `(trie position, actual subject)`, not an unordered entity neighborhood. Identical prefixes execute once; a query-local slot cache also reuses exact closed slots across repeated-role cycles and convergent paths. Distinct predicate order remains distinct.

The Map supplies each observation, its source independence group, immutable version and context. GOA stores only the bounded returned view. A functional slot with two observed objects is a conflict; a missing slot is open-world absence of an observation. A truncated group is never exposed as a partial unique fact. Unrequested slots remain unresolved. `PlannedExtraction.complete` means the finite declared plan was closed, not that a proof is true, nor that all graph role permutations were explored. Accordingly the underlying `GraphView.complete` is deliberately **False**; independently verify its current closed slots and use the separate proof operator to decide semantic status.

The shared deterministic pooled work cap precharges declared path tokens, actual scope-version checks, guards, trie steps, product states, cache checks, edge transitions, schema reads, direct seed reads, role checks, indexed lookup calls and row inspections. These are transparent logical cost units, **not FLOPs, wall time or physical neuronal energy**. Shape limits separately bound paths, depth, states, roles, rows, edges and nodes.

## Exact tests

- 9 tests passed including the exact external HKB Map API, revision/pin rejection, read-only HKB snapshots, active/inactive guard, conflict closure, repeated-role cycle cache, and atomic oversized rows.
- 60 fresh randomized small typed graph fixtures: exact reported slot identities/statuses and evidence sets agree with an independent full-fact scan oracle (the scan is used only by tests).
- Pooled cap sweep from zero to exact successful boundary: zero work causes zero schema/lookup work; lower caps yield unresolved plans without exposing partial contradictory groups. Current view verification remained exact.

## Controlled comparison

120 independently seeded synthetic typed HKB Maps (10 strata, 12 seeds each) evaluated against the actual HKB `read` semantic oracle. Same actual HKB Map, laws, scope, query, total logical work cap, current-slot verification, and proof engine for all arms. The path-trie allocation is 1/2 of the remaining budget for extraction. Minimal declared-role, **domain-dispatched indexed BFS** has three fixed allocation controls: 1/4, 1/3 and 1/2; all were declared before results. Strong targeted recurrence starts by reading only the head slot, then uses the actual missing-slot requests with combined prior verification and incremental work caps. Every arm charges HKB type checking, extraction, current view verification and proof. Unused extraction units can be used by verification/proof. HKB's own `read` is the semantic oracle; this is not a timed comparison against HKB's already-specialized `inspect` implementation.

| Total cap | Path-trie correct definitive | Best fixed BFS correct definitive | Targeted recurrence correct definitive |
|---:|---:|---:|---:|
| 128 | 96/120 | 60/120 | 36/120 |
| 256 | 114/120 | 63/120 | 84/120 |
| 512 | 120/120 | 100/120 | 120/120 |
| 1024 | 120/120 | 103/120 | 120/120 |
| 2048 | 120/120 | 120/120 | 120/120 |
| 100000 (unrestricted check) | 120/120 | 120/120 | 120/120 |

All three BFS splits are published in the JSON; "best" is a post-hoc strong fixed control at each cap, not a deployed policy. Across **3600** arm/cap/fixture evaluations, including the unrestricted checks, **zero wrong definitive answers**. The unrestricted 600/600 answer decisions matched HKB. Unresolved/budget exhausted results are not successes. Oracle outcomes: 60 positive, 36 contradicted/refused, 24 unknown.

Unrestricted median end-to-end logical work: path-trie **103**, targeted recurrence **214**, minimal-role BFS **1805**. All unrestricted path-closed slots match the corresponding subset of the full BFS view.

### Where a different operator wins

| Fixture stratum (12 each) | Median path | Median BFS | Median recurrence |
|---|---:|---:|---:|
| Heterogeneous typed chain | 114 | **101** | 265 |
| Repeated-role chain | 108 | 110 | 250 |
| Homogeneous multidirected chain | **114** | 1916 | 265 |
| Nonfunctional branching | **242** | 1654 | 390.5 |
| Shared-prefix laws | **138** | 945 | 249 |
| Body contradiction | **98** | 1805 | 179 |
| Missing body | **88** | 1850 | 169 |
| Inactive guard | **60** | 2154 | **60** |
| Conflicting guard | **64** | 2344 | **64** |
| Conflicting head | 45 | 1938.5 | **34** |

Path-trie is **not universally cheaper**. The already selective, heterogeneous indexed BFS costs less than trie planning; repeated-role chains are nearly tied. Direct/targeted head conflict is cheaper than path-trie. At cap 128, branching and shared-prefix strata both failed 0/12 in every tested arm. At cap 256 only 6/12 branching fixtures resolved via path-trie; the rest remained unresolved. Do not select path-trie automatically just because multiple relations exist, and do not infer general semantic competence from this declared-law test.

**Integration recommendation:** expose path-trie as one qualified read-only operator for the GOA routing policy, not as the compulsory default. A direct HKB read may already be best when the user asks one exact typed fact/law. Prospective learned routing should compare actual proof utility and measured cost, including admission and verification; never optimize only for visited node count. Native RACR/64D handoff, chemical feedback and learned operator decisions remain separately testable interfaces.

## Reproduce

With the exact separately obtained read-only HKB source:

```bash
GOA_HKB_ULTIMATE_CORE=/path/hkb/core.py python -m pytest -q experiments/knowledge_core_unification/goa_yellow/test_path_extraction.py
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_path_extraction --hkb-core /path/hkb/core.py --json path_extraction_metrics.json
```

The benchmark uses the actual external Map and GOA proof/recurrent modules. It stores compact metrics, synthetic version pins and denominators only; no external HKB code or native state data are embedded.
