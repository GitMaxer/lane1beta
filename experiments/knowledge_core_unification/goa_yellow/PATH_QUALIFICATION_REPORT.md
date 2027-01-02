# GOA-YELLOW · Path qualification, linear dispatch and upstream direct control

These are optional, detached readers/verifiers over one HKB Ultimate Map, not native spike or chemistry results. The initial trie source and benchmark are unchanged. HKB Ultimate remains the semantic authority. No HKB source is vendored; exact external core [a262b357b](https://github.com/GitMaxer/lane1beta/blob/a262b357b862b295c8ecb9396e82ceeb407b2b15/hkb/core.py), SHA-256 `68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998`.

## Independent plan-completeness verification

`path_plan_verify.py` is deliberately not the shared-trie implementation. It binds the result to the externally retained authorized plan digest (optionally exact original HKB Laws and delivered receipt digest); validates typed head/path/guard and live fit-version pins; independently validates current local slot closures; then traverses each explicit ordered path independently over the bounded verified local slots. No owner fact-table scan. A complete plan must include every required closed slot and no unrelated extras. Incomplete local visibility remains unresolved. Separate metadata distinguishes observed inactive guard, missing guard (open-world unknown), and conflicting guard; original `inactive_paths` is operational nonactivation only.

10 tests pass with the pinned actual HKB Map and independent cap sweeps. On 120 fresh synthetic Maps (disjoint seeds 33000+), independent qualification preserved exact oracle decisions at sufficient budget. Adversarial panel:

| Attack | Ordinary local-view validation allows | Independent plan verification refuses |
|---|---:|---:|
| Omit declared head closure | 120/120 | 120/120 |
| Omit actual observed body leaf (371 candidates) | 150/371 | 150/150 locally valid omissions |
| Substitute a different self-consistent declaration | Not an authorized-plan check | 120/120 |
| Stale law fit pin in a new receipt | Local rows can still be current | 120/120 |

No changed/archived receipt is promoted. The expected digest must come from the authorized request, not from an untrusted result. Source hashing is not a signature, and neither verifier claims to authenticate the extractor's historical CPU work.

The stronger verifier **is not free**. Across 2880 equal-total pooled evaluations, zero wrong definitive answers. Median current local verification 30.5 logical units, independent plan qualification 77; median whole path result 103 →149.5 units. At total cap 128, ordinary path 96/120 definitive vs qualified 36/120; at 256, 113→108/120; at ≥512 both 120/120. The new verifier replaces ordinary local-slot verification, not duplicates it. Use strong completeness admission when needed; low-budget diagnosis must remain provisional rather than claim a qualified proof.

## Optional distinct-predicate linear projection

`linear_path_extraction.py` is applicable only to one explicit path with pairwise distinct body predicates and head/guard predicates disjoint from that body. A frontier deduplicated by actual subject can request each `(subject, predicate)` slot **at most once**: subjects are unique within one phase, predicates differ between phases, head and guard each have their own distinct phase. Therefore no trie construction or slot-cache check is required. Multiple paths, repeated roles and overlapping guards retain the general trie. This is a structural optimization, not a law-validation shortcut.

5 tests pass (60 random exact parity cases, actual HKB, pooled cap sweeps, independent plan admission). Fresh 120 Maps (seeds 37000+): 96 eligible, 24 structurally ineligible (12 repeated-role, 12 shared-prefix). All 96 match exact general-trie edge and slot order/content, pass independent plan verification; saved work is exactly removed trie steps plus cache checks. Across 1152 equal-total budget evaluations, zero wrong definitive. Median extraction 37→29 logical units; median end-to-end 93→85. At cap 128 both 84/96, cap 256 trie90→linear91/96; ≥512 all 96/96. Moderate cost reduction only; direct upstream HKB remains preferable for many semantic-only queries.

## Actual upstream HKB direct-law control

`hkb_direct.py` binds a caller-injected actual upstream `read` function, verifying exact source bytes and executable structure of `read`, upstream `inspect`, conflict check and Map lookup/type-check methods; current binding code identities are checked at invocation. This is a source/runtime pin in a trusted local owner context, not a security sandbox or an attestation of arbitrary external code.

The bounded Map facade exposes only indexed scope/schema lookups and complete atomically budgeted current observation tuples. It captures bounded actual row provenance, charges declared type reservations, lookup/row exposure/capture and trace validation, and calls the genuine HKB read. Actual `Answer`, `Trace`, source-independence and status semantics are returned unchanged. No partial Answer is returned when facade budget aborts. Actual HKB may itself return a deferred Answer under its branch-state cap; that remains deferred, not a success. The direct result never issues a physical execution lease.

**Visible cost is not total HKB proof work.** The facade does not instrument upstream internal set operations, path-state extension or Trace/Answer materialization. Explicit path-state, row and hard result-shape bounds constrain those operations, not their exact logical work. Trace-reference limits check the returned trace after upstream materialization; no claimed preemption. Report the visible Map + validation units and observed wall time separately. Do not equate these counters to the GOA pooled logical units, CPU FLOPs or physical power.

10 tests pass, including source/executable binding mutation refusal, actual exact Answer equality and independent support, visible-cap sweeps, atomic oversized slot, later-abort no partial Answer, branch bound, stale pins and post-materialization trace-refusal. Fresh actual HKB panel, 156 synthetic Maps (13 strata ×12 seeds, 35000+), 936 visible-budget evaluations, zero wrong definitive results. Unrestricted **156/156 exact upstream Answer equality**, not just normalized status: inferred60, map_conflict36, unknown24, supported12, dependent_match12, collision12. Visible cap 16/32/64/128 returned exact upstream answers12/48/144/156 of156; lower caps defer rather than fabricate an answer. Median visible units36 (31 Map,5 trace validation).

Observed local wall-time medians across the same 156 fixtures (24 rotated repetitions per arm, excludes fixture creation/source binding):

- Bare actual HKB `read`: 0.008082 ms.
- Bounded direct facade: 0.037120 ms.
- GOA trie + ordinary current-view validation + proof: 0.176223 ms.

These observations are not an equal CPU-compute benchmark; direct upstream internal work is unmetered and the direct and GOA operators do not have identical semantic authority/receipt contracts. The HKB-supported/dependent/collision flags are specifically retained rather than reclassified as GOA proof claims. Timing includes source/support cases where ordinary GOA proof is not an equivalent HKB Answer, so it is a useful cost signal, not semantic equivalence.

**Selection implication:** do not replace a known declared HKB law reader with GOA's more expensive graph/reasoning machinery merely for novelty. Direct upstream reads are a strong first-class option when HKB owns the exact law and its status suffices. Use graph projection, path trie/linear, independent plan qualification or recurrent reasoning when the caller really needs a scoped subgraph, proof footprint, alternate structural operators, controlled missing evidence or later typed geometry handoff. Learned routing should evaluate actual task quality and cost under the appropriate authority contract; distinct native HKB and GOA proof claims must not be collapsed into one training label.

## Reproduce

With the exact separately obtained external read-only source:

```bash
GOA_HKB_ULTIMATE_CORE=/path/hkb/core.py python -m pytest -q \
  experiments/knowledge_core_unification/goa_yellow/test_path_plan_verify.py \
  experiments/knowledge_core_unification/goa_yellow/test_linear_path_extraction.py \
  experiments/knowledge_core_unification/goa_yellow/test_hkb_direct.py
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_path_plan_verify --hkb-core /path/hkb/core.py --json path_plan_verify_metrics.json
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_linear_path --hkb-core /path/hkb/core.py --json linear_path_metrics.json
python -m experiments.knowledge_core_unification.goa_yellow.benchmark_hkb_direct --hkb-core /path/hkb/core.py --json hkb_direct_metrics.json
```

All stored metrics are bounded synthetic evaluation summaries and denominators; no native state or upstream source payload.
