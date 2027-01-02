# Single current base for internal source diagnostic qualification

## Acceptance and authority

The public external `verify_source_diagnostic_tables_current` remains
unchanged: a receipt from another invocation must be independently verified
against a freshly strict current unfiltered catalog base. No external
result, base, boolean qualification, lease or digest can authorize the
internal fast path.

`qualify_nested_sources_once` accepts only the caller's explicit current
Map/catalog binding, complete actual Law tuple, exact pin and typed query.
Within its own invocation it:

1. Runs exactly **one** strict unfiltered caller-catalog read. This existing
   read independently checks complete declared law closure and actual current
   nested witness DAG, and exactly replays nested proof. A stale, incomplete
   or actually conflicting base returns no source diagnostic.
2. Materializes the exact selected current Laws once and reserves work for
   the final precise pin check, then runs the bounded source witness producer.
3. Independently builds complete source-exclusion endpoint tables from the
   same internally generated immutable local observation slots and actual
   Laws, with no producer state, positive witness or mask history as input.
   Compares every actual head-group status, including negative diagnostics
   and explicit caller exclusions.
4. Independently replays every supplied positive conditional source witness
   against that exact current base. It runs once before any emitted result,
   instead of separately in two producer/external-verification calls.
5. Performs and charges the reserved final check: actual current source code
   binding, exact Map object and version, owner/context/scope, same selected
   complete catalog pin, query, selected law and selection digests.

The resulting `NestedSourceIndependence` diagnostic is emitted only after all
checks succeed inside one pooled cap. No partial diagnostic on an exhausted
budget, mismatch, final pin failure or actual conflict. The wrapping
`FusedSourceQualification.work_units` includes producer, independent table,
witness and final-check work; its embedded diagnostic is compatible with the
unchanged external verifier, which still recomputes a strict new base. The
embedded diagnostic work counters describe only original source producer work,
not the full wrapping qualification. No HKB verified support, factual writes,
native geometry, source authentication or physical execution permission.

This is internal same-call reuse of immutable exact read material, not
cross-query caching. It does not weaken the independent exclusion or positive
witness checks. The ordinary general/fixed/projection eligibility rules and
strict pairwise semantics remain unchanged.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_source_fused
python -m goa_yellow.benchmark_nested_source_fused --hkb-core /path/to/core.py --json nested_source_fused_metrics.json
```

Seven actual dedicated tests: instrumented real strict base invocation exactly
once; same source status/receipt parity with repeated producer+external
verification; common-fit multiword (>64) and general strict pairwise; exact
pooled cap atomicity; external verifier still runs its own strict base and
rejects tampered fused receipt; actual head/body conflict and stale catalog
refused; deliberately failing mandatory final source binding check produces
no diagnostic even after positive witness replay; negative-only and
ineligible fixed source specialization. No caller-supplied result/base
parameter.

## Fresh end-to-end results

108 actual fresh HKB Maps in the evaluation (90 valid including 40 general
and 50 common-fit through128 head groups, nine newly actual conflict Maps,
nine stale catalog snapshots). 1,944 equal total budget comparisons, zero
wrong acceptance. 90/90 full exact valid parity, 2,193 positive and 157
negative actual head-group diagnostics matched independent exhaustive proof
oracle. All 90 tampered fused receipts rejected via unchanged public external
complete-table verifier. Actual conflict and stale catalog never emit a source
result in either arm.

Both arms receive identical caller authorization/issuance setup cost and exact
same producer/table modes (general shared antichain, eligible common-fit
bitsets, independently projected/general/fixed tables). Repeated baseline
first calls original source qualifier and then the public external table
verifier with remaining budget, which recomputes strict current base; fused
uses one strict base and one independent source witness replay, additionally
charges reserved exact final pin check. No base/witness requirement is
silently discarded.

| Total pipeline cap | Fused complete | Repeated complete |
|---:|---:|---:|
|2048|18/90|6/90|
|4096|47/90|31/90|
|8192|60/90|57/90|
|16384|74/90|71/90|
|32768|86/90|84/90|
|65536|88/90|88/90|
|262144|89/90|89/90|
|10000000|90/90|90/90|

Unrestricted valid median total 3,974 fused vs5,707 repeated **(-30.4%)**.
Strict unfiltered base median exactly 1,193 vs2,386 logical units (one vs two
base calls); source witness replay median258 vs516. Materialization once and
charged final exact pin check included. General median3,193 vs4,430 (-27.9%);
common fit median5,026 vs7,532.5 (-33.3%); 128 source groups22,260 vs28,777.
At very large source search costs relative savings decrease; no artificial
acceleration claim. All budgets and cost units are deterministic logical work,
not CPU time, physical energy or native neural performance. Keep the one-call
qualification optional and external receipt replay strict.
