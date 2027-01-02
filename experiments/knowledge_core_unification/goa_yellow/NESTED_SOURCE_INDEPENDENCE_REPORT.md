# Nested conditional source-independence with exact source masks

## Contract

This is an explicitly conditional diagnostic, not HKB Ultimate's verified
support authority, source authentication, empirical independence proof, or
permission to execute/write. HKB's observation layer remains immutable and
authoritative. The caller must provide the complete authorized typed Law
catalog against the exact current Map. The existing strict
`read_qualified_catalog` first completes unfiltered nested reasoning,
independently verifies complete declaration selection/current witness DAG and
exactly replays it. An actual head/body/guard or competing-law conflict cannot
be removed by subsequently masking source groups. An incomplete, stale or
conflicting unfiltered proof has no source-qualified result.

An observed root relation may have several distinct actual source groups for
each value (duplicate physical rows from the same declared independence group
count once). For each candidate head group (s), a compatible **conditional**
derivation must include a real declared law at its root. Let (L) be the set
of actual observed leaf and guarded-test source groups and (F) be the union
of declared `Law.sources` groups for every selected law application across the
whole proof DAG, including sibling subproofs. With explicit caller exclusions
(E), qualification requires

```text
L ∩ F = ∅
s ∉ L ∪ F ∪ E
(L ∪ F) ∩ E = ∅
```

All law fit-version pins are current (unfiltered base contract). Guard tests
remain actual observed functional closures, never inferred guard values.
Pairwise-disjoint body/guard leaf groups are an optional **stricter** diagnostic:
HKB's simple law support excludes its fit groups and candidate head source but
does not require every body leaf to be from a different group. Reused groups
in the ordinary mode are not counted as new independent sources.

Every positive source witness includes exact root head observation key,
conditional law DAG, every actual leaf/guard observation key, and exact
leaf/selected fit group inventories. Independent DAG replay confirms directed
typed children, all actual current closed slots and compatible source groups
against the already strictly qualified unfiltered base. The positive witness
replay alone does not prove a negative diagnostic; the optional
`verify_source_diagnostic_current` re-runs the complete strict current base and
independent per-group scalar compatibility to verify all diagnostic statuses
(including absence), then checks supplied exact witnesses. This external
validation is charged separately; no authority is inferred from a hash.

## Exact algorithms

**General antichain.** For each grounded typed endpoint, retain pairs of
used-source and selected-fit masks ((L,F)). A Law adds its fit groups and
combines guarded/body child states only when the complete resulting union is
disjoint. Inclusion dominance (L_1 \subseteq L_2, F_1 \subseteq F_2) is
exact under future monotone source-exclusion and union constraints: every
partner or head exclusion compatible with the dominated superset is also
compatible with the subset. Observed versus conditional states are kept
separate so an observed leaf cannot erase the requirement for a conditional
root. Reuse shared query-local states across head candidate groups; comparator
runs exact memoized scalar search once per actual head-source exclusion.
Explicit state/row/group/node/word-work caps refuse atomically.

**Common-fit specialization.** If and only if every selected law has the same
exact fit-group set and pairwise leaf disjointness is **off**, a candidate bit
transports across the nested DAG by AND for compatible children/guards and OR
across alternatives. With the fit set globally constant, any same-endpoint
subproof compatible with a candidate bit is interchangeable: no additional
used-group state is needed. Retain one actual predecessor per newly covered bit
and independently replay chosen witness. This removes combinatorial antichain
growth while preserving exact conditional source existence. Variable fit sets
or strict pairwise mode explicitly refuse this specialization. Strong scalar
control uses the identical endpoint deduplication but one candidate bit per
run, not the general antichain algorithm. Fixed masks are multiword, not
limited to 64 candidates.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_source_independence
python -m goa_yellow.benchmark_nested_source_independence --hkb-core /path/to/core.py --json nested_source_independence_metrics.json
python -m goa_yellow.benchmark_nested_source_fixed --hkb-core /path/to/core.py --json nested_source_fixed_metrics.json
```

Eleven actual dedicated tests: correlated duplicate groups, cross-sibling
fit overlap despite locally compatible proofs, alternate leaf source, guard
source exclusion, strict pairwise distinction, actual conflict cannot be
masked, source/law guard/directed witness tamper, exact budget limits, no
conditional root or no observed head, common-fit eligibility and >64 candidate
bitsets, optional independent current scalar diagnostic replay rejects
falsified negatives and stale receipts.

### General fresh panel

72 independent actual HKB Maps, six strata (fixed/correlated/variable
cross-fit/alternative/missing guard/actual conflict), 1/4/8/16 observed head
groups and both ordinary/strict pairwise modes. 1,296 equal total budget runs,
zero wrong definitive outcomes. 120 exhaustive small proof-tree oracle checks
and 60/60 final exact scalar/shared parity on nonconflicting Maps. All 12 real
conflicts refused before source masking. All 38 tested tampered witnesses
rejected. Total work includes strict unfiltered read/catalog/witness/replay,
source proof compatibility search, and independent positive source DAG replay.

| Total cap | Shared antichain completed | Repeated scalar |
|---:|---:|---:|
| 2048 |21/60|16/60|
| 4096 |32/60|25/60|
| 8192 |42/60|29/60|
| 16384 |53/60|40/60|
| 65536 |58/60|49/60|
| 1000000 |60/60|58/60|
| 10000000 |60/60|60/60|

At 10M both exactly 272 positive head-group witnesses. Median total work 2,432
vs 3,581 (-32.1%, includes conflict/refusal and all other fixtures); source-only
median 1,128 vs 2,299.5. Single head source identical; larger groups benefit.
Two hardest 16-source alternative cases did not fit the scalar 1M cap; this
negative remains in the denominator. Antichain growth can still be expensive.

### Common-fit fresh panel

50 fresh actual HKB Maps, 1/4/16/64/128 head-source groups, 1–8 branching
entities, alternative nested law paths, joint fit provenance and correlated
sources. 1,350 equal total budget runs, zero wrong definitive outcomes.
46/46 final exact fixed bitset vs strongest fixed scalar parity, 130 completed
exhaustive oracle checks across fixed/general arms, four actual conflicts
refused before masking.

| Total cap | Fixed bitset | Fixed scalar | General antichain |
|---:|---:|---:|---:|
|4096|25/46|17/46|15/46|
|8192|33/46|24/46|24/46|
|16384|43/46|28/46|24/46|
|32768|46/46|28/46|25/46|
|65536|46/46|33/46|31/46|
|262144|46/46|46/46|38/46|
|10000000|46/46|46/46|38/46|

At unrestricted cap fixed bitset and scalar both exactly 1,856 positive
head-group witnesses; general antichain covers only 38/46 cases because
explicit state caps remain enforced. Median total work 3,194.5 fixed bitset
vs 6,673.5 strongest fixed scalar (-52.1%); general antichain median 5,623
but lower completion. One candidate head is identical; 128-head median total
15,580.5 fixed bitset vs 175,907 strongest scalar (11.29x lower logical work).
No claim of wall-clock speed, physical energy or native execution. Common-fit
subset is a genuinely useful exact optimization, not universal; variable-fit
and pairwise constraints require the general operator or refusal.

Preserve as optional detached GOA diagnostic. No registry authority, verified
HKB support or HKB writes.
