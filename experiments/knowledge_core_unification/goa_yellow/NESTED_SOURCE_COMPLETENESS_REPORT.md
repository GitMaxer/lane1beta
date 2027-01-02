# Independent closed exclusion table qualification

## Acceptance boundary

External source-independence results are not trusted, including negative
claims, producer antichains, masks, witness digests or base proof receipts.
`verify_source_diagnostic_tables_current` freshly performs the strict current
unfiltered caller-complete catalog read and independent declaration closure,
current observed witness proof and exact nested replay. A stale, incomplete or
actually conflicting unfiltered result refuses before source reasoning. It
then independently constructs query-local closed endpoint tables from the
actual current observed slots and selected acyclic Law declarations. Precise
head inventory and every positive/negative/caller-excluded diagnostic are
compared with the newly derived table. Finally, all supplied positive witness
nodes are independently checked against the new exact current base. All steps
are bounded by one total work cap; no partial acceptance.

- General independent table stores only exact (observed leaf-source set,
  chosen fit-source set) antichains; no producer witness tree is constructed
  or consulted. For child endpoint use, observed and conditional states may
  merge by monotone inclusion dominance. The root conditional table remains
  separate. Composed paths require actual source/fit union disjointness
  across every selected law and grounded observed guard.
- Fixed common-fit specialization is eligible only if all actual newly
  selected Law.sources sets are equal and strict pairwise leaf disjointness
  is off. Direct candidate bitsets are transported by AND through nested
  path/guard requirements and OR over alternatives. No producer backpointers
  or scalar witness reconstruction needed. Multiword candidate groups supported.
- Independent scalar table comparator re-runs the *same independent
  witness-free* endpoint closure per candidate actual head source; previous
  full scalar acceptance also reconstructs/replays its own witness and checks
  supplied external witnesses.
- None of these diagnostics confer HKB verified support, source
  authentication, physical execution, native geometry or write permission.

## Exact projected leaf quotient (ordinary, nonpairwise only)

Let R be the union of every selected declared fit source group, every relevant
actual head candidate group, and caller exclusions. For a state (L,F),
replace its observed leaf-source set L by (pi_R(L)=L\cap R). Every future
selected fit set is a subset of R, every head-source and caller exclusion is
in R, and projection commutes with leaf union. Thus

```text
(L1 ∪ L2) ∩ F = ∅  iff  (πR(L1) ∪ πR(L2)) ∩ F = ∅
L ∩ {head,caller exclusions} = ∅ iff πR(L) ∩ {head,caller exclusions} = ∅
```

All compatibility and existence decisions are preserved exactly. Leaf identities
outside R have no effect on ordinary nonpairwise source-exclusion semantics and
need not create distinct antichain states. The independent *positive witness*
replay still verifies full actual leaf-source identities and selected law fit
groups; no provenance is discarded from evidence. A scalar candidate table
may use its own smaller R containing only that current head candidate and fit/
caller groups. Strict pairwise leaf disjointness cannot project away identities;
this mode is explicitly ineligible. Auto-projected table mode only chooses
eligible exact specialization from the current selected Laws, not an external
producer mode/claim.

## Reproduction and tests

Actual external pinned HKB Ultimate core a262b357b, SHA256
68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998.

```sh
GOA_HKB_ULTIMATE_CORE=/path/to/core.py python -m unittest goa_yellow.test_nested_source_completeness
python -m goa_yellow.benchmark_nested_source_completeness --hkb-core /path/to/core.py --json nested_source_completeness_metrics.json
python -m goa_yellow.benchmark_nested_source_projection --hkb-core /path/to/core.py --json nested_source_projection_metrics.json
```

Eleven actual dedicated tests: exact general/fixed/scalar/parity, variable
sibling fit overlap, negative forgery even after all positive nodes removed,
false positive and source tamper, omitted head/unobserved value, >64 candidate
bitsets, pairwise/current explicit exclusions, actual current conflict, stale
snapshot, exact cap boundaries, no-law/unobserved-only, projected quotient and
strict pairwise ineligibility.

## Fresh independent acceptance panel

90 actual current HKB Maps (40 variable/correlated/strict/general,50 common-fit,
head candidate counts through128),90 valid receipts independently exhaustive
oracle checked; 2,188 positive and 162 negative candidate diagnostics.
5,400 equal-cap acceptance-only and whole-pipeline evaluations, 270/270 full
acceptances across all three arms, zero incorrect acceptances. 540/540 forged
negative/positive/omitted receipts explicitly rejected (not just budget
refusals);9/9 actual newly conflicting current snapshots refused before
source masking. No producer tables or digests used by independent verifier.

| Acceptance cap | Independent shared tables | Strong scalar tables | Full scalar replay |
|---:|---:|---:|---:|
|2048|33/90|26/90|22/90|
|4096|54/90|39/90|39/90|
|8192|69/90|50/90|49/90|
|16384|86/90|59/90|58/90|
|32768|89/90|63/90|63/90|
|262144|90/90|89/90|89/90|
|10000000|90/90|90/90|90/90|

Unrestricted acceptance-only median:
- General: independent 2,342 vs full scalar 3,991 (strongest), scalar tables
  4,023. -41.3% versus strongest control.
- Common fit: independent 3,412 vs scalar tables 6,229 (strongest), full
  scalar 8,180.5. -45.2% versus strongest control.
- 128 observed common-fit head groups: independent 12,898.5 vs strongest
  scalar tables 151,372, 11.74x lower exact logical work.
- Overall independent 2,683.5 vs strongest scalar tables 5,965 (-55.0%).
  Whole-pipeline including identical caller authorization+issue+producer proof:
  independent 5,920.5 vs strongest scalar 9,298 (-36.3%). Cap32,768 accepts
  85/90 vs 60/90. All work deterministic logical units, not CPU or energy.

## Separate fresh projection panel

72 actual variable-fit Maps, 68 valid prior receipts (four producer refusals
retained), 921 positive and 805 negative exact exhaustive oracle diagnostics.
2,304 equal-cap independent acceptance comparisons, zero wrong acceptance,
68/68 tested omissions rejected. All 68 completed by both full general table
and projected table at unrestricted cap; full scalar table only 60/68 because
explicit cap, projected scalar 68/68. No source witness/fit provenance loss.

| Acceptance cap | Projected shared | Full general shared | Projected scalar |
|---:|---:|---:|---:|
|4096|42/68|20/68|24/68|
|8192|45/68|29/68|40/68|
|16384|46/68|34/68|48/68|
|32768|64/68|49/68|48/68|
|65536|65/68|54/68|56/68|
|262144|66/68|57/68|68/68|
|10000000|68/68|68/68|68/68|

Unrestricted successful verification median 3,467 projected shared vs
18,517.5 full general shared (5.34x lower),7,018 strongest projected scalar
(2.02x lower). Unrelated leaf-source alternatives per slot:
- 0: projected 3,078.5 vs general 3,032 (+1.5%, real negative).
- 2: 3,494 vs26,058 (7.46x).
- 4: 3,679.5 vs49,162 (13.36x).
Negative-only global sibling-fit overlap: 2,810 projected vs7,489 full general,
27/27 in both; relevant-only 8,109 vs8,048 (+0.76%, no gain). Thus use projection
when applicable with explicit awareness that state quotient can add overhead
if most groups are already relevant. Strict pairwise must retain full identity.
Independent external acceptance always computes the new current unfiltered
base. Keep optional detached mechanisms; no claim of native or HKB verified support.
