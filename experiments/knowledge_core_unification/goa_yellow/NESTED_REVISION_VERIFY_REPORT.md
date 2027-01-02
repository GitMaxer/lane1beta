# Incremental independent acyclic proof closure across HKB revisions

**Detached optional cognitive verification operator, not a second memory.**
Actual pinned U16-compatible core Git blob
`c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31`. No HKB write, no persistent
knowledge, no source authority or native execution. Every revised candidate
is freshly produced by the existing nested read (its full work is counted).

## Mechanism and soundness

The previous handle is private, weak, process-local and nonserializable.
It is issued only from the same-call independent successful current
verification. It retains **logical endpoint sets** and an acyclic query-local
dependency DAG, not observed receipt bytes, HKB facts or source independence
assessment. A complete authorized current raw catalog is independently
verified (all relevant competitors, fit pins), then every current proof row,
source receipt and ordered witness step is independently validated using the
strong existing witness verifier. No old result is ever re-pinned or returned.

The independent semantic verifier records every directly demanded observed
slot (including empty slots and observed-only guards) and all recursively
demanded child relation states. At refresh, it compares every prior demanded
slot against the newly independently verified current candidate view. An
omitted or conflicting old slot is dirty, not silently absent. Changed logical
slot values mark their dependent relation states dirty; reverse child
dependencies propagate dirtiness to ancestors. Every dirty/new demanded
relation is recomputed by a separately constructed active-law path trie.
Every clean reused state depends, by induction over the acyclic previous
dependency DAG, solely on unchanged actual logical values and unchanged
selected declarations. A changed ancestor can expose new demands, which must
be freshly evaluated and present in the current validated view. This establishes
exact current root endpoint-set completeness, not just unchanged old positive
witnesses. Current observed-vs-conditional labels and all output values are
compared independently; current proof completeness is refused if any demand
is missing, conflicting, omitted, or exceeds budget. New related declarations
force cold closure; narrower structural caps cannot inherit a prior closure.

Logical signatures compare slot functionality and exact endpoint sets, not
source witness independence. Source-only changes may leave the logical cache
clean, but all proof receipts and current source groups are checked afresh.
For actual HKB `inspect`, an independent supported head changed to
dependent_match after a body source was replaced by the head source with the
same logical value. Semantic endpoints correctly stayed unchanged, the old
source-bearing proof failed current receipt validation, and this verifier
**never asserts source independence or HKB support**; that must be qualified
by the separate current source-support operator. No source label is used as
trust or a truth probability.

Capture is fully billed. Dirty runs reconstruct a bounded current reachable
dependency DAG, while fully clean runs reuse only the private immutable
logical DAG after exact comparison of all prior signatures. Independent raw
catalog/witness costs are common to incremental and both existing strong full
closure controls.

## Main version-sequence panel

44 fresh actual HKB fixtures, 396 snapshots, 311 independently qualified
(including complete unknowns), 85 refusals. Zero corrected independent oracle
or strong full set/trie parity mismatches. Of 273 qualified revisions with a
prior handle, 182 were clean with at least one reuse and 66 changed demanded
slots. Six actual pytest groups include current source-independence change,
forged rehashed source, missing demanded empty slot, new alternative omitted
from output, functional competing head, guard activation, stale fit, invalid
serialized/fake handle, stricter structural cap and exact integer budget
boundary.

| Verification work | Incremental capture | Strongest full per-case set/trie |
|---|---:|---:|
| All 311 qualified snapshots incl cold issue | 1,407,792 | 1,696,206 |
| 273 qualified revisions with prior | 1,169,939 | 1,494,637 |
| All 311 end-to-end including fresh read + current pin/selection | 2,477,210 | 2,765,624 |

Warm median verification ratio .908×, end-to-end .949×. Same-value source
and unrelated-scope revisions all 111 faster, median .700×. Changed related
catalog is a negative (25/25 slower, median 1.174×). Coarse equal total caps
4K/16K/65K/262K qualify incremental 97/229/273/273 = full trie;
there is no qualified-accuracy gain on that coarse panel. Report includes all
refusals and incomplete attempts. Initial v1 artifact is preserved separately:
its benchmark oracle incorrectly included unrelated stale/cyclic catalog
laws and reported 100 diagnostic oracle mismatches; exact current verifier
parity itself had no errors. The final oracle independently computes the
relevant role closure from the raw catalog before exhaustive semantic closure.
V1 also paid full graph recapture on clean revisions; v2 avoids that.

## Prospective topology transfer

30 independent typed layered DAGs with variable-width branches, randomized
mixed guards and shared/nonshared paths; 180 snapshots, 150 actual revisions.
All independent oracle and both full verifier comparisons agree, including
newly reachable subjects, local deletion, changed guard, source-only revisions,
and added competing path. Every one of 150 revisions faster than strongest
full comparator; 30 cold captures all slower.

| Work | Incremental | Strongest full per-case |
|---|---:|---:|
| All 180 snapshots including capture | 911,321 | 1,061,706 |
| All 180 end-to-end | 1,499,943 | 1,650,328 |
| 150 warm revisions | 709,570 | 891,236 |
| 150 warm revisions end-to-end | 1,203,668 | 1,385,334 |

Warm end-to-end median .893×. Initial cold issue median 1.117× end-to-end.
These are measured logical-work savings, not hardware timings. Keep the
mechanism optional/default-off and use ordinary full verification for
one-off queries, unknown cadence, changed catalog, or unqualified previous
handle. No automatic retry of stale or conflicting proofs.

Actual equal pooled work on 150 prospective revisions, including current
candidate construction, current pin and full verification:

| Cap | Incremental | Full trie | Full set |
|---:|---:|---:|---:|
| 4,096 | 21 | 18 | 13 |
| 8,192 | 84 | 83 | 72 |
| 12,288 | 127 | 112 | 90 |
| 16,384 | 144 | 133 | 121 |
| 24,576 | 150 | 150 | 148 |
