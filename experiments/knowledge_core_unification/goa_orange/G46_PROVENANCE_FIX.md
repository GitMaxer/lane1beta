# G46 – exact evidence and namespace hardening found by adversarial review

N17 independently reproduced a concrete integrity defect in the detached
GOA current-region model: Point.wire previously hashed only the query key
of Point.evidence, while the separate Region.receipts table held the actual
frame. A caller constructing a new frozen dataclass with replaced point
frame pins (same query, coordinate, unchanged region receipts) could keep
the historical digest unchanged. Live requalification returned current,
and rigid projection / context rank emitted forged source lineage. Replacing
CAL group labels in those frames could also make a numerically independent
CAL appear from dependent original groups. No native execution grant, but
false source provenance in a supposedly current geometry result.

Fix: Point.wire binds exact query key AND full Frame.wire hash for every
referenced frame. Region and Atlas digest schemas v2 explicitly invalidate
historical v1 identity. Requalification also requires exact reconstructed
region equality, not merely digest equality. This preserves current
legitimate source observations, rejects forged point/receipt data even
after a new numerical map fit, and does not change HKB facts or native
source qualification. Historical benchmark digest records belong to their
original commits; they are not current v2 admission objects.

Second defect: a caller could relabel an Atlas namespace while leaving
actual current receipt bytes intact; ranked current/prepare/union passed
and returned misleading atlas identity. Actual independently populated
foreign body control already denied (different pins/anchors).
Added foreign-namespace preflight to ranked current/prepare/multi and
direct target/read/conditional/product/relative routes so wrong namespace
never triggers target acquisition. Cold same-namespace current HKB
reconstruction remains allowed where previously supported, no hidden
native provenance grant.

Tests cover forged held source point frame, forged target query+receipt,
repeated-source CAL group forgery, namespace spoof and zero target calls.
34 targeted existing+new tests before additional CAL control, then four
provenance-specific tests all passed. Full scoped suite must rerun before
publication; no edits to HKB or native core, no guard bypass.

## G47 offline structure preflight

After live-boundary fix, add a second early diagnostic guard: rigid align
checks Region's exact reconstruction from its own receipt table; ranked
align and relative atlas check only caller-selected FIT/CAL anchors
against the declared table. Replaced evidence, forged dependence labels
or inconsistent points cannot create a numerical candidate from a
structurally inconsistent snapshot. This is **not** authentication of a
fully fabricated but self-consistent table; current actual HKB re-read
and exact equality remain mandatory. No widening of ranked requested scope.
25 targeted cross-space, ranked, provenance, union and relative atlas
tests pass. Explicit rigid/ranked v2 map digest schema is versioned.
