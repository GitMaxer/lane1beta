# CSA43 — support-sensitive trainable local chart composition

**Research scope:** explicitly supplied ordered chart alignment, learned
numerical output, not factual knowledge, autonomous relationship discovery,
graph traversal, semantic/causal composition, or native activation.
No HKB write by the adapter. This extends CSA42's actual common witness
support distinction to **learned** coordinate maps; unlike CSA29 cycle
synchronization, there is no global synchronization or arbitrary route
search, only a fixed caller-supplied A→B→C and A→C comparator.

## Model / support contract

Each chart provides explicit unique anchor IDs, actual/dependent group IDs,
and finite observed coordinates. A shared anchor must have identical
group identity across charts; no absent chart value is reconstructed
for FIT. For route (A,B,C), common support is exact anchor rows observed
in all three, not merely the same actor appearing at different windows.
The caller can explicitly use common, independent paired-hop inventories,
actor-group and paired-row matched controls, or a conservative equal
unique-coordinate acquisition cap. The latter selects at most
floor(3*n_common_group/4) rows per actor **per hop**, hence even if B's
selected rows for the two hops were fully disjoint, total selected
chart-coordinate rows cannot exceed common triple acquisition cost.
All selection uses only explicit FIT actor groups, exact available
anchor IDs and fixed seed ordering, never CAL or held targets.

For each paired hop fit weighted standardized affine ridge, truncated
rank2 affine predictor, or orthogonal Procrustes on normalized
coordinates. Each actual actor gets equal total weight regardless of
row multiplicity. Ridge fractions (.001,.01,.1,1) selected using
leave-whole-FIT-actor-out normalized target-coordinate MSE, no held labels or
CAL selection. Require at least 3 independent FIT groups per learned
map; the common path refuses when that common group inventory is
insufficient. Orthogonal map is orthogonal in FIT-normalized space;
raw-coordinate affine conversion may be scaled. Rank2 predictor returns
model-estimated full coordinates because FIT has measured target rows;
it does not assert an observed target complement or verified fact.

Strong controls: direct A→C full ridge/rank2/orthogonal over all
available paired rows, direct fit on same common subset, direct full
ridge with selected coordinate budget <= common triple budget, raw
identity, FIT-normalized identity and measured FIT target mean.
A two-hop rank2 model requires 640 B of serving coefficients at width8,
vs full direct affine576 B; direct is under the chain memory budget.
Stored numeric means add 128 B and64 B respectively for diagnostics;
explicit FIT source metadata/evidence and acquisition costs are separate.
Full two-hop affine has twice the parameters of direct full affine,
so its comparison is not an equal training-parameter budget claim.

Optional affine collapse computes mathematically equivalent serving
coefficients (full matrix+bias, or contracted rank2 factors+bias).
Floating-point evaluation order changes: compare numerical error only;
never claim bitwise identical execution. Original intermediate support
proof and both fitted hop maps remain necessary to requalify current
source evidence, although a downstream final-coordinate-only prediction
may be served from compact coefficients. Collapse is not the default
current HKB route evaluator.

## Actual-source experiment

Fresh split seeds of pinned MHEALTH 480 synchronous acceleration
windows and PAMAP2 256 complete common-action acceleration windows
(CSA27/29 official source manifests). Only synchronized acceleration
descriptor views; no ECG, biometric identity or causal sensor inference.
Actor/window IDs are exact same physical window identity, different
source device views from same actor not independent factual witnesses.
MHEALTH 5 FIT/3 independent CAL/2 held actors; PAMAP2 4 FIT/2 CAL/2 held.
Whole activities omitted from FIT (8/12 known MHEALTH, 5/8 known PAMAP2).
All learned support selection and model coefficients fixed before CAL
or held query openings. CAL reports a fixed 5% normalized MSE improvement over
FIT target mean gate, not a production proof (small independent sample).
Held source chart file separate from held target audit; prediction
commitment before opening audit. Three fixed cyclic ordered routes per
seed (6 seeds/domain; 36 routes per availability scenario across domains).
No fit/cal/held actor overlap.

Four conditions:
- complete actual triple availability;
- independently controlled random30 missing chart rows;
- pair-heavy: first observed window per actor/activity is complete,
  other windows occur in explicit two-chart subsets. This intentionally
  tests a potentially biased common support sample, not a random
  representative common subset;
- group-skew: only two actor groups have complete triples, remaining
  actors missing one whole chart. Enforces common-group refusal.

The available source chart FIT files are read once before model fitting.
Reported selected-coordinate rows quantify logical support used by
each map and counterfactual acquisition cap; all models are charged
the common supplied inventory and **no source read saving inferred**
from subset selection alone. Separate real HKB controlled fixture
experiment measures actual source reads and source-current proof
transport, not sensor prediction accuracy.

## Actual-source numerical results

48 fixture split/availability panels × three explicit routes =144
route panels. 5,352 model/context summaries and 215,040 held
row-predictions (many arms over the same observed windows, not that
many independent witnesses). 492 requested model fits refused for
insufficient independent actor/anchor support. All group-skew common
maps refuse: common actor groups are exactly 2, despite 64 rows
MHEALTH /40 PAMAP2. Independently supported affine chain fits remain
available MHEALTH18/18 and PAMAP2 6/18; direct available 18/18 and
12/18, respectively. Independent paths are legitimate predictive
models on different populations, **not** common-witness path proof.

Mean held **new-activity** RMS per domain/scenario (lower better,
CAL-normalized target coordinates, actor-weighted, 18 route panels
where defined). Row counts and selected FIT budgets below.

| Domain / availability | common rank2 | independent rank2 | matched rank2 | matched coordinate-cap rank2 | direct full affine within common coordinate cap |
|---|---:|---:|---:|---:|---:|
| MHEALTH full | .791 | .791 | .791 | .785 | .812 |
| MHEALTH random30 | .790 | .793 | .794 | .791 | .838 |
| MHEALTH pair-heavy | .799 | .794 | .797 | .805 | .838 |
| PAMAP2 full | .772 | .772 | .772 | .772 | .732 |
| PAMAP2 random30 | .798 | .802 | .824 | .839 | .796 |
| PAMAP2 pair-heavy | **1.673** | .788 | .875 | .953 | **.760** |

The rank2 common chain uses the same paired row count as matched and
the upper unique-coordinate acquisition cap of the direct affine
control; original serving coefficients 640 vs576 B. MHEALTH common
rank2 wins the direct-budget affine comparator in 8/18 full, 10/18
random30, 11/18 pair-heavy. PAMAP2 wins only 5/18, 6/18, 0/18.
No universal rank2 composition superiority.

At the larger two-hop full affine model budget, common vs independent
vs matched vs matched-coordinate-cap mean held new-activity RMS:

| Domain / availability | common | independent | matched | matched coordinate-cap | direct budget |
|---|---:|---:|---:|---:|---:|
| MHEALTH full | .733 | .733 | .733 | .726 | .812 |
| MHEALTH random30 | .723 | .735 | .744 | .797 | .838 |
| MHEALTH pair-heavy | .742 | .744 | .811 | .865 | .838 |
| PAMAP2 full | .729 | .729 | .729 | .744 | .732 |
| PAMAP2 random30 | .772 | .770 | .791 | .812 | .796 |
| PAMAP2 pair-heavy | **1.681** | .752 | .866 | .953 | **.760** |

Complete support is the expected equality control. MHEALTH random30
common affine mean improves on independent while requiring less
selected data; wins 8/18 individual routes, not robust universal
superiority. PAMAP2 pair-heavy common loses to independent in every
affine route, and to equal actor/paired-row matched in17/18. At the
conservative same-or-lower unique-coordinate cap, the independently
matched model also strongly outperforms common. This distinguishes
sample **representativeness** from simple amount and shared actor
count. Common exact row provenance is not a guarantee of prediction
generalization; first-window-only sampling in this controlled
availability pattern materially changes FIT distribution.

Selected mean FIT coordinate rows (not physical read savings):
MHEALTH random30 common167 / matched194 / independent259.7 / matched
cap146.2 / direct-budget157.2; pair-heavy120 /150.2 /280 /114.6 /120.
PAMAP2 random30 83 /96.9 /129.4 /68.7 /77.2; pair-heavy60 /75.2 /140
/46.5 /60. Actual available full source inventory means respectively
336.5 /360 and 167.5 /180. Common exact aligned anchors mean MHEALTH
55.7 random30/40 pair-heavy; PAMAP2 27.7/20, with every original
FIT actor still represented. Equal actor count alone does not remove
first-window selection bias.

PAMAP2 pair-heavy common affine CAL gate qualifies10/18 even though
mean HELD-new RMS1.681 (FIT mean control1.070). Common orthogonal
4.776 /0 qualified under the same regime; orthogonal rotation does
not fix support selection bias. Strong direct available affine .739
and independently supported chain .752 are practically preferable,
with CAL18/18 in this regime. Do not select or enable common map by
geometry elegance, nor reinterpret independently supported maps as
a proven common trajectory. A fresh, predeclared representative
common-anchor acquisition control is a possible future study; do not
retrofit the existing held partitions.

### Optional collapsed serving coefficients

All 48/48 original FIT and held prediction commitments were unchanged
when adding the diagnostic. 4,488 model/context summaries with learned maps have a compact
mathematical collapse diagnostic, max numerical difference from
sequential map execution across held source rows 7.46e-14 (not
bitwise and not a target-truth bound). Rank2 chain640→320 B, full
affine/orthogonal1,152→576 B; direct affine already576 B, no change.
Proof/retained numeric and FIT manifests still include original maps
(768 B rank2,1,280 B full plus support metadata/evidence). Collapse
is useful only as an explicitly bounded numeric optimization, not a
way to delete intermediate source dependency or evade current
qualification.

## Actual current HKB proof / transport boundary

Separate controlled authored HKB fixture (not the real sensor
experiment): exact 4D/8D affine-generated coordinates, two controlled
fixture reports per anchor to satisfy HKB admission, actual source
group dependencies merged with explicit caller group IDs, five FIT
and three independent CAL group domains. Twelve fixture owners
(3 seeds ×2 widths ×partial/group-skew), all exact selected typed
chart packets, identity and source-frame associations. One source
owner namespace; role/time/facet scope and actual current pin
requalification. FIT and CAL dependency components built by
union of actual source-group and caller-group overlaps. No held
target query before prediction commitment; actual held source group
overlap with FIT/CAL strictly refuses. Current query reads source
chart only, never B/C held values. Model exact refit checks array
shapes, types, bytes, route, support policy and selected rows; forged
coefficients or enlarged scope refuse. Current decision digest
binds exact ordered model/source support/query frame receipts,
source pins, role/time and predicted coordinates.

253 result/refusal rows: 146 actual current predictive reads,
all146 cold-receipt/prediction/digest exact; 54 explicit support/FIT
refusals and53 independent CAL refusals. All FIT-admitted rank2 maps refused by
fixed .03 absolute CAL tolerance on these controlled full-coordinate
fixtures; no hidden complement relabeled as observed. Common and
matched maps refuse all group-skew panels (only two shared groups).
Independent full affine survives that regime. Controlled synthetic
linear fixture errors are not evidence of sensor/semantic
generalization:

| Regime / model | qualified predictions | median held max absolute coordinate error | current calls | current source receipt bytes |
|---|---:|---:|---:|---:|
| partial common affine | 12 | .000140 | 119 | 180458 |
| partial independent affine | 12 | .000141 | 119 | 180458 |
| partial matched coordinate-cap affine | 12 | .000171 | 119 | 180458 |
| partial direct affine | 12 | .000081 | 73 | 110731 |
| group-skew independent affine | 12 | .000157 | 115 | 174376 |
| group-skew direct affine | 12 | .000077 | 61 | 92535 |

HKB proof retains all explicitly supplied route candidate packets
plus independent CAL, including unused FIT pair rows, since support
selection is bound to the declared acquisition inventory. This is
conservative—not a minimal dependency proof and not a read-saving
implementation for common-subset fitting. Direct A→C proof supplies
only A/C observed pair packets and A/C CAL; it does not depend on B.
After equal-value intermediate B source revision, 98/98 qualified
chain reads refuse stale support and48/48 qualified direct A→C
current predictions, pins and decision digests remain exact. The
read-only adapter does not alter HKB archive; controlled fixture
authors are the only writers. No persistent current authority,
truth prediction, graph or native changes.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_support_composition --mhealth PATH/MHEALTH.zip --pamap-descriptors PATH/goa-sync-descriptors.json --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_support_composition --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_support_composition_hkb
python -m unittest experiments.knowledge_core_unification.goa_orange.test_support_composition -v
~~~

Compressed results preserve pinned source manifests, FIT/prediction
commitments, complete held/CAL metrics, refusal and observation/parameter
budgets. Eight focused tests: exact common/matched support, conservative
equal unique-coordinate cap, HKB current exact scope and intermediate
source revision isolation, forged coefficients/shapes and enlarged scope,
common group insufficiency with independent path available, group-alias
CAL/query refusal, wrong time before reads, cold prediction/digest
parity and optional approximate mathematical collapse. Aggregate266
tests passed with the additional collapse test; latest focused8/8.
