# CSA47 — source-routed local residual charts with strict serving cap

**Research scope:** context-dependent local B geometry for an
explicit actor-disjoint A–B/B–C predictive route, no direct paired
A–C FIT anchors, no graph traversal, HKB-write operation, native
readout, invented hidden B coordinates or factual/causal claim.
This tests whether multiple local charts are useful beyond a
single measured shared latent basis; no forced architecture change.

## Local chart model

Start from CSA46 whitened-sum measured common B latent rank1 or
rank2 basis. Strict source B measured span intersection, variance
overlap and conditioning guards remain. Fit rectangular A→z_B and
z_B→C ridge maps on actual paired AB and BC rows, actor balanced.
B1 and B2 observations from disjoint actual actor groups share
explicit B chart coordinate semantics. No A-C paired FIT rows.

Cluster measured B1/B2 latent points together using source-only
deterministic actor-weighted k-means (equal cohort mass, each
actor equal within cohort, farthest initialization), K=2 or3.
Compare two explicit membership constructions:

1. Hard Voronoi membership, each FIT B point only nearest center.
   Convex hulls of distinct Voronoi cells have disjoint interiors,
   so strict inner-ball support cannot substantially overlap.
   Soft gating on these supports is expected to collapse to hard
   routing. Test this rather than claim a soft mixture benefit.
2. Overlapping source-only neighborhoods: alongside nearest chart,
   include charts whose squared distance <=2*nearest squared
   distance +.25*median nearest squared source distance.
   Source geometry alone decides membership; B target regression
   labels do not affect chart assignment.

For each chart require measured local rows from at least two
actual actor groups **in both cohorts** (MHEALTH), three for
WISDM. Construct separately measured cohort convex hulls
(in rank1 observed intervals; rank2 numeric hull halfspaces).
Fit largest common inner ball by Chebyshev-center linear
program for rank2, interval intersection for rank1. Explicit
margin1e-8 and independently check all actual supplied hull
halfspaces to ensure accepted radius is inside their numeric
intersection. If degenerate/no positive inner support, collapse
that local chart. This conservative numeric inner support
does not assert exact factual manifold membership or observed
intermediate target values.

Fit a local **residual correction** to observed BC target residuals
relative to the frozen global latent→C map, using actor-balanced
constant vector offset or rank1 linear residual around the
common support center (fixed regularization .1, shrink .5/1).
The query observes A only, predicts z_B, then applies hard
nearest qualifying chart or normalized exp(-relative squared
distance) soft weights over qualifying inner balls. No measured
held B accessed. No qualifying chart → explicitly refuse local
result; a frozen global numeric prediction is available as
separately labeled fallback. Overall held RMS reports this
hybrid/fallback prediction; selective local conditional RMS
also scored against global on exactly the same active subset.

**Exact serving parameter budget** equals the strong collapsed
full affine direct-coordinate control: 576 B width8 MHEALTH,
336 B width6 WISDM. Counts both base rectangular maps, every
local center/radius, bias and any rank1 slope factors. Shrink
absorbed into fitted coefficients; no hidden learned gate
weights. Candidate creates too many parameters → refuse,
not silently increase cap. Retained basis/statistics, original
source support proofs and group metadata separate costs.
Simple rank/affine bridges and their collapsed coefficients,
label-free direct mean/marginal, direct class-centroid affine
and a compact source/target centroid control **within the same
cap** are available. The latter uses explicit known FIT
context labels and FIT-only source/target centroid compression
(rank pair chosen by reconstruction loss), float32 stored
parameters, no paired A–C rows. Same no-direct-pair source
budget and explicitly different label information.

Controlled local coefficient replacement tests geometry scope:
keep frozen global model, centers/radii/gates and all other
residuals exactly. Hard routes or soft rows with zero replaced
chart weight must retain binary64 outputs exactly. Overlapping
soft chart memberships can change shared routes, not guaranteed
isolated old chart behavior. This is numerical locality of a
controlled coefficient intervention, not semantic memory
retention across global refits.

## Protocol

Fresh split seeds of CSA45/46 verified public sources:
[MHEALTH](https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset)
480 synchronous acceleration-only windows; three actual sensor
roles, no ECG. [WISDM](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2Band%2Bsmartwatch%2Bactivity%2Band%2Bbiometrics%2Bdataset)
899 exact actor/activity coarse device-descriptor records, four
measured channel roles (phone/watch acceleration/gyro referenced
to same-device gravity). Different views of one physical group
not independent factual witnesses; cross-device match not
synchronous. No biometric inference. Fresh MHEALTH six seeds
3 AB FIT/3 BC FIT/2 CAL/2 held actors, 8/12 known activities.
WISDM six fresh seeds 10 AB FIT/10 BC FIT/6 DEV/6 final CAL/
19 held actors;12/18 known activities. Three/four fixed
composite role routes respectively. Individual role known from
one hop; not discovery of unknown role semantics.

Zero A-C paired FIT anchors. Candidate models fitted before
DEV/CAL/HELD. WISDM DEV paired A/C evaluation observations
from separate actors, **known activities only**, additional
validation information not FIT nor held omitted activities.
DEV selects local model only if >=20% active coverage and
no deterioration relative to its frozen global base on DEV;
strong DEV baseline under same serving cap separately selected.
Independent final CAL operational local gate: >=20% local
coverage, >=2% reduction in normalized MSE versus exact same
frozen global model and >=5% reduction vs FIT target mean.
If fails, local candidate not qualified; HELD diagnostics even
when refused are reported separately, no production claim.
MHEALTH insufficient actors for independent DEV+CAL under this
strict split, so fixed candidate evaluation only. Never select
model or geometry on HELD or retune prior study. Held A query
file separated from B/C target audit. Source support and extra
DEV targets explicitly charged.

## Fresh real-source results

42 role/split panels,3,656 held model/context summaries and
375,967 repeated-arm query-row predictions (not independent
witness count). 42/42 fitted/prediction commitments exactly
unchanged when adding same-subset conditional accounting.
1,892 of 2,688 proposed local configurations refuse exact
serving cap; 796 fit configurations (576 MHEALTH,220 WISDM)
plus 18 DEV-selected repeat result arms. MHEALTH no collapsed
local chart among admitted configurations. WISDM29 evaluated
arm instances have some collapsed chart due to local actual
group/support constraints (often rank2); no all-chart collapse
in these admitted fixtures. This is not a guarantee of
general noncollapse (controlled disjoint inner support
fails closed).

Mean held **new-activity** RMS, lower better. Fixed examples
18 MHEALTH /24 WISDM role panels except unavailable budget
variants; no HELD model selection.

| Predictor | MHEALTH new | WISDM new |
|---|---:|---:|
| simple rank2 bridge (uncollapsed / collapsed same) | .789 | .982 |
| collapsed full affine bridge | .798 | 1.001 |
| direct label context equal local cap | .828 | .987 |
| global latent r1 | .781 | .999 |
| global latent r2 | .784 | .996 |
| local r1 K2 Voronoi hard constant | .786 | .995 |
| local r1 K2 overlap hard constant | .787 | .994 |
| local r1 K2 overlap soft constant | .788 | .994 |
| local r1 K2 Voronoi hard rank1 slope | .782 | budget refused |
| local r1 K2 overlap soft rank1 slope | .784 | budget refused |
| local r2 K2 overlap soft constant | .783 | 1.162 (1/24) |

MHEALTH rank1 local slope can improve known mean .593 global
→.564 Voronoi/.561 overlap soft, but no new-activity benefit
(.781 global→.782/.784). Conditional local subset controls
matter: Voronoi slope new active subset .7295 vs same-subset
global .7287; overlap soft slope .7215 vs .7188. Rank2
overlap soft constant coverage about26.0% (Voronoi17.9%),
conditional comparison .7731 vs .7804 on16 measurable
active-subset panels, no broad transfer guarantee.
MHEALTH all admitted fixed local arms178/576 final CAL
qualify;214/576 lower HELD new fallback RMS than their
own global base, but repeated variants aren't independent
panel samples. No separate DEV selection claimed.

WISDM rank1 overlap local constant mean .994 vs global
.999, still worse than simple rank2 .982. Same active-subset
local RMS .9937 vs global .9982, 11/24 paired wins.
Overlap raises mean coverage (.975 vs Voronoi .931 for this
rank1 constant), not material accuracy improvement.
Only 5/24 final CAL qualify overlap-soft r1 constant vs
4/24 Voronoi. Larger rank1 slopes / most rank2 maps exceed
336 B cap (correctly refused). Compact equal-cap direct
label control308 B .987 new. MHEALTH equal-cap label563 B
.828 new, so no artificial weak label baseline.

WISDM independent known-context DEV selects an eligible
local model in18/24 panels,6 no DEV-eligible local. Final
independent CAL qualifies only5/18 selected; no universal
local advantage or default. Selected local HELD-new .9631
vs **same18** paired DEV-selected no-label strong baseline
.9721, wins8/18. Among the five final CAL-eligible local
panels .9983 vs baseline1.0329, wins3/5; tiny selected
subset, not reliable superiority. Selected local active
coverage .951; active same-subset local RMS .9640 vs global
.9739, wins12/18. All18 selected local overall candidate
outcomes are diagnostics, only5 pass final gate.
DEV-selected strongest baseline all24 mean .998 no-label,
.994 with explicit label controls (not comparable to
selected-only local coverage without matched cohort).
Route panels in a split share actors: aggregation by split seed
reduces selected WISDM local mean advantage to only3/6 seeds;
MHEALTH rank1 slope hard improves novel mean in3/6 seeds and
overlap-soft only2/6. Do not conflate selection or refusal-induced
coverage with predictive improvement.

### Old chart preservation and meaningful soft overlap

Voronoi supports yield zero overlapping soft gate appearances,
as expected from their hard cell membership. Explicit
overlapping neighborhoods do produce overlapping inner-ball
eligibility: 1,097 soft multi-chart held arm-row appearances
(including selected re-evaluations); hard gating still chooses
one eligible chart. But meaningful overlap did not turn into
reliable held predictive gain; both geometry and coefficient
representation must justify cost.

Controlled one-chart residual offset change across evaluated
models: 99,324/99,324 rows with zero weight on replaced
chart retain bitwise predictions;35,799 dependent rows
change. Every global prediction and gate-weight array remains
exact. These are repeated-arm numerical intervention outcomes,
not independent source votes. Soft shared routes can legitimately
be dependent on more than one chart; only zero-weight rows
are guaranteed unchanged. HKB source changes can force
whole selected support requalification; do not infer proof
locality from this coefficient intervention alone.

### Memory and source cost

MHEALTH actual serving cap576 B: global latent r1=200 B
(retained numeric392); K2 rank1 slope local504 B
(retained696), K2 constant360 B (retained552);
max admitted local512 B. WISDM cap336 B: global latent r1
152 B (retained312); rank1 K2 constant280 B (retained440);
max admitted328 B. Distinguish serving arrays from retained
basis/fit/support proof; no actual HKB/network latency
saving from coefficient budget. Whole measured source FIT
inventory common to all arms: median384 chart-coordinate rows
MHEALTH,472 WISDM (24,576 and22,656 coordinate bytes).
DEV uses additional direct paired validation on separate
actors (median70 rows /6,720 coordinate bytes in selected
local panels); no direct A-C FIT labels.

All actual source acquisition and selected source proof
costs are charged; numeric local chart parameter limits do
not waive current HKB source qualification.

## Actual current HKB source-local proof audit

Controlled generated piecewise-affine-coordinate HKB fixture
(three owners, width8, disjoint AB/BC actual source-group FIT
pairs, no direct paired FIT). True measured B support rank1
with two source latent neighborhoods, piecewise target offset
and slope. Independent CAL actual route endpoints, fixed
.03 active max absolute normative tolerance,20% local coverage,
2% normalized improvement relative to global base. No sensor
generalization claim. Six held source queries per configuration:
four designed inside measured common B geometric supports and
two intentionally outside. HKB proof binds actual typed
selected packet/frame receipts and disjoint actual+declared
source group sets, re-fits the local chart geometry/residual
arrays against current support and checks exact digest. Source
query A only, not held B/C target reads. Local support decision
and global fallback each explicit in current result digest.
No persistent chart authority, unsupported local outputs refuse.

24 model/configuration acquisitions (3 owners ×2
neighborhoods ×2 routes ×2 residual forms), all24 pass the
fixed controlled CAL gate. 144 current held queries:
96 local numerical predictions (all four inner-support
queries) and48 explicit local-support refusals (all two
outer queries; empty local prediction, nonexecuting global
fallback labeled separately). All144 cold receiver decision
digests, numerical predictions, and fallback exactly matched.
Controlled positive mechanism:
- Constant local correction median active held maximum
  absolute target error .002277 vs same-subset frozen global
  .003671; CAL mean gain about72.3%.
- Rank1 local residual median .001513 vs .003671;
  CAL gain about87.4%.
- Outside support global fallback median target error .031814;
  not a qualified local response.
These deliberately piecewise synthetic fixtures demonstrate
the operator can correct a local effect, not that it improves
the real held-domain tests above.

Fit114/current115 source calls per query (same actual source
proof scale as CSA45/46), median current187,086 source
receipt B. Model coefficients360 B constant/504 B slope
within576 B cap. No HKB source read reduction. All144 unrelated
held target source revisions keep the exact local-or-refusal
decision digest; all144 intermediate B source revisions
invalidate old local support proof. Source-only exact current
proof checked before local candidate geometry, so conservative
whole proof invalidation under B support change is not the same
as the controlled single-coefficient old-chart preservation
demonstration. Direct/triple FIT injection, forged residual,
wrong budget/policy and invalid scope refuse; no actual HKB
write by adapter.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_local_bridge --mhealth PATH/MHEALTH.zip --wisdm-descriptors PATH/atlas-descriptors.json --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_local_bridge --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_local_bridge_hkb
python -m unittest experiments.knowledge_core_unification.goa_orange.test_local_bridge -v
~~~

Compressed artifacts preserve source manifests, FIT/DEV/HELD
prediction commitments, complete metrics, local model caps,
measured active/refusal coverage and controlled locality.
Six focused tests cover measured inner-support refusal,
exact old-chart preservation, Voronoi hard/soft collapse and
actual overlapping soft neighborhoods, exact cap and label
control, strict actual HKB current/cold proof, explicit
outside-support no-local-result, unrelated held target vs
intermediate revision, direct FIT injection/forged model and
invalid policy before reads.
No general local gating advantage warranted; retain only
as a qualified research option, not default native mechanism. Combined 288/288 tests passed.
