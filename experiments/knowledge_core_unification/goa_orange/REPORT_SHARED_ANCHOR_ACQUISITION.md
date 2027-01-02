# CSA44 — representative shared-anchor acquisition under fixed FIT budgets

**Research scope:** source-only choice of explicit common FIT anchors for
ordered learned chart prediction, no graph search, invented missing
coordinates, HKB write, native readout or factual authority. Follows the
CSA43 negative finding that exact common provenance does not guarantee
representative training data (controlled first-window common sample of
PAMAP2). Fresh split seeds, no tuning the CSA43 HELD results.

## Acquisition and model contract

Input explicit observed source-chart A candidates, exact anchor IDs,
actual dependent actor group, caller-provided FIT context/activity stratum
and observed within-stratum window ordinal. One selected exact anchor per
(actor, FIT context) stratum for all common trainable A→B→C arms. All
available source A candidates normalized using FIT-only actor-balanced
mean and scales; source A candidate reads are fully charged.

Compare:
- First and last observed window (intentionally biased controls).
- Uniform hash-ranked selection, three fixed seed replicates; balanced
  deterministic cyclic ordinal by stratum.
- Source medoid (minimum average squared distance to all source
  candidates in the stratum); exact small subset k-medoids for direct
  two-window controls.
- D-optimal source information geometry: greedy max
  v^T G^{-1} v with augmented normalized source v=[x,1], initial G=I,
  rank-one information updates, fixed quota per stratum. Max-min
  global source diversity alternative. No target B/C coordinates in
  the selection or information criterion.
- Independent AB/BC acquisition: select exact *different* rows per
  stratum using the same observed A source inventory for decisions.
  Pair-count comparator uses n anchors per hop, requiring up to
  B 2n and C n target rows (3n total versus common2n).
  Target-cap control deterministically selects floor(2n/3) strata
  balanced across actual actor groups, both hops use that stratum
  set with disjoint windows; target rows3m<=2n and selected unique
  coordinate rows4m<=3n. Pooled AB variant uses the already observed
  B union with A source candidates, same target bytes, more paired
  support; not a common-witness chain.
- Direct A→C same n anchors (half common target cost), direct budget
  2n target C anchors (two per stratum: medoid/D-opt/uniform),
  direct full inventory C upper budget. Full affine direct576 B
  fits inside two-hop rank2 parameter budget640 B at width8.
  Full two-hop affine1152 B is a larger training/serving-parameter
  comparison, not equal training-model capacity.

All plans committed before target reads. Explicit selected target rows
only read with sparse indexed file seeks; B target reads deduplicated
across AB and BC per arm. Full direct contiguous read is one call.
Expected target archive hash checked in preparation and audited after
predictions, not a hidden full target read used to select anchors.
All map fitting uses CSA43 actor-weighted FIT-only group-fold ridge
selection and exact explicit anchor identities; no inferred group
values. Fixed independent CAL 5% normalized MSE improvement over FIT
target mean is diagnostic, not model selection. No HELD labels used by
selector or fitted maps.

Source representativeness diagnostic: RMS within-stratum source
coverage; logdet and condition of normalized source information matrix.
These are source geometry objectives, not measured target prediction
truth. A medoid can be more representative in source distance and
worse on held target predictions; D-opt can increase logdet while
worsening condition. No universal default.

## Data

Official pinned MHEALTH 480 synchronous acceleration windows;
PAMAP2 256 complete common-activity synchronous acceleration windows,
same verified descriptor extraction as CSA27/29/43. Fresh MHEALTH
six seeds (5 FIT /3 CAL /2 held actors; 8/12 known FIT activities),
fresh PAMAP2 six seeds (4 FIT /2 CAL /2 held;5/8 known FIT activities),
three cyclic ordered source→middle→target routes per seed. All
four actual windows per actor/activity are candidate source rows.
Within each route source A is physically separated from target B/C
and held target audit. Source A for another route is legitimate
source data but no route uses another route's target observations to
choose anchors. Same physical actor/window across chart views is not
independent factual evidence. Actor-disjoint CAL and HELD,
including wholly omitted activity; all plans/models frozen before
CAL/HELD audit. Report fresh split metrics, not a direct comparison
of absolute error to the previous split.

## Fresh real-source results

3,888 arm/context summaries and 155,520 held row predictions (many
arms on the same actor/window, not independent evidence counts);
12/12 selection and fitted-prediction commitments exactly preserved
on final replay. Mean new-activity held RMS (lower better):

| Common acquisition | MHEALTH rank2 | MHEALTH affine | PAMAP2 rank2 | PAMAP2 affine |
|---|---:|---:|---:|---:|
| first | .856 | .802 | 1.241 | 1.093 |
| last | .877 | .856 | 1.060 | 1.040 |
| uniform (3 reps) | .840 | .821 | .842 | .829 |
| balanced | .826 | .795 | .879 | .819 |
| medoid | .858 | .819 | .860 | .833 |
| D-opt | .829 | .791 | .836 | .808 |
| max-min | .828 | .800 | .847 | .813 |

Fresh PAMAP2 first-window bias substantially reduced by better
source-only acquisition at identical common support counts/target
bytes: D-opt vs first −32.6% rank2 RMS, −26.1% affine; wins14/18
rank2 and15/18 affine paired routes. Independent CAL qualification
first9/18 rank2,11/18 affine →18/18 both D-opt. Uniform is already
strong (.842/.829); D-opt vs three-replicate uniform mean wins9/18
rank2,11/18 affine; not a robust general advantage. MHEALTH D-opt
vs first wins10/18 rank2,12/18 affine with much smaller average
difference; balanced rank2 best among common arms, affine within .004 of D-opt.
Do not declare complex source selection universally better than
uniform or simple balanced ordinal.

Medoid minimizes measured within-stratum source coverage RMS (MHEALTH
.654 vs uniform .810/D-opt .879; PAMAP2 2.843 vs3.187/3.358),
yet its target error is not best. D-opt source logdet larger
(MHEALTH 22.012 vs first20.498; PAMAP2 19.630 vs first11.038),
while source matrix condition can be worse (PAMAP2 174.7 vs83.0).
Source geometry alone is not target prediction accuracy.

### Strong acquisition/parameter-budget comparators

| Model acquisition | MHEALTH rank2 | MHEALTH affine | PAMAP2 rank2 | PAMAP2 affine |
|---|---:|---:|---:|---:|
| common D-opt | .829 | .791 | .836 | .808 |
| independent pair D-opt | .819 | .791 | .821 | .808 |
| independent target-cap D-opt | .818 | .806 | .873 | .837 |
| independent target-cap D-opt + pooled AB | .865 | .810 | .859 | .818 |
| direct n D-opt (half target bytes) | .799 | .855 | .771 | .744 |
| direct 2n D-opt (equal common target bytes) | .844 | .871 | **.745** | **.737** |
| direct full upper | .835 | .903 | .760 | .755 |

PAMAP2 direct full affine at equal common target cost is better
than common rank2 in17/18 paired routes (stronger same-or-lower
640→576 B serving/training-parameter budget); direct **half**
target cost .744 affine even beats common full affine .808 in18/18.
In MHEALTH common affine .791 vs direct same-budget .871 is a
larger model comparison; common rank2 .829 vs same-target direct
full affine .871 improves average RMS, while direct half-target
rank2 .799 has the smaller endpoint-only model and better mean.
Use common support when ordered intermediate evidence matters;
do not replace a strong direct endpoint predictor merely to
introduce a geometric path. No universal common acquisition or
common composition superiority. Matched independent pair arms
spend more target reads and are not an equal target-budget control.

Common n=40 MHEALTH/20 PAMAP2 actual aligned anchors. Every common
strategy uses same observed source candidate inventory160/80
rows (10,240/5,120 B), selected target B+C80/40 rows
(5,120/2,560 B), paired rows80/40 and unique selected coordinate
rows120/60. Independent pair matches paired rows exactly,
but acquires B+C120/60 rows,7,680/3,840 B. Matched target-cap
independent uses m=26/13 strata, target78/39 rows
(4,992/2,496 B), paired52/26 and unique selected coordinate
rows104/52. Pooled AB uses observed B union and already
available A rows (same target reads, paired78/39, unique
selected coordinate rows130/65). Direct n buys C40/20
rows and direct 2n buys C80/40, no B target read. Direct
full buys C160/80 in one contiguous file read. Target bytes
do not establish latency benefit: actual sparse calls count
per row; contiguous full direct reads larger payload but
often faster local transfer. Median D-opt source selection
14.14/3.44ms MHEALTH/PAMAP2 vs uniform1.99/.91ms; simple
balanced2.42/.85ms. No HKB/network latency claim based on
acquisition bytes alone.

## Actual current HKB source-plan and selected-target proof

Six controlled authored affine-geometry HKB owners (3 seeds ×4D/8D),
40 FIT source candidate anchors, 5 declared actor-dependent groups,
two context strata/group and four ordinal windows/stratum. This is a
controlled generated-coordinate proof audit, **not** a new real sensor
dataset or independent source authentication. Existing HKB actual
reports and exact typed chart fixtures, two controlled witness reports
per anchor to satisfy HKB admission (merged dependency groups).
Source candidate plan acquisition reads only source A, all40 explicit
candidate packets. Bind exact selected 10 source IDs to caller-supplied
target packets in B/C or C-only, rejecting extras or missing bindings.
Source role/chart/time/facet schema matches exact plan; actual
source-group alias across falsely declared distinct actor groups
refuses. Group/context/ordinal metadata is explicit caller input,
not inferred true fact or graph relation.

Source plan proof binds exact source Region packet/full-frame receipts,
candidate metadata, geometry, selection rule/seed, selected IDs and
numeric selection manifest. Requalification rereads source A exactly
and recomputes plan; if any declared candidate source receipt changed
(even unselected), conservatively refuse stale selection. Selected map
proof separately binds current FIT/CAL actual ordered chart supports
(CSA43). For projection recheck source plan first, then current selected
composition (including CAL), then actual held source query only. Current
decision digest binds exact source candidate scope, plan digest and
selected composition decision/source evidence. No target query serving
or persistent plan authority. The proof does not authorize acquisition
of all unseen targets; only caller supplied selected target packets
are allowed.

166 controlled outcome rows: 140 qualified planned current predictions
all140 exact detached cold decision/prediction parity;2 independent
CAL refusals (medoid selections on one harder fixture),24 full-map
control predictions. After source B equal-value revision,36/36
affected selected-chain current paths stale;104/104 unselected-target
or B-independent direct paths retain exact decision digest. After
candidate A equal-value revision,140/140 planned projections refuse
before any composition/target reads. This is deliberately conservative
candidate-selection evidence, not a proof of minimal invalidation.

Actual current read costs charged (not source-only model proxy):
- Planning40 source A calls; then binding rereads candidate40 plus
  selected composition FIT/CAL48 chain or32 direct. Initial total
  source+binding128 chain/112 direct versus full-map fit138/92;
  plan overhead reduces or reverses acquisition savings.
- Each current planned chain projection rereads candidate40 plus
  selected proof/source query49 =89 total; planned direct40+33=73.
  Full chain139, full direct93. Selected target FIT observations B/C
 10 each versus full40 each (or C-only), CAL6 each separately
  required; no target values fabricated.
- D-opt representative partial chain mean median max absolute
  held coordinate error .000240 vs first .000501 in these controlled
  affine fixtures; direct selected D-opt .000077 vs first .000308.
  Full chain .000133, full direct .000069 controls remain strong.
  Planned D-opt current receipt bytes median candidate60,517 +
  composition74,550 chain (135,067 total) /50,202 direct (110,719),
  full current chain210,741/direct141,000. HKB call/byte saving
  true in this authored fixture; no full-organism/network latency
  conclusion. Current candidate reads overlap selected A support
  rereads; no unqualified cache optimization attempted.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_anchor_acquisition --mhealth PATH/MHEALTH.zip --pamap-descriptors PATH/goa-sync-descriptors.json --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_anchor_acquisition --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_anchor_hkb
python -m unittest experiments.knowledge_core_unification.goa_orange.test_shared_anchor_acquisition -v
~~~

Compressed artifacts contain exact pinned source manifests, source-only
selection and prediction commitments, budget and error rows, and actual
current source-plan/selected-map proof audit. Five focused tests
cover deterministic quota/coverage and matched target-cap selection,
source-only exact target inventory, cold current parity, selected vs
unselected target revision, stale candidate source preflight, forged
selection/target inventory, actual group alias and foreign namespace.
No native, HKB-write or graph change, no predicted verified knowledge. Combined 271/271 tests passed.
