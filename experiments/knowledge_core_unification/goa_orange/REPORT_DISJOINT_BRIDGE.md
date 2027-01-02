# CSA45 — held composite-role transfer with no direct paired FIT anchors

**Research scope:** explicit ordered learned A→B→C prediction using
actual paired A–B and B–C observations from disjoint actor/source
groups. There are **zero** A–C paired FIT anchors in the primary
arms. This is the reason to investigate an interspace atlas rather
than learn a direct map whenever possible. Numerical predictive
transfer, not exact geometrical composition law, verified target
knowledge, semantic or causal inference, graph traversal, native
activation, or HKB write.

## Model / support contract

Exact anchor IDs and group identities bind each AB/BC paired row.
Require disjoint actor group sets and anchor inventories for the two
FIT hops, at least3 distinct FIT actor groups per map. A–C direct
paired rows are structurally absent from the source FIT shard.
The two B inventories are measured in the same declared chart
coordinate semantics but from different actors. No missing B/C
values imputed into FIT. Use CSA43 actor-weighted, FIT-only
leave-actor ridge selection; full affine, rank2 affine, normalized
orthogonal Procrustes, compose two fixed maps. Rank2 outputs are
learned full-coordinate predictions from measured paired target
rows, not claims of an observed target complement.

Controls use the same available unpaired A and C observations
(already included in AB/BC acquisition), often fewer data/parameters:
- zero-pair identity, target mean, marginal diagonal means/scales,
  marginal covariance whitening/coloring (CORAL-inspired, fixed
  regularization, no paired anchors or target task labels);
- explicit common-entity **context label** controls: align means of
  the same known FIT activity label across disjoint A and C actor
  groups using affine ridge or orthogonal maps on class centroids.
  These are coarse shared label/category anchors, not paired actual
  actor/window observations. Strong direct control: classify query A
  by soft distances to FIT A context centroids, predict weighted
  FIT C context means. Temperature chosen on FIT A leave-actor
  activity discrimination only. No HELD labels used at query.
  Compact float32 parameters (optional PCA source projection chosen
  by explicit byte budget) to compare direct class-mean control within
  rank2 bridge storage budget rather than overcharge it.
- unpaired intermediate B marginal adaptation: align B1/B2 means
  and diagonal variances or covariance using observed B FIT geometry
  from disjoint actor groups, with no task labels. This changes
  predicted intermediate coordinate before BC; not an observed B
  truth. A label-using alternative estimates B2−B1 conditional
  means for shared FIT activity labels, weights them using the same
  source-only A classifier. Optional fixed FIT leave-actor source
  nearest-centroid distance threshold (90th percentile) falls
  back to unadapted bridge for out-of-threshold observations.
  No HELD context labels, direct A–C pair or held intermediate
  coordinates select an adaptation.
- separate extra-information direct control: four exact additional
  paired C targets per FIT1 actor, chosen by fixed hash ordering
  over distinct FIT activity labels and source anchors; sparse
  target reads. Full direct extra also obtains all actual paired
  C observations for FIT1 A. These are **not** primary no-pair
  competitors with equivalent information; quantify the additional
  recorded target data. No-pair models and predictions are committed
  before either extra C file is opened.

The CORAL control follows the covariance alignment idea from Sun,
Feng & Saenko, [Return of Frustratingly Easy Domain Adaptation](https://arxiv.org/abs/1511.05547),
with our fixed standardized local-coordinate variant, not a published
benchmark replication. All source/target mean and covariance
alignment maps are controls, not proofs of correct correspondences.

## Real data and split

- [MHEALTH (Banos, Garcia, Saez; UCI DOI 10.24432/C5TW22)](https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset).
  480 measured synchronous acceleration windows on chest, ankle,
  wrist; no ECG or other vital data used. Six fresh seeds, 3 AB
  FIT /3 BC FIT /2 independent CAL /2 held actors; 8/12 known
  activities. Three fixed cyclic sensor-role paths.
- [WISDM (Weiss; UCI DOI 10.24432/C5HK59)](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2Band%2Bsmartwatch%2Bactivity%2Band%2Bbiometrics%2Bdataset).
  Existing pinned 899 coarse participant/activity descriptor pairs
  from same-device aligned two-window acceleration/gyro signatures.
  Four explicit sensor-channel feature roles: phone acceleration
  invariant, phone gyro gravity-referenced, watch acceleration
  invariant, watch gyro gravity-referenced. Each width6 by splitting
  measured features/temporal components; gyro direction uses
  same-device acceleration gravity reference, so sensor-channel
  features are not independent physical truth. Cross-device match
  is coarse participant/activity correspondence, **not** synchronous
  timestamp alignment or biometric modeling. Six fresh seeds,
  12 AB FIT /12 BC FIT /8 independent CAL /19 held actors,
  12/18 known activities. Four fixed paths with novel composite
  endpoint role combinations (individual chart roles known via
  each separate hop, not autonomous unseen-role discovery).

FIT AB/BC shards physically exclude the other endpoint chart values
for those actor groups. Source held A file separated from measured
held B/C audit. All model fits and no-pair prediction commitment
precede extra direct C acquisition and both held intermediate/target
audit. CAL includes actual direct A-C validation pairs from separate
actors but does not fit/select any model; report a fixed 5% reduction
in CAL normalized MSE versus FIT C mean. Whole activities omitted
from FIT, held actors fully disjoint. No tuning previous CSA44 HELD.
The benchmark does not use actor identifiers as predictive features
or perform behavioral identity inference. Actual group identity
used only to pair observations, balance training and separate
independent groups.

## Fresh real-source results

42 source role/split panels; 1,932 held model/context summaries and
224,020 row predictions across repeated arms over the same observed
data. 42/42 no-pair FIT and prediction commitments remain exactly
unchanged when adding few-shot extra information controls.
No direct A-C paired FIT anchor in any primary arm.

Mean held RMS (normalized to independent CAL target scales, lower
better); MHEALTH18 and WISDM24 role/split panels each scope.
CAL qualification determined separately, not used to select arms.

| Model | MHEALTH known | MHEALTH new activity | WISDM known | WISDM new activity |
|---|---:|---:|---:|---:|
| bridge rank2 (no context labels) | .639 | .785 | .897 | .968 |
| bridge full affine (no labels) | .516 | .725 | .887 | .992 |
| bridge orthogonal (no labels) | .682 | .985 | 1.105 | 1.228 |
| bridge affine + B diagonal marginal | .512 | .718 | .886 | .992 |
| bridge affine + B CORAL marginal | .509 | .721 | .887 | .989 |
| bridge affine + source context shift | .502 | .723 | .882 | .985 |
| bridge affine + gated context shift | .503 | .724 | .884 | .987 |
| zero-pair identity | .889 | .878 | 1.312 | 1.340 |
| zero-pair mean | 1.010 | 1.025 | .990 | .999 |
| zero-pair marginal diagonal | .748 | .905 | 1.104 | 1.150 |
| zero-pair marginal CORAL | .715 | .919 | 1.108 | 1.165 |
| zero-pair context centroid affine | .545 | 1.005 | 1.031 | 1.172 |
| zero-pair context centroid orthogonal | .696 | 1.162 | 1.189 | 1.303 |
| zero-pair context mean (compact full) | **.392** | .731 | **.836** | **.957** |
| zero-pair context mean (rank-budget) | **.392** | .731 | .870 | .980 |
| extra few-shot direct rank2 | .709 | 1.125 | .911 | 1.045 |
| extra few-shot direct affine | .690 | 1.144 | .910 | 1.043 |
| extra full direct rank2 | .549 | .737 | .872 | .993 |
| extra full direct affine | .468 | .761 | .880 | 1.022 |

No-label bridging provides a useful predictive path where direct
paired anchors are unavailable. MHEALTH bridge rank2 beats mean on
all18 known and all18 omitted-activity route panels; full affine
.725 new activity vs best simple no-label direct identity .878
(17.4% mean RMS gain), no evidence of universal exact composition.
WISDM lower signal: rank2 .968 vs mean .999, wins17/24 new activity
and20/24 known; rank B-diagonal .965; conditioning scales matter.
CAL qualified rank2 18/18 MHEALTH,18/24 WISDM; diagonal B rank
adaptation raises WISDM qualification to21/24. Orthogonal control
not generally useful (WISDM only3/24 CAL). Label-context direct
controls produce a serious alternative **different information**
using explicit FIT context correspondences without actual A–C pairs.
MHEALTH compact label mean594.5 B under rank bridge640 B, known
.392 vs.639, new .731 vs.785 (rank bridge wins only7/18 new).
WISDM label rank-budget428 B vs rank bridge480 B: known .870
vs.897, new .980 vs.968 (bridge14/24 new wins,5/24 known).
WISDM compact full label644 B within full affine bridge672 B:
.957 vs.992 new; full affine bridge wins only8/24. Compact
parameters use float32; approximate serving classifier, not
current source-authority optimization.

B marginal/context adaptation does not demonstrate material
universal benefit: MHEALTH diagonal affine improves mean new
.725→.718 (11/18 paired wins); WISDM affine diagonal mean
unchanged despite15/24 paired wins; context shift changes
.725→.723 and .992→.985, extra parameter memory, no default.
Source-only threshold treats65.1% of MHEALTH and85.1% of WISDM
omitted-activity held queries as in-range; source distance not
a reliable novelty detector. Do not equate context adaptation
weights with learned semantic relation truth.

WISDM composite-role heterogeneity, new activity rank bridge /
zero-pair mean / label rank-budget:
- phone accel→phone gyro→watch accel: .966/1.015/1.007;
- phone accel→watch accel→watch gyro: .976/1.004/.975;
- watch accel→watch gyro→phone accel: .975/1.006/1.012;
- watch accel→phone accel→phone gyro: .955/.972/.924.
Novel explicit role combinations may benefit from a bridge,
or context-label relation model, but not uniformly.

Actual measured extra few-shot direct anchors (4 per FIT1 actor):
12 MHEALTH/48 WISDM extra C rows,768/2,304 B sparse target reads,
no extra pairs used by primary models. They do not automatically
outperform the bridge on held novel activities. Bridge rank2 wins
11/18 MHEALTH and16/24 WISDM new against extra few-shot direct
rank2; full additional direct is stronger on many known contexts,
but still not universal. These extra-information arms are not a
fair equivalent acquisition budget.

### Data/parameter budget

Median MHEALTH FIT AB96/BC96 exact paired rows, disjoint 3+3
actors,384 available chart-coordinate rows width8 (24,576 B).
WISDM median AB140.5/BC142.5 rows, disjoint12+12 actors,
567 chart-coordinate rows width6 (27,216 B). All primary
models use only this observed FIT inventory. Zero-pair
direct controls need only A/C marginal observations (roughly
half this available inventory); no hidden B/C or A/C paired
read. Same available source budget, direct controls can be
cheaper. Full extra direct additionally observes paired
C targets for FIT1 A (all AB rows) and loads separate
duplicated-A/target file; sparse few-shot reads explicitly
selected C rows only. Actual extra file/read costs preserved.

Serving coefficient budgets MHEALTH rank2 bridge640 B,
affine1152 B; WISDM480/672 B. Zero-pair marginal dense
control576/336 B, diagonal128/96 B, mean64/48 B,
identity0. Compact label direct budget594.5/428 B vs rank
bridges640/480 B; float32 full compact594.5/644 B within
full affine bridge budgets. WISDM rank-budget compact
uses FIT source PCA and a smaller stored source-centroid
projection; temperature fit from source-only actor folds.
Full compact WISDM performs better on held than larger
affine bridge with less serving memory, under explicit
available FIT context-label information. This is a material
strong control, not a label-free result. Intermediate
adaptation adds parameters; e.g. MHEALTH affine B diagonal
1280 B and context shift about2330 B. No memory/latency
benefit claimed for the latter.

Strict 3+3 disjoint FIT and independent CAL/HELD leaves
PAMAP2 too few actors for the same protocol; we chose
MHEALTH plus the 51-actor WISDM inventory instead of
claiming equivalent independence with very small groups.
No direct comparison across unrelated split populations.

## Actual current disjoint-support HKB transport proof

Controlled authored affine-coordinate fixture, six owners
(3 seeds ×4D/8D), AB24 measured fixture anchors (4 dependent
group domains), BC24 anchors (four distinct group domains),
no A–C/triple FIT anchor. B present across cohorts; no
A on BC FIT, no C on AB FIT. Six independent CAL anchors
(three group domains, actual route observations), held source
query only. Controlled synthetic witness reports used to
exercise HKB exact observed-point interface, not actual
sensor source authenticity.

Disjoint bridge proof first validates **only** explicit
AB or BC FIT paired packet inventories and disjoint
declared group sets, no direct or triple anchor before HKB
reads. Underlying CSA43 exact current typed FIT/CAL source
extraction and group union checks, then strict actual
source pin group disjointness across hop supports. Actual
source group alias across cohorts refuses even if caller
declares separate groups. The proof binds exact ordered
route, anchor/declared/actual group sets, fitted model
digest, exact packet/frame support region digests.
Each projection requalifies and refits the current model
against actual HKB, then reads only current source A query,
not held B/C or target C. The decision digest binds both
current composition and disjoint source proof. No source
authority persists across queries, no target truth
imputation. Real-data adaptation/classification arms above
remain numerical research, not enabled by this HKB proof.

26 result/refusal rows:16 actual current numerical predictions
(12 affine,4 normalized orthogonal),10 independent CAL
refusals (all6 rank2 owners and4 orthogonal). All16 cold
receiver prediction+decision exact. Controlled affine
held maximum absolute error median .000174, orthogonal
.010284 among CAL-qualified fixture reads. Fit114 actual
HKB calls (2×48 fit packets +3×6 CAL); each current query
115 calls, affine median174,430 receipt B (no read-saving
claim). All16 unrelated held target C equal-value source
revisions preserve exact source-only current prediction;
all16 intermediate B support revisions refuse stale
support. Direct/triple FIT injection, declared/actual
group alias, and forged disjoint proof tested. Actual HKB
archive remains unchanged by acquisition/serving; only
controlled fixture writer performs revisions.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_disjoint_bridge --mhealth PATH/MHEALTH.zip --wisdm-descriptors PATH/atlas-descriptors.json --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_disjoint_bridge --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_disjoint_bridge_hkb
python -m unittest experiments.knowledge_core_unification.goa_orange.test_disjoint_bridge -v
~~~

Compressed artifacts contain official source manifests, fixed
FIT/HELD prediction commitments, complete held/CAL metrics,
role/source budgets and explicit extra information costs.
Five focused tests cover disjoint actual actor/group FIT
validation, compact label control byte cap, source-only
unlabeled-arm invariance to FIT context-label permutation,
actual current cold/held-target/intermediate revision proof,
pre-read direct/triple injection and declared group alias,
actual source group alias and forged proof refusal.

No graph algorithm, HKB-write or native activation; no
learned semantic or source truth claim. The most defensible
integration is a qualified **predictive option** when no
direct anchor pairing exists, with explicit direct marginal
and label-common-entity baselines and refusal under
insufficient independent actor support. No universal B
adaptation/geometry default. Combined 276/276 tests passed.
