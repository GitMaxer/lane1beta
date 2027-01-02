# CSA46 — measured shared B latent geometry under actor-disjoint FIT support

**Scope:** explicit A→B→C numerical predictive transport with no
direct A–C paired FIT anchors. No graph traversal, native activation,
HKB write, semantic/causal composition, observed hidden B reconstruction,
or target fact claim. A learned predicted B latent vector is explicitly
different from full measured B coordinates and from target prediction.

## Mathematical model

Given exact paired AB and BC observed rows on **disjoint actor groups**,
learn a single B chart latent basis using measured B1/B2 cohorts and
their local paired covariance statistics. A–C FIT rows absent. B chart
has the same explicitly declared measurement geometry in both cohorts.
Weight each actual actor equally and give the two cohorts equal mass
for common FIT B mean/scale normalization.

Let locally centered normalized B domain covariance matrices be
G1 and G2. First intersect their **measured numerical covariance
supports**: retain eigenvalues above max(1e-10,1e-6 * largest domain
eigenvalue), require principal angles of the two measured supports
to have cosine >= 1−1e-8 for each claimed common direction.
Restrict all remaining computations to that common support. A mixed
vector with nonzero projections on both disjoint spans is not
evidence of an actually shared direction. Missing common support
rank refuses; no ridge-created latent rank. These are explicit
numerical rank/tolerance assumptions, not philosophical truth about
unseen measurements.

In the common span, with G=G1+G2, use symmetric pooled whitening
W=(G with eigenvalue floor .01)^(-1/2). Local predictive/relevance
signals derived only from actual paired observations:

    M1 = W Cov(B1,A) (Cov(A)+.01 I)^(-1) Cov(A,B1) W
    M2 = W Cov(B2,C) (Cov(C)+.01 I)^(-1) Cov(C,B2) W

A and C standardized using their own FIT cohort coordinates.
These are symmetric PSD association signals, CCA-inspired,
not a direct A-C canonical correlation fit. Compare four fixed
B latent bases:

- Pooled PCA on G (simple geometry control).
- Whitened sum M1+M2 (arithmetic signal combination).
- Regularized harmonic mean H = inverse(inverse(M1+.005I) +
  inverse(M2+.005I)); aims to preserve directions that carry both
  local predictability and relevance instead of one large signal.
- Overlap-harmonic: additionally weight H by the symmetric square
  root of O = I − abs(W(G1−G2)W) clipped to [0,1], penalizing
  measured B domain imbalance.

Require a nonambiguous requested eigen-subspace boundary.
Canonicalize the retained span by its projector and fixed
coordinate-axis projections/Gram-Schmidt (sign-fixed).
Within the selected subspace, **actual** projected domain
covariance (no regularizer) must be full numerical rank, minimum
pooled-whitened per-domain variance >= .05, conditioning <=100.
Fail closed for zero, disjoint or weakly observed directions.
Normalize selected coordinates by their actual pooled variance.
These guards establish numerical common support, not target accuracy;
independent CAL remains necessary.

Learn actor-weighted rectangular ridge maps A→z_B and z_B→C on the
two actual pair inventories separately. Ridge fraction selected
from (.001,.01,.1,1) by leave-whole-FIT-actor-out local prediction
risk. One shared B basis, no reconstructed missing B complement.
For prediction only, the latent coordinate may be adjusted by
unpaired FIT B1/B2 diagonal normalization, or a memory-capped
context mean shift from explicit FIT activity labels, inferred
via source-only A classifier with fixed FIT source distance gate.
No HELD labels used. Label-conditioned orientation is separate
information from no-label geometry. No new facts or candidate
authority inferred from source group agreement.

## Serving memory and strongest controls

Rank1–4 candidates under **joint serving array budget** equal to
CSA45 uncollapsed simple rank2 bridge: 640 B width8 /480 B width6.
Budget counts both rectangular affine weights/biases and any
intermediate normalization or context classifier/shift parameters.
Do not count unseen target coordinates as latent observation.
Retained numeric basis/origin/statistics/fit means and explicit
support records remain separate costs. Orthogonal/simple rank/full
affine bridges, zero-pair mean/identity/marginal covariance,
common-label centroid controls and compact label direct control
at explicit byte cap remain comparators. No direct A–C FIT anchors.

Crucial strong final-coordinate-only control: simple learned
rank2/full affine bridge can mathematically collapse into one
affine prediction (CSA43) serving320/576 B width8,240/336 B width6.
Binary64 operation order changes; approximate numerical parity
only; original intermediate support proof remains necessary.
It is not a shared **B** latent space, but if the requested task
only needs final C, it removes any automatic serving-memory
advantage of explicit common latent representation. Report it
and allow it in equal serving budget DEV selection.

## Fresh data, evaluation and validation information

Same pinned public sources as CSA45: [MHEALTH UCI DOI
10.24432/C5TW22](https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset)
480 synchronous acceleration-only windows (no ECG);
[WISDM UCI DOI 10.24432/C5HK59](https://archive.ics.uci.edu/dataset/507/wisdm%2Bsmartphone%2Band%2Bsmartwatch%2Bactivity%2Band%2Bbiometrics%2Bdataset)
899 exact actor/activity coarse device-descriptor matches, four
sensor-channel feature roles width6 as CSA45; gravity-referenced
gyro channels depend on the same device accelerometer reference,
cross-device matches not synchronous, no biometric model.
Fresh six seeds each, explicit cyclic MHEALTH three and WISDM
four role combinations. Individual chart roles available in
one FIT hop; composite endpoint role never paired in FIT, not
unseen name/role discovery.

MHEALTH 3 AB FIT +3 BC FIT actor groups,2 independent final
CAL,2 HELD,8/12 known FIT activities. No extra independent DEV
actor groups available at this strict split, so report fixed
rank candidates and final CAL without adaptive rank selection.
WISDM10 AB FIT +10 BC FIT +6 DEV +6 independent final CAL
+19 HELD,12/18 known activities. All models/bases fitted and
committed on actual AB/BC paired FIT only, then DEV uses
**only known FIT activity contexts** from six disjoint actors
with actual A/C validation pairs to choose rank/method.
DEV is extra direct validation information, never FIT or HELD;
held omitted activities untouched by selection. Compare DEV
selected no-label latent family, latent with label orientation
eligible under same cap, strongest no-label baseline and
label-eligible baseline (including collapsed simple bridge).
Independent final CAL fixed 5% normalized MSE improvement over
FIT C target mean, small group sample diagnostic not deployment
authority. Held A source query physically separate from measured
held B/C audit; all predictions committed before audit.
No retuning CSA45 HELD.

## Results: real-source predictive transfer

42 fresh role/split panels; 4,344 arm/context summaries and
510,612 held row predictions (not that many independent witnesses).
42/42 fitted-model and held prediction commitments unchanged on
final accounting replay. 276 requested latent configurations
refused explicit serving memory cap (168 raw/diagonal over cap;
108 context orientation cannot fit cap). Real B support full
measured numerical rank in tested domains (8 MHEALTH/6 WISDM);
no actual overlap guard refusals in this real full-support sample.
Controlled nonoverlap and low measured rank tested below.
No direct A–C FIT pairs in any primary model.

Means of held known/new-activity normalized RMS, lower better.
Selected examples; complete all-rank/method rows in artifact.
No tuning or selection on HELD.

| Model | MHEALTH known | MHEALTH new | WISDM known | WISDM new |
|---|---:|---:|---:|---:|
| simple rank2 bridge (or collapsed) | .658 | .881 | .915 | .944 |
| simple full affine (or collapsed) | .502 | .881 | .906 | .953 |
| direct zero-pair mean | 1.028 | 1.087 | 1.034 | 1.054 |
| direct label mean compact at rank cap | .413 | .861 | .905 | .951 |
| pooled PCA latent r2 raw | .599 | .907 | .914 | .948 |
| whitened sum latent r2 raw | .577 | .877 | .911 | .956 |
| harmonic latent r2 raw | .657 | .916 | .906 | .955 |
| overlap-harmonic latent r2 raw | .665 | .946 | .908 | .951 |
| overlap-harmonic latent r3 raw | .564 | .903 | .903 | .953 |
| overlap-harmonic latent r4 raw | .516 | .880 | .905 | .956 |
| overlap-harmonic latent r2 diag | .664 | .945 | .907 | .954 |
| overlap-harmonic latent r1 gated context | .775 | .980 | .922 | .982 |
| overlap-harmonic latent r2 gated context | .666 | .945 | budget refused | budget refused |
| DEV-selected no-label latent | no DEV | no DEV | .895 | .952 |
| DEV-selected no-label strong baseline | no DEV | no DEV | .908 | .948 |
| DEV-selected label-eligible latent | no DEV | no DEV | .895 | .952 |
| DEV-selected label-eligible baseline | no DEV | no DEV | .891 | .952 |

MHEALTH whitened-sum r2 improves known activity mean versus
independent rank2 bridge .658→.577 (wins17/18) while new activity
.881→.877 only a tiny mean difference (wins12/18). It does not
beat full affine on known activity at same final-only serving
cap. WISDM pooled PCA r2 new .948 vs simple rank .944, wins10/24
new. More complex harmonic basis generally **not** better than
pooled PCA or whitened sum. Overlap-harmonic penalty reduces
MHEALTH r2 new performance relative to harmonic (.946 vs.916)
and wins only7/18. WISDM no consistent advantage.
Label-context direct remains strong at equal memory, and explicit
latent context adaptation generally weak or cannot fit the cap.
Independent DEV choosing latent rank/method does improve WISDM known
relative to selected no-label baseline (.895 vs.908,20/24 paired)
but not novel activity (.952 vs.948,11/24). Final independent CAL
qualification19/24 each; adding label-eligible candidate does not
change selected latent family, and label-eligible baseline wins
or ties held mean. No universal shared latent superiority or
default recommendation. The useful result is a qualified explicit
B latent option, not stronger final-coordinate prediction alone.

All real selected r2 measured support guards pass where memory
allows. Example whitened sum r2 minimum per-domain projected share
.323 MHEALTH/.286 WISDM, worst within-domain projected condition
1.608/1.628 respectively. Real nonoverlap was not induced in
this full-support sensor setting. Rank2 explicitly withholds
6 unknown B complement dimensions MHEALTH,4 WISDM; predicted z
is not observed B. No unsupported complement is filled.

### Serving/proof bytes and information budgets

Rank2 explicit shared latent: serving336 B MHEALTH/256 B WISDM;
retained numeric basis/maps/statistics640/512 B. Simple rank2
bridge serving640/480 B, retained768/576 B. However strongest
collapsed simple rank2 control serving320/240 B, same
retained original fit maps768/576 B, final-coordinate output
matches sequential to maximum observed5.11e-15, not bitwise.
Thus shared latent is not a serving-memory win versus
final-coordinate-only collapse. Shared latent exposes an explicit
common measured-space low-dimensional B coordinate with unknown
complement, potentially useful for later local B interactions.
This experiment tests only predictive route transfer, not advantage
from interacting with that latent state. Higher ranks often exceed
retained simple bridge budget despite fitting serving cap:
r3 retained888/712 B, r4 retained1136/912 B.
Context orientation consumes additional classifier/shift arrays
and often fails cap. Storage proof includes all original source
receipts separately, not quantified as process RSS.

Median observed AB+BC actual FIT chart-coordinate bytes24,576
MHEALTH/22,800 WISDM (same source inventory across primary arms).
No-label direct marginal controls may use fewer rows (A,C only).
For WISDM DEV selection, additional paired A/C validation median
70.5 rows,6,768 coordinate B; **different validation information**,
not direct FIT rows and not free. Independent final CAL separate.
MHEALTH fixed candidate evaluations do not pretend to have this
separate DEV budget.

## Controlled actual HKB current latent proof

Twelve authored fixture owners (three seeds×4D/8D×shared or
orthogonally nonoverlapping B supports), four independent
AB and four BC dependent group domains with exact explicit
paired actual source packets; A-C/triple FIT anchors rejected
before any read. Strict declared and actual source-pin group
disjointness, source current packet/frame exact receipts as
CSA45, independent CAL observed route data (not used to fit
rank). Shared fixture true numerical B covariance span rank2;
nonoverlap fixture B1 variables only axes0/1, B2 only2/3.
These are controlled generated-coordinate source current
proof fixtures, not additional real sensor witnesses.

127 outcome/refusal rows:
- Shared actual measured rank2:36/36 qualified rank2 predictions
  across pooled PCA/whitened sum/overlap-harmonic,2 rank1
  predictions also qualify fixed .03 CAL tolerance;17 other
  rank1 fits CAL-refused.
- All18 attempted rank3 on measured rank2 refused.
- All54 attempted rank1–3 on nonoverlapping B spans refused;
  no false shared coordinates generated from orthogonal supports.
- All38 current numerical predictions exact detached cold
  decision/prediction parity; rank2 median held max absolute
  error6.85e-5 in controlled linear fixtures. This does not
  imply real held sensor accuracy.
- All38 held target-only equal-value revisions leave exact
  predictions/current digest unchanged; all38 intermediate B
  source revisions invalidate old latent proof. Query reads
  only actual source A, not held B/C.
- Fit114/current115 source calls per proof/query as CSA45,
  rank2 median current174,316 receipt bytes; no read saving.
  Output binds named current predicted latent vector/rank,
  unknown B complement (2/6 for width4/8 rank2), numerical
  target prediction, exact source pins/roles/query frame and
  support/model digest. No full hidden B point.
- Current model exact refit and source receipt validation;
  malformed policy/budget, forged basis shape, direct/triple
  FIT injection, disjoint/poor variance support all refuse.
  No context-orientation model enabled by this current
  adapter; only explicit no-label fixed latent configuration.
  Selection/CAL rank of real benchmark remains research.

## Reproduction and tests

~~~sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_latent_bridge --mhealth PATH/MHEALTH.zip --wisdm-descriptors PATH/atlas-descriptors.json --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_latent_bridge --shards PATH/EXTERNAL_SHARDS
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_shared_latent_hkb
python -m unittest experiments.knowledge_core_unification.goa_orange.test_shared_latent_bridge -v
~~~

Compressed artifacts preserve source manifests, fixed FIT/DEV/HELD
prediction commitments, complete metrics and refusal/cost details.
Six focused tests cover exact common measured numeric span,
disjoint/near-zero variance refusal, model budget, source-only
orientation, collapsed baseline parity, actual current/cold
latent candidate and unknown complement proof, unrelated held
target vs intermediate revision, direct FIT injection/forged
basis, invalid thresholds. No graph/native/HKB write. Combined 282/282 tests passed.
