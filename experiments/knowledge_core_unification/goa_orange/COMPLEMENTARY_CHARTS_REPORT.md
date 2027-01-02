# CSA12 — actual disjoint-support complementary map fusion: negative

## Scientific contract

Complementary partial maps may be composed only as numerical constraints,
never as newly measured facts. This detached benchmark is independent
of native HKB authority and the branch's controlled fusion implementation.
It uses existing rank-limited ridge maps and a benchmark SVD row-space
diagnostic; no new runtime fusion API, graph search or decoder. Explicit
independent support groups are FIT+CAL participants, not devices or
windows. A shared participant, repeated chart, or shared fusion-CAL/HELD
group is refused before fusion. The query actor remains common input, not
another independent source vote.

Two chart equations in fixed common raw dimensionless descriptor
coordinates: \(Q_i y=Q_i\hat y_i(x)\). Stack Q and rhs, SVD, retain
singular axes ≥ .15 of largest singular value. The resulting covered
rank, unknown complement, consistency residual and projected numerical
error are kept separate. An explicit diagnostic all-dimension filled
candidate uses the same pooled FIT mean in unrepresented directions for
every partial control; this is **not** known geometry, not an observation,
nor a result eligible for execution. Rank zero is no claim.

HAPT real before/after gravity proxies: 29 participants, 12 repeated
splits, six known transition contexts; 6+6 disjoint chart FIT, 3+3 chart
CAL, separate 3 fusion CAL, 8 HELD participants. WISDM real independent
participant groups: 20 FIT partitioned10+10,15CAL partitioned5+5+5,
16HELD. Six splits, phone↔watch 12D fixed orientation-invariant
descriptors, 12 FIT activity contexts and separate six held contexts.
No shared learned scaling (would itself introduce support dependency).
WISDM measurements are not synchronous paired physical truth. Same
total FIT rows and total CAL observations for pooled controls. The latter
use the same final fusion-CAL groups and all auxiliary CAL groups.
Support and final CAL thresholds (.10/.20/.40 component RMS in raw
dimensionless descriptors) are fixed; no retries or held tuning.
Different projected ranks are not directly equivalent accuracy tasks;
we report covered energy and same all-dimensional fill diagnostics.

## HAPT

72 panels (= repeated splits of same 29 participants, not 72 independent
datasets), each eight HELD rows. Two independent rank-one maps reach
rank2 in47/72 and rank1 in25/72. Compared with pooled same-budget maps:

|model|mean projected RMS|covered target residual energy|diagnostic full-fill angle|numeric map bytes|CAL qualified at .4|
|---|---:|---:|---:|---:|---:|
|fusion|.323|83.8%|23.46°|144|25/72|
|pooled rank1|.193|67.7%|14.70°|72|38/72|
|pooled rank2|.168|91.1%|14.59°|120|54/72|
|pooled full ridge|.146|100%|14.58°|96|61/72|
|pooled mean|.154|100%|15.57°|24|63/72|

The full-model 100% column denotes numeric output width, not
verified knowledge. At .4 the fusion serves200 rows,189 projected and
197 diagnostic-filled within tolerance; pooled full serves488/475
correct, mean504/494. At .2 fusion serves16/9 projected, pooled full
176/166 and mean184/165. At .1 no arm qualifies. More support separation
does not compensate for loss of per-chart sample size; coordinate
directions often coincide or conflict.

## WISDM

All 24 global-known/held context panels and all arms refuse strict
independent CAL at .10/.20/.40; no qualified HELD result. The detached
diagnostic means (not qualified) still expose the mechanism's limitations.

|direction, context|fusion rank|fusion diagnostic fill RMS|pooled rank4|pooled full|
|---|---:|---:|---:|---:|
|phone→watch known|2 in4/6,3 in2/6|.226|.215|.215|
|watch→phone known|3 in6/6|.142|.135|.135|
|phone→watch held|2 in4/6,3 in2/6|.239|.233|.233|
|watch→phone held|3 in6/6|.181|.175|.176|

Two rank2 maps never create rank4 under the declared conditioning gate.
Their geometry is strongly redundant. Fusion covers 89.9–93.7% of
measured target residual energy, pooled rank4 93.3–96.3%; maps require
960 bytes before receipt/temporary matrices, pooled rank4 864 and
full1,248. Thus neither quality nor memory advantage over pooled rank4
is demonstrated; no native inference advantage asserted. The evidence
supports conservative G26-style fusion only when independent sources
are truly complementary and independently calibrated, not its use as
default replacement for a single pooled chart. Do not relax CAL merely
to produce a positive result.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_complementary_charts  --hapt /path/hapt.zip --descriptors /path/atlas-descriptors.json
```

496 arm rows in compressed result with exact source descriptor/archive
hashes, group/row counts, singular spectra, unknown rank, memory and
threshold qualifications. Benchmark only, never native HKB admission.
Five tests cover exact orthogonal constraints, unknown complement, near
duplicate axes, rank zero, independent chart/fusion group enforcement.
