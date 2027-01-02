# CSA32 — source-qualified unit-complex cross-chart orientation

Research component only; no native, graph, HKB state or decoder change.

## Contract and geometric mechanism

For an explicitly paired observed source/target phase plane, fit weighted
cross-resultant `c_ij = sum_a w_a conj(x_ai) y_aj`, where each independent
source group receives equal total weight. For a fixed assignment
`pi(j)`, the optimum unit rotor minimizes weighted chordal square loss:
`r_j = c_pi(j),j / |c_pi(j),j|`. Globally optimum one-to-one assignment for
that objective maximizes `sum_j |c_pi(j),j|` by exact Hungarian matching.
Zero/unresolved resultant refuses rather than selecting arbitrary orientation.
No target coordinate is filled merely by knowing the source geometry.

Permutation plus unit phase multiplication is an exact isometry of complex
planes, preserving norms and all complex inner products. Exact mathematical
transport does **not** certify the unobserved target chart. For fixed
assignment, a change to one target plane modifies only that rotor; changing
the assignment can couple all planes, so no general permutation locality
claim. Complex-linear control permits a fitted scalar of arbitrary magnitude
per plane at identical 16-byte/plane budget; complex-affine permits intercept
at 32 bytes/plane. Full orthogonal and ridge controls both have fitted
centering/offsets. Unit projection controls refuse undefined phase.

## Locked real-source evaluation

Reuses published MHEALTH (UCI DOI 10.24432/C5TW22; archive SHA
`16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0`)
and PAMAP2 (UCI DOI 10.24432/C5NW2H; SHA
`6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4`).
Extraction details and creator attribution: previous MULTICHART_ACQUISITION
and CYCLE_SYNC reports. Three actual synchronized accelerometer source views,
same actor/window/label explicit inventory, not independent truth witnesses.
Six fresh seeds per dataset, three source views and two target views, 36
source cases/72 directed chart pairs. 5/2/3 (MHEALTH), 4/2/2 (PAMAP2)
disjoint FIT/CAL/HELD actors; FIT excludes four or three entire activity
contexts. Each chart is turned into an induced FPE-style complex representation
using its FIT-only per-feature normalization and fixed random frequencies
(32/128 planes, 64/256 real dimensions, Gaussian bandwidth .5/sqrt(input D)).
Regimes: same frequencies, independent frequencies, and the same frequencies
with a known artificially permuted/rotated target frame. The latter is a
controlled nuisance, not a discovered physical orientation. The actual
source and target views remain different physical sensors. No claim these are
HKB facts or native Lane 1 encodings.

FIT-only full ridge regularizer selected by held FIT actor, with outer FIT
phase encoding fixed; CAL gates all arms once at 5% improvement over strong
off-unit fitted mean (not a calibrated probabilistic statement). Source
predictions committed before accessing HELD target audit file. No HELD
selection. Source and target files separately hash-pinned; exact paired
window IDs checked. 11,232 arm/context summary rows; 7,488 observed HELD
source→target row instances across two datasets/directed panels (reused by
all arms/regimes; no independent-sample inflation).

### Held entire omitted activity, average panel complex chordal RMS

| Dataset/regime/planes | Identity | Rotor | Permuted rotor | complex affine | strongest ridge (unit or raw) |
|---|---:|---:|---:|---:|---:|
| MHEALTH shared 32 | .505 | .506 | .539 | .454 | .466 |
| MHEALTH shared 128 | .505 | .505 | .537 | .460 | .458 |
| MHEALTH independent 32 | .757 | .757 | .589 | .517 | .455 |
| MHEALTH independent 128 | .757 | .756 | .551 | .525 | .449 |
| MHEALTH oriented 32 | 1.403 | .753 | .539 | .520 | .466 |
| MHEALTH oriented 128 | 1.415 | .754 | .537 | .531 | .458 |
| PAMAP2 shared 32 | .423 | .423 | .433 | .368 | .337 |
| PAMAP2 shared 128 | .425 | .426 | .440 | .368 | .349 |
| PAMAP2 independent 32 | .640 | .629 | .476 | .414 | .346 |
| PAMAP2 independent 128 | .642 | .628 | .453 | .411 | .349 |
| PAMAP2 oriented 32 | 1.419 | .635 | .433 | .409 | .337 |
| PAMAP2 oriented 128 | 1.417 | .622 | .440 | .410 | .349 |

Same-budget complex-linear improves shared phase chordal error (.491/.490
vs .506/.505 MHEALTH, .410/.412 vs .423/.426 PAMAP2). In independent
charts it remains weak; permuting planes recovers some predictive geometry
but still trails larger intercept/dense controls. Permuted rotor CAL passes
19/36→29/36 independent MHEALTH 32→128 and 13/36→19/36 PAMAP2;
diagonal rotor passes 0/36 independent and 0/36 artificially oriented.
Shared affine CAL 36/36 each width/data. Phase rotations are useful
**under explicit unit-orientation constraints only**; no default promotion
for general physical source alignment.

At 128 planes map inference parameters 2,048B diagonal, 2,560B with
permutation, 4,096B affine complex, 526,336B full ridge, 528,384B centered
orthogonal. Source-dependent FPE encoding matrices, offsets and statistics
charged separately 17,664B (32 planes 4,608B). Diagnostic fit-resultant
vector costs another 8B/plane (not charged as inference parameters).
Median combined CAL+HELD batched application ~.515 ms diagonal, .406 ms
permutation, .096 ms affine, 1.017 ms full ridge at128; Python input checks
included for exact rotor; timings not device/HKB latency. At32 the checked
rotor not faster than dense. Fitted phase output loses amplitude; full
coordinate prediction is not encoded by the unit rotor.

## Actual strict typed HKB controlled fixture

Two explicitly supplied source chart inventories with equal scoped entity,
role, time, exact query/frame/source manifests. FIT 10 distinct source
groups and independent CAL4; both actual witness grouping and caller grouping
must be disjoint across FIT/CAL. No missing target support or query read;
pair normalization requires nonzero actual coordinate. HKB unit encoding is
declared projection of observed two-coordinate facets, intentionally no
amplitude inference. Re-read all exact support and refit the model each
use; no persisted factual permission. Target-HELD source outside map scope
does not invalidate map; equal-value revision of FIT source does. Wrong
identity/role/target query, extra support scope, forged model refuse.
Owner must serialize writes for complete current read, no new concurrency
claim. Native role/pin authority not copied.

Twelve independent controlled owners, 48 HELD queries with known exact
induced four-plane permutation/rotation; all max complex error <1.4e-15.
Equal-role exact full real affine map max error <1e-13, both correct under
controlled true structure. Phase inference 64–80B (+32B fit resultants)
vs 576B dense affine; actual 29 reads and 45,884 average receipt bytes
for **both**. Strict requalification ~26.64ms vs extract/full affine
~9.14ms; full comparator does not include old proof equality check,
so this is not evidence that phase optimization accelerates HKB.
Actual HKB fixture authors only measured test inputs, not production facts.
No map candidate is executable authority.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_phase_alignment \
 --mhealth /path/mhealth.zip --pamap-descriptors /path/goa-sync-descriptors.json \
 --shards /path/fresh-csa32-shards > csa32.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_phase_alignment_hkb > csa32h.json
```

Compressed complete summaries (not raw datasets), split manifests and
prediction commitments shipped alongside this report.
