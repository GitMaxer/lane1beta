# CSA19 — explicit additional intermediate witness span, conditional geometry

## Exact contract

Following CSA18 exact chain refusal, allow **actual supplied observed
coordinate rows** B in addition to *candidate* known intermediate R.
For downstream matrix W (including affine normalization conversion),
only coefficient combinations N satisfying
\((I-\Pi_{\mathrm{span}(R,B)})WN=0\) are exact in this conditional
linear model. Unknown orthogonal complement remains unknown. No
unobserved arbitrary linear measurement or placeholder fill. Selection
is bounded exhaustive over supplied disjoint coordinate/facet blocks
(max12), maximizes exact rank then minimizes observed scalar count/block
count under caller budget. No values used in selecting rows.

Actual observations can contradict candidate R. For measured residual
o relative to candidate origin, solve the explicitly observed equations
in R's orthogonal complement, refuse inconsistent redundant equations;
do not overwrite/average or return a whole intermediate point.
Observation-only control R=empty avoids any inferred known coordinate.
Hypothetical arbitrary scalar sensor count is rank((I−RᵀR)W);
these directions are not an HKB read API, never a factual receipt.

**Conditioning at identical exact rank/cost**: the minimum-row span
may be nearly singular and amplify the first-hop inferred coordinate
error. Let M=B(I−RᵀR), N exact downstream coefficients. Sensitivity to
inferred u is spectral norm of
\((R-RB^T(M^T)^+)WN\), and observed residual sensitivity is
\(\|(M^T)^+WN\|_2\). Minimize these only within same exact-rank/
same-scalar/same-block-cost ties; uses FIT geometry alone, never values.
Not a noise/radius assumption or probability claim.

## Actual WISDM audit

Same CSA18 participant-disjoint source shards, both rank configurations'
source predictions AND all subset plans committed before audit file
hash/open. 48 base/stable chain geometries,6,720 arm/context rows.
Partial coordinate values are actual withheld intermediate descriptors
accessed only after commitment; paired-coordinate blocks are controls,
not real HKB facets. Coarse paired participant/activity data, not
synchronous physical truth. No HKB/native execution calls.

Minimal scalar counts for full downstream exact conditional span:
- base rank2:10/12 measured coordinates in12/12 geometries (axis,
  pair and prefix same cost), hypothetical arbitrary measurement2.
- base rank4:8/12 in12/12, hypothetical4.
- stable rank2:10/12 all, hypothetical1–2.
- stable rank4:axis8/9/10, paired8/10 (extra discarded intermediate
  directions), hypothetical2–4.
- **Observation-only full span requires all12 coordinates in48/48**
  dense maps. No invented measurements. Observation-only rank4 can
  retain exact rank2 at10 paired measured coordinates and is then
  numerically identical to that projection of the full observed read.
  Base conditional rank4 at6 coordinates retains partial rank2, not
  whole target. Rank2 conditional at ≤8 yields rank0.

All conditioning changes retain **identical minimum coordinate
cost and exact rank**. Conditional downstream numeric RMS vs direct
full intermediate observation (not true target error):

|chain, minimum budget|lexicographic paired|conditioned paired|conditioned individual axes (scalar control)|
|---|---:|---:|---:|
|base rank2,10|3.868|.868|.302|
|base rank4,8|1.249|.743|.516|
|stable rank2,10|4.225|.891|.289|
|stable rank4,budget10|1.450|.992|.469|

For stable rank4 paired actual redundant observations, both selections
refuse1,418/3,404 conflicting rows;1,986 conditional rows remain.
Axis control often has finer observed coordinate granularity, not
assumed possible for a real HKB facet. Hypothetical operator-specific
measurement even with actual audit values has base rank2/rank4
conditional-vs-full error .487/.487 due inferred overlap error.
This is not a measured arbitrary projection service. Direct complete
intermediate observation fixes that source discrepancy exactly
(remaining target model error still present: base rank2/4 oracle
projected RMS1.350/1.165 on actual target descriptors).

The substantial conditioning improvement is genuine at equal budget
but conditional output remains inferior to actual complete intermediate
observation. No source fact/target truth claim, no inferred missing
coordinate. Shared exhaustive axis/pair frontier selection median
~1.68s per geometry including both modes/all budgets/all ties; separate
optimization needed before latency-sensitive use.

## Actual typed HKB supplied facet blocks

Controlled16 fixtures, eight/twelve coordinate charts, rank2/4,
two distinct HKB witness groups per actual packet. Explicit same
context, identity/anchor, predicate and roles, exact query/frame
pair and observed facet scope; read only caller packets, no search.
Foreign owner, wrong roles, extra/hidden facets, typed conflicting
values, stale source frames refused. Source-current bundle re-read
and exact frame association checked each use; no cold owner token
reuse or serialized runtime permission. Groups explicit, no repeated
rows as truth votes. All supplied current observations checked for
candidate contradiction, even if a cheaper arithmetic subset exists.

Minimum conditional coordinates d−rank in16/16 (4/6/8/10), arbitrary
hypothetical count rank2/4. True known-overlap positive control
conditional vs direct observed oracle max2.55e−15. Perturbed inferred
candidate: conditioned tie median error .097 vs lexicographic .192
(one lexicographic numerical conflict), sensitivity median4.50 vs9.52.
When all actual rows are supplied, inferred overlap perturbations
correctly conflict in16/16; do not hide redundant actual evidence.
64/64 source-only mutation/conflict/locality checks exact.

**HKB I/O negative:** selected actual facet subset2–5 packets vs
one full intermediate direct packet, median packet+frame4,383.5B
vs1,646B. If all rows already read, selecting a numeric subset saves
neither source reads nor source facts; all supplied packets rechecked.
No claim that coordinate count is HKB call count. Full direct read
preferable here. Operator-specific projection count is only theoretical
and has no actual HKB receipt/API.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_wisdm_observed_span  --shards /path/goa-chain-shards
OPENBLAS_NUM_THREADS=1 python -m  experiments.knowledge_core_unification.goa_orange.benchmark_observed_intermediate_hkb
```

Shard preparation in CSA18. Complete artifact rows, commitments,
frontiers, conditioning and actual HKB reads. Six tests cover minimal
exact subset, unknown rank, non-axis condition amplification,
actual facet read/full control, all-supplied conflict, scope and
forged-frame refusal, owner binding and revision locality. Research
only; no native authority, no central HKB/ranked edits.
