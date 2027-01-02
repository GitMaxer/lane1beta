# GOA-Orange · CSA-06: explicit reduced-rank atlas overlap

**Status:** detached candidate geometry and arithmetic, no HKB source
admission, decoder, ZAP, native learning or full-answer claim. The actual
WISDM charts in CSA-05 repeatedly refused full-rank rigid maps. Instead of
inventing more global axes, test an explicitly limited shared subspace.
Unobserved directions remain **unknown**, never filled as observed facts.

## Model / exact algebra

Weighted FIT participant groups each have one total vote. With centered
`A=sqrt(w)*(X-mu_x)`, `B=sqrt(w)*(Y-mu_y)`, minimize
`||A M-B||² + lambda ||M||²` subject to rank(M)<=k.
Take thin SVD of A, retain numerically supported source singular
directions, use `G=AᵀA+lambda I` and its square-root whitening. Truncate
the SVD of the whitened cross-covariance in the objective's weighted
coordinates, not arbitrary Frobenius truncation of M. Factor
`M=P Q` with Q's k rows orthonormal, and affine origin
`t=mu_y-(mu_x P)Q`. Minimal-norm zero-regularization solution on supported
source rank; positive lambda does not invent source-nullspace data.

Explicit projection is `z=xP` in the k-dimensional target overlap,
along with its basis Q, affine origin and unknown target rank d-k.
A full approximate vector `zQ+t` is a **mean/affine-origin-filled
candidate**, not an observation of the complement. If a target is
actually measured, decompose `y-t = z_observed Q + unknown`; reconstruction
error squared separates exactly into supported-coordinate error plus
unknown-complement energy. Measured orthogonal complement is never
available from a query without target evidence.

Partial-isometry control: truncated `SVD(AᵀB)`, P and Q orthonormal;
preserve norms on supported input span only, no claim of unobserved
directions. Same factor-memory budget as reduced-rank ridge. Choose
lambda and rank on entire held FIT participant groups, not CAL or HELD;
for the compact option choose smallest rank within one group-level
standard error of minimum FIT loss (complexity heuristic, not confidence
guarantee). Fixed-rank controls present. Fit within finite group/row/width
budgets. Arrays are immutable, candidate `execution_permitted=False`.

## WISDM real device transfer A/B, exact CSA-05 splits

Same pinned WISDM descriptor digest, 51 participants, 899 matched coarse
participant/activity groups. Six repeated participant-disjoint splits,
12 known and 6 held activity contexts. No exact time synchronization
or independent source authority claim. Same invariant12 target and source
descriptors, group-weighted FIT rows, source/target FIT scaling, independent
per-activity CAL. All 648 earlier full mean/ridge/activity-shuffle control
panel held error arrays reproduce **exactly**.

Rank factors use actual 480 bytes at rank2 vs dense 1,248 (-61.5%),
672 bytes rank3 (-46.2%); both have same 384-byte normalizer interface
on this task. Including scaling: 864 or 1,056 bytes vs 1,632 dense.
Rank1 288, rank4 864, rank6 1,248. Full mean baseline cheaper still
(12 actual values only), but same interface for A/B.

| Source direction / context | Full ridge RMS / 1.5-CAL correct | Rank2 RMS / correct | Rank3 RMS / correct | Rank2 observed target residual energy **outside** overlap |
|---|---:|---:|---:|---:|
| Phone→watch known (1,131 held rows) | .74078 / 775 | .74404 / 807 | .73930 / 791 | 22% |
| Phone→watch novel (571) | .88645 / 330 | .89161 / 313 | .88384 / 329 | 31% |
| Watch→phone known (1,131) | .64323 / 876 | .64707 / 874 | .64425 / 872 | 23% |
| Watch→phone novel (571) | .81962 / 376 | .81559 / 361 | .81975 / 361 | 31% |

Rank3 complement energy still ~12/15% known and 17/23% novel. The nearly
unchanged full-vector approximation RMS is not evidence that these
directions have been recovered: their mean/affine-origin prior simply
adds little on average. Maximum verified squared-error decomposition
roundoff <=1.71e-13.

Full target mean 1.5-CAL qualified correct known 859/770, novel 361/330
(phone→watch/watch→phone respectively). Activity-preserving shuffled
rank2 geometry has RMS .75059/.64621 known, .89149/.81910 novel; novel
qualified correct 345/377 vs matched 313/361. No universal participant
correspondence advantage or semantic transfer. Low-rank affine compression
is promising only as a **bounded candidate map storage option**.
Pure partial isometry underperforms same-rank ridge; best-fit isometry
gives .809/.792 known and .919/.900 novel, low qualification.

FIT-only best-rank selected 3–6 phone→watch; 2–6 watch→phone. Compact
heuristic rank1–3/1–2. Its unconditional losses remain close, but novel
qualification declines (298/361 correct vs full 330/376). Do not choose a
rank from the desired HELD result. Fixed-rank2/3 are measured memory/quality
options; admission remains independent CAL. Family-training wall-clock
around 126 ms for phone split vs 32 ms full ridge (more FIT candidates,
same evidence budget). Local 12D arithmetic is slower with factors.
No energy claim.

## Independent real HAPT check

Reuse CSA-04 pinned HAPT, 29 participants and 174 unique real sensor
events, 12 repeated independent-within-split FIT/CAL/HELD partition
schemes, no gyro/during-motion inputs. Test rank-one (72 bytes) vs dense
ridge (96 bytes), same FIT-only lambda grid and participant-linked
endpoint atlas. Its actual unknown target rank is two. Complete mean-filled
candidate is scored as physical-angle estimate, not factual reconstruction.

| Context | Model | Mean angle | 30° CAL-qualified correct/served (720 total) |
|---|---|---:|---:|
| Known | Target mean | 15.135° | 439/450 |
| Known | Full ridge | 14.231° | 493/510 |
| Known | Rank1 ridge | 14.348° | 473/490 |
| Held transition, direct endpoint atlas | Target posture mean | 16.388° | 313/320 |
| Held transition, direct endpoint atlas | Full ridge | 15.969° | 377/390 |
| Held transition, direct endpoint atlas | Rank1 ridge | 15.987° | 376/390 |

The held-edge direct endpoint map retains virtually identical performance
at 25% map memory reduction. Known context coverage worsens by 20 correct.
Report conditional evidence; no blanket replacement of full rank.

## Arithmetic scaling, 64D / 256D / 512D

Separate **synthetic matrix kernel only**: fixed random factors P,Q,
orthonormal Q, prevalidated identical inputs and full-size outputs. Compare
dense fused matrix `X(PQ)+t` vs `(XP)Q+t`. All 33 cases (width 12/64/256/512,
rank 2/3 at 12 and 4/8/16 otherwise, batch 1/16/128) agree within
1.78e-15 max absolute FP64 error. Alternate kernel timing after warm-up,
single CPU thread, median of 100 or 160 repeats; excludes all HKB, model
fit, source validation, native execution and energy measurement.

| Width | Rank4 bytes / dense bytes (rank2 at 12) | Speedup range by rank/batch |
|---:|---:|---:|
| 12 | 480 / 1,248 | 0.67–0.84× (slower) |
| 64 | 4,608 / 33,280 | 0.79–2.50× (batch1 slower, batch128 1.49–2.50×) |
| 256 | 18,432 / 526,336 | 2.18–11.47× |
| 512 | 36,864 / 2,101,248 | 6.44–19.75× |

This provides a useful bounded memory/sparse-compute primitive for large
candidate maps **if** their rank can be independently justified. Measured
physical quality is 3D/12D only, not a 64/256/512D semantic or native claim.
No changes to living organism or 64D input interface.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_wisdm_reduced_rank --descriptors descriptors.json
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hapt_reduced_rank --hapt /path/to/pinned/hapt.zip
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_rank_map_scaling
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_reduced_rank_interspace -v
```

WISDM descriptor generation and archive pin are in CSA-05. Complete
compressed evidence + summaries with SHA; no source archive committed.
Tests verify dense weighted ridge parity at full rank, true rank2 exact
reconstruction with explicit unresolved complementary component,
read-only factors, rank-deficient source and partial-isometry support,
rank-zero unknown complement and group-only rank/regularization selection.
