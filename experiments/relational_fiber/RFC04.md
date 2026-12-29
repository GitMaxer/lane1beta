# RFC-04 — Noncommutative Relational Geometry

**Status:** isolated research prototype; synthetic CPU evidence, not native
wiring, causal evidence or training acceptance.

## Geometry

RFC-01 stores immutable identity anchors and event receipts. RFC-02 learns
a role fibre, and RFC-03 fits context-dependent SPD metrics. RFC-04 adds
directional operators acting on transient activity and compositions in
which order matters. Row vectors are used throughout.

For a context metric M = I + U diag(delta) U^T, use the principal root S =
M^(1/2), computed within the joint span of nonzero chart factors. The canonical
state of local x is x S. Frame transport from a to b maps x to x S_a S_b^(-1);
it preserves the source/target Mahalanobis norm and telescopes along pure
frame chains. Shared coordinate lineage is a caller contract, not discovered
gauge alignment. This is a flat coordinate transport, not learned curvature
or mathematical holonomy.

For each provided directed relation label r, learn T_r(x) = x +
(x U_r)(B_r - I) U_r^T. U_r has orthonormal columns; B_r is orthogonal
(isometry) or has singular values at most one (dissipative). The orthogonal
complement is unchanged. No translation, expansive map, affine bias, or
arbitrary nonlinear transition is represented in this RFC. Even if a map
is mathematically invertible, its inverse is not an observed inverse relation.

A path applies T_A then T_B, not their average, sum, or unordered set.
The commutator is measured on the union of active spans. For a repeatedly
used path compile the ordered product on this span and reject over-rank
compilation. The compiled result is associated with its bank snapshot and exact
ordered labels; it is not permission to traverse a graph. For RFC-02
factorized activity, applying separate anchor and role operators equals
their tensor-product action, without materializing the tensor. This algebraic
helper has a unit test with an RFC-02 role representation but does not learn
linguistic roles or their transitions in the audit.

## Learning and evidence

- Fit on observed paired one-step states with explicit relation IDs, unique
  event IDs and known source/target frame. Use displacement covariance for
  candidate low-rank spans, Procrustes for norm-preserving cores and
  ridge/singular-value clipping for dissipative ones.
- Independent calibration is partitioned into rank/family selection and
  empirical residual-radius estimation. Prefer smaller rank / isometry
  within a fixed loss tolerance. Require improvement over identity AND
  constant target-mean predictors.
- Append-only birth requires new independent evidence and respects rank/
  relation budgets. Existing operators and snapshot remain immutable.
  Refinement/rollback of operators, as distinct from birth, is future work.
- Route propagation is bounded by step count, numeric MAC budget and
  uncertainty. Conditional radius recursion is E' = L_r E + e_r (starting
  state assumed exact). e_r is a 99th-percentile held-out one-step residual
  multiplied by 1.05. It is an empirical heuristic, **not** a guaranteed
  long-horizon confidence interval.
- A fresh, caller-attested independent interior observation can reset the
  radius to its measurement uncertainty only if innovation is consistent.
  No final-step observation, repeat observation ID within a route, or
  training/calibration event replay is allowed. No self-generated nearest
  anchor is used to reset confidence. This API cannot prove the observation
  source is honest or independent.
- Endpoint ranking evaluates provided known anchors in a compatible frame.
  Requires distance <= radius + slack and competing-candidate gap greater
  than twice that value (slack .005 in this audit). Unknown context, ties,
  absent support, budget and contradictory measurements abstain.
- Bounded word search detects approximate operator identities, not actual
  graph reachability or permission to replace words. All outputs are
  geometric candidates, not asserted edges, identities, or causal claims.

## Evidence protocol

Five seeds (17, 41, 97, 121, 171); dimension 24. Random active subspaces
contain two noncommuting quarter-turn generators and one dissipative map
with singular values 0, .4, 1 on that subspace. 600 training and 260
calibration labeled pairs per relation (independent noisy states; no test
paths fit). Hidden generators and exact 24-element rotation group only
generate/evaluate synthetic data. Each seed has 24 newly generated worlds,
24 anchors/world, different IDs, 16 random paths per world per length
1, 2, 4, 8, 16, 32. Baselines fit the identical observations:
additive translation, commuting diagonal maps, full unconstrained dense LS.
Retrieval scans the same candidate set. Starting and candidate anchors are
clean synthetic states, and no unknown world topology or lexical grounding
is inferred. Tests are deliberately compatible with the hypothesis class.

For context transfer, independently fit RFC-03 charts from preferences,
then learn relations only from endpoint cues 0 and 1 across four frame
pairs. Evaluate intermediate cues .25, .5, .75 using local states generated
from hidden true metric roots, not learned ones. Compare the same low-rank
model without frames and dense LS without frames.

### Local results

77 unit tests (22 new) and all four audit programs passed, CPU NumPy 2.3.5.

| Length | RFC-04 raw top-1 | Strict correct | Strict abstain | Strict wrong |
|---:|---:|---:|---:|---:|
| 1 | 1920/1920 | 1904 | 16 | 0 |
| 2 | 1920/1920 | 1882 | 38 | 0 |
| 4 | 1920/1920 | 1824 | 96 | 0 |
| 8 | 1920/1920 | 1369 | 551 | 0 |
| 16 | 1920/1920 | 131 | 1789 | 0 |
| 32 | 1920/1920 | 0 | 1920 | 0 |

Aggregate unguarded candidate top-1: RFC-04 11520/11520; dense LS 11520/11520;
translation 596/11520; diagonal 576/11520. Strong dense matches accuracy.
All 2880 swapped-order pairs resolve both distinct endpoints correctly
(raw); a commuting model cannot resolve both correctly for such pairs.
Guarded open-loop coverage degrades substantially despite raw accuracy.
For 32-step paths, fresh noisy independent simulated measurements after
steps 4, 8, ..., 28 (13440 observations, no final-state observation) give
1824/1920 correct, 96 abstentions, 0 wrong. All five inconsistent
checkpoint cases reject. Measurement availability/cost is not free.

All 15 operators select rank 2; reversible modes for A/B, dissipative for D.
44/44 approximate-identity word candidates within the bounded search
are true operator identities in this hidden family (not completeness, nor
graph-cycle proof). All random-null births and unobserved inverse queries
reject; previous bank models and anchor bytes remain unchanged.

1024-step isometric stress: maximum norm drift 5.60e-14 (precision test
only, not endpoint accuracy at that length). Dense LS norm drift on the
same five stress routes ranges about .61–1.15. Dissipative repeated
application is nonexpansive. For a 64-step repeated path, the joint rank
is 4: 6400 sequential MACs vs 208 fused MACs; maximal equivalence error
8.48e-15. This excludes one-time compilation, candidate search and frame
transport, and is not a measured runtime speedup. Operator coefficient
payload across five banks is 6240 bytes vs 69120 dense (11.08x), excluding
metadata, frames, training, Python containers and caches.

Mean squared L2 state error on 500 held-out intermediate-context paths
per length (lower is better):

| Length | Learned frame | Low-rank raw | Dense raw |
|---:|---:|---:|---:|
| 1 | .01031 | .01725 | .01798 |
| 4 | .02327 | .05151 | .06021 |
| 8 | .04787 | .09728 | .11521 |
| 16 | .10133 | .16816 | .19576 |

Frame transport preserves norm and fused application agrees with
per-hop frame conversion within floating-point tolerance.

## Limits and next gate

No claim of native speech, signal-propagation speed, language accuracy,
GPU throughput, memory reduction against native sparse mesh, learned
causality or general-purpose planning. Operator labels, frame cues and
initial anchors are provided. Numerical tests are not evidence of arbitrary
graph validity; the family is small and deliberately learnable. General
discovery of unknown operators, online bounded updates, nonlinear/expansive
dynamics, noisy starting anchors, context-dependent operator learning,
curved gauge transport, out-of-family testing, real checkpoint attestation,
and state-dependent reachability need separate evaluation.
Next: recurrent geometric path integration and evidence-gated planning,
with bounded branching, active observation, independent reachability
validation, native paired evidence and rollback before promotion.
