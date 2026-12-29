# RFC-18 — Adaptive Semantic Operators & Recurrent Compositional Credit

Status: opt-in research on the relational-fiber sidecar. No modification
to native Cortex/Mesh, existing gene semantics, chemistry, trainer, speech
decoder or main. Local Python 3.12.16 / NumPy 2.3.5, single-thread BLAS.

## 1. From structural representations to transformations

RFC17 identifies shared scalar computations in existing semantic genes.
RFC18 pins a geometric coordinate frame and learns how an observed
action transforms that frame rather than copying all affected concept
coordinates into a new chart. The frame is either explicitly selected
pair coordinates or persistent RFC17 functional readouts. Its identity
includes role snapshot, schema, channels and optional source digest.
The source is verified at construction; readout definitions refer
to frozen signed source atoms and immutable output decoders, not new
genes. Shared atom evaluations are cached within the readout batch.
The canonical source checkpoint remains byte-identical.

For a row vector x in the pinned frame, learn an affine residual map:

    T_a(x) = x + (x @ B) @ D_a + b_a

Directions in B are normalized, content-addressed, immutable and reusable
across action/version boundaries. The full affine residual fit is the
matched dense control. Use distinct closed worlds: two FIT, two SELECT,
three CAL; equal world weighting in train-only ridge regression. Discover
candidate directions from train-only full residual SVD (canonical sign),
then also propose greedily selected previously certified directions.
Rank <= 4. Select lower-complexity candidates within 0.005 times the
selection null loss; the independent calibration compares against both
persistence and the train-mean constant, and the dense fit (within 0.02
times calibration null loss). New versions must improve the best old
version's loss by at least 10%. Reject unsafe gain, failed calibration
or no useful improvement; failed attempts do not register directions.
SVD is signal-weighted; the pilot column-pivot scheme was rejected for
excess rank and retained coefficients (see section 5).

Limits: 16 dimensions, 24 features, 48 pair coordinates, 128 rows per
world, 8192 paired rows total, 512 worlds, 32 fit attempts, 48 operators,
4 versions/action, 64 persistent directions, horizon 6. State box +/-8,
map gain <= 2.5, propagated risk proxy <= 0.5. The proxy uses calibration
RMS and operator gain; it is not a statistical confidence interval.
Out-of-range, nonfinite or excessive-risk forecasts abstain to persistence.

## 2. Recurrent composition and delayed credit

    x_0 = measured geometry
    x_{t+1} = T_{a_t,version_t}(x_t)
    L = mean((x_H - measured_terminal)^2)

Order is preserved; these maps need not commute. An explicit action
ID is observed, not inferred. Before an endpoint is supplied, use only
past contextual or global credit to rank versions, with latest version
as deterministic prior. The issued ticket freezes the path, selected
versions and same-action alternate paths; prefix evaluations are shared.
A grouped alternate substitutes *all* occurrences of a single action
with one other version, holding other actions fixed. Per-occurrence
identity ablations are diagnostics only. A single terminal observation
provides one grouped paired action comparison per world, not independent
credit for every recurrence. Signed error advantage is normalized and
decayed; the actual endpoint scores both candidates. Duplicate worlds,
source mismatch, invalid observations and invalid alternates cannot
generate extra credit. These are paired model counterfactuals, not causal
experiments on the environment.

A single ambiguous action group admits a second forecast. With the
two full recurrent terminal predictions p0,p1 in canonical version
order, learn an interpolation coefficient from prior endpoints:

    alpha* = clip(dot(y-p1,p0-p1)/||p0-p1||^2, 0, 1)
    p = alpha * p0 + (1-alpha) * p1

Here alpha weights the canonical FIRST endpoint p0, as in the actual
issue/observe code; this convention does not change arithmetic or evidence.

Apply decayed contextual/global evidence with shrinkage (decay 0.88);
ordinary signed version credit remains separately tracked (0.78).
The issued mixture is computed exclusively from prior observations.
Multiple ambiguous groups fall back to hard selection; no combinatorial
enumeration. This is a soft latent predictor, not an instruction to
execute an averaged action, and alpha is not a calibrated probability.

## 3. Persistence and provenance

Checkpoint: canonical envelope plus pinned source, immutable frame,
policy, chronological measured latent fit/path journal, event/world IDs,
geometry digests and receipts, and state digest. Restoration replays each
fit, selection, calibration, issue, endpoint and credit update; compares
every receipt and the final bytes. No live ticket may be checkpointed.
The source RFC17 bytes are preserved; the caller must pin frame/source
and expected digest. External observation authenticity is not proven:
the journal stores latent observations and geometry digests rather than
all raw anchors. Exact replay is same-environment; different BLAS/SVD
implementations can produce different IDs and fail closed.

## 4. Matched local audits

Reproduce:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/operator_audit.py --out rfc18-operators.json --checkpoint-dir rfc18-checkpoints

All policies see identical fit geometry, ordered actions, noisy cues and
endpoints, with no hidden regime or future endpoints during issue.
Controlled 8-dimensional Gram-anchor fixture, seeds 1913/1931/1933:
360 held-out paths (4--6 steps), 8640 observed row-events per policy,
5040 paired fit/select/calibration rows per policy including rejected
noise; 12 versions, six stored directions across three independent
memories. Four versions and two directions per seed, two versions per
seed reuse an existing direction, all three noise fits rejected.
Noncommutativity witnessed independently on each seed.

| Policy | Mean endpoint MSE | Correct hard primary / 360 |
|---|---:|---:|
| Persistence | 0.000366758843 | n/a |
| Latest version | 0.000605017029 | 175 |
| Global paired credit | 0.000537408896 | 200 |
| Contextual hard | 0.000329418850 | 266 |
| Dense contextual hard | 0.000329525287 | 266 |
| Factorized mixture | 0.000228123954 | 266 (hard primary) |
| Dense mixture | 0.000228115485 | 266 (hard primary) |

Factorized mixture: -62.29% vs latest, -30.75% vs contextual hard,
-37.80% vs persistence. Dense mixture is slightly more accurate
(~8.47e-9 absolute); factorization does not improve the dense optimum.
Each memory retains 80 coefficients including newly discovered
directions, versus 288 for dense (-72.22%). Execution multiplication
proxy, including base forecasts, all shadow forecasts and mixture:
2,841,216 versus 10,950,144 (-74.05%). This excludes fitting, geometry
measurement, additions, Python overhead; no speed, GPU or energy claim.
18 exact midstream replay restores across matched policies.

Phase breakdown (96 blocks, 168 mixed, 96 deceptive worlds): hard/mixture/
persistence MSE respectively 0.000178207/0.000158927/0.000379671,
0.000203530/0.000175002/0.000356682,
0.000700936/0.000390284/0.000371481. Deceptive regime mixture reduces
hard error by 44.32% but remains 5.06% worse than persistence.
Do not promote this rule as universally beneficial.

Actual learned RFC14->17 lineage: seeds 1951/1973, three persistent
readouts, six source genes and four shared atoms per source versus six
separate. Readback max absolute discrepancy 8.88e-16; source unchanged.
Shared atom row evaluations 256 vs 384 per 64 rows; contraction proxy
1792 (atom+decoder) vs 1536 materialized, so this is not a compute win.
Two independently selected well-conditioned 2-D evaluator planes in
four pair coordinates (attempts 2 and 1), two learned transforms, 72
held-out paths, 1728 row-events; pooled MSE 2.2279e-6 vs persistence
0.000361564, no factorization savings at dimension 2. Six exact
midstream restores. This tests persistent readout composition in a
controlled plane, not autonomous discovery in a heterogeneous corpus.
Three prior RFC17 final transfer checkpoints also migrated with original
bytes preserved; raw readback discrepancy <=2.85e-14.

Explicit lexical role-binding control: seeds 1979/1987, 72 held-out
2--4-step paths / 1728 row-events; zero overlapping content lexemes with
training, fixed hash identity word vectors, externally supplied slots
and observed one-step swaps. MSE 2.39074e-13, persistence 0.055414,
reverse-order 0.065150 (48 paths with changed order), misbinding
0.047744. This verifies unseen filler identities and ordered role
composition only; not parsing, language understanding or speech.

## 5. Development evidence and decision

Column-pivot pilot (seed 1889) admitted four directions and 112 retained
coefficients; intended compactness failed. Replaced with signal-weighted
SVD, same seed retest two directions / 80 coefficients, then evaluated
three fresh seeds above. A hard-context pilot also failed under deceptive
cues; added independent prior-only soft interpolation. Pilot/retest
results are excluded from final averages. Qualitative and quantitative
gates are regression floors pinned after the fresh-seed audit, not a
preregistered scientific experiment. Final repeat after source pin
validation was byte-identical. 329 unit/regression tests passed
(including 16 RFC18 tests); 17 saved checkpoint envelopes available.

Decision: keep as bounded, opt-in research. RFC19 should investigate
adaptive compositional semantic manifolds and evidence-calibrated
operator routing: more than one ambiguous action group without
exponential search; a learned persistence/abstention gate for cue
failure; heterogeneous supports and native role traces; adaptive choice
between materialized and shared source readouts based on measured cost.
Promote only on held-out native evidence, not the controlled fixture.
