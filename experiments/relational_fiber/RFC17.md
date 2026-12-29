# RFC-17 — Evidence-Guided Functional Modularization & Counterfactual Semantic Abstraction

Status: opt-in relational-fiber research. RFC16 compatibility preserved;
no change to main, native Cortex/Mesh, chemistry, speech decoder, or trainer.
Two independently switchable mechanisms in ModularGenome: execution
factorization and frozen-coordinate transfer. Tested using NumPy 2.3.5,
Python 3.12.16 locally and single-thread BLAS (CI pinned to Python 3.11).

## 1. Motivation: shared functions, not identical concepts

RFC15 learns immutable sparse vector-valued genes over geometric
coordinates and motifs. RFC16 recognizes exact proportional affine genes
and preserves original chart lineage in a hot/cold index. Yet two genes
can share only part of their computation without being proportional, and
an entirely new chart can reuse output directions even when no scalar
whole-gene mixture suffices.

Let x denote sparse quantized pair/motif features, and a gene be

    g_j(x) = (x_j - center_j) / scale_j @ weights_j .
    W_j = weights_j / scale_j[:, None]
    b_j = -center_j @ W_j .

Use the support union F of one or two resident genes, zero pad the
coefficients of each function, then concatenate their output columns:

    [W_1 | W_2] = M approximately B @ D
    [g_1 | g_2] approximately (x_F @ B) @ D + b .

B consists of normalized *existing* coefficient columns selected by
deterministic pivoted, twice-reorthogonalized Gram-Schmidt. It is not
a semantic ontology and does not use outcomes. The decoder D is obtained
by a bounded least squares solve on these existing coefficients. A
module can share a direction between nonproportional vector functions;
the original gene IDs, feature support, learned weights, gains, bias,
calibration, chart receipts and paths are never merged or replaced.
RFC16 exact affine candidates take priority over RFC17 approximate ones.

## 2. Evidence-guided execution quotient

- Restrict a module to one or two simultaneously resident genes, valid
  sparse feature support (12 motifs, 24 primitive pair coordinates),
  at most four scalar dimensions, and bounded magnitudes/conditioning.
  Never introduce extra geometry in issue. One module per world.
- Cost control: with p union features, d output columns per gene, m genes,
  and rank r, the accounted contraction multiplies for a row are
  sum(p_j*d) (raw) versus r*(p+m*d) (factorized). Reject unless
  factorized + raw/16 is strictly less than raw; the latter includes the
  recurring paired audit cost. Candidate choice ranks multiplication
  savings and prior certification, not future outcomes. This is a
  compute proxy, not a physical energy or wall-clock measurement.
- Treat original binary64 slopes and offsets and computed B,D as exact
  rational coefficients for residual calculation. On the bounded
  quantized feature box, sum absolute coefficient residuals times
  (1 + step/2 + 1e-12)^3 and offset conversion residual. Add generous
  binary64 forward-error allowances; reject extreme scales, condition
  number above 1e5 and per-gene error envelope above 2e-5. This is not a
  hardware-independent formal numerical proof. Chart gain amplification
  is checked against 5e-5 for all archived charts; later births may make
  an old certificate ineligible without deleting it.
- Initial 3 distinct closed worlds: evaluate raw and alternative on
  exactly the same geometry and actual future. Issue raw in all
  verification worlds; a receipt must satisfy both numerical error
  envelopes and per-touched-chart paired MSE increase <=
  0.002*max(raw_MSE, 1e-8) + 1e-10. No new or alternative outcome
  is selected retroactively.
- Once certified, only factorized contraction on ordinary uses. On
  every 16th use after the last audit, execute both and issue raw.
  Any failed numerical or paired future test permanently revokes the
  module ID. Nonfinite candidate also triggers an audit and raw fallback.
  Exact-affine and unfactored raw execution remain available.
- Bounded state: 64 attempted certificates, 128 derived plan-cache
  entries, two full residents as before. Three first successful
  verification witnesses store raw and alternative future losses,
  measured residuals and world IDs. Validate all those witnesses,
  distinct worlds, use/audit counters and source binding on restore.
  Audits use per-module use counts, not global clock alignment.

This execution path touches only full resident contributions. Prefix
probes and structural refits use the original gene functions for missing
keys. A reused resident prefix is the already issued resident forecast.
Near decision ties can change downstream arbitration; approximation is
bounded, not bit-identical to the raw policy. Same-environment replay of
the RFC17 checkpoint itself is exact.

## 3. Counterfactual semantic abstraction

The second mechanism is independent of execution compression. A frozen
atom is one normalized scalar output direction of a previous gene,
identified by its source content hash, output column and support. Within
an identical feature support, choose independent directions (max rank
four), then bound the total catalog to 64. Distinct scopes are kept apart.
No true semantic labels, role names beyond supplied anonymous bindings,
phase or decoder truth reach the learner.

    z_a(x) = x_{support(a)} @ frozen_vector_a
    prediction = z(x) @ independently_fit_decoder + intercept .

Unlike RFC15's one scalar per whole vector-valued gene, an atom can
contribute with separate coefficients to different output channels.
A fixed train-only ridge fit and validation pursuit select up to eight
atoms, enforcing the normal sparse chart support. The weights and bias
are materialized once into a canonical Gene with center=0, scale=1;
the transfer receipt pins the original atoms, source columns, decoder,
fit rows, measured selection and calibration, parent charts and
coefficients. Materialization does not shrink the existing gene archive.

Integrated into RFC15/16's previous-failure-authorized inherited
proposal, not a separate predictor which bypasses the organism:
1. Fit whole-gene RFC15 recombination, matched free-coordinate refit
   and frozen-atom transfer on the same fit worlds (two).
2. On two distinct selection worlds, propose abstraction only if its
   selection MSE improves on whole-gene prediction by 0.005*selection
   null, and is within 0.03*selection null of the free-coordinate refit.
   Depth selection penalizes fitted decoder parameters.
3. Independently validate the proposed candidate on three calibration
   worlds using the existing RFC15 all-world skill, best archived chart,
   null, capacity, and matched free-coordinate threshold. No retry
   with another predictor using the same calibration labels. Rejected
   compact transfer is followed by the normal dense probe on NEW worlds.
4. Accepted transfer is a canonical chart of kind "flat" (materialized
   frozen-atom decoder, not a free-coordinate training fit), distinguished
   by the abstraction receipt; older consumers can restore the standard
   gene and chart. The outer RFC17 restore independently reconstructs
   original pre-birth atom catalog and validates exact materialized gene
   content, ancestry, coefficient count and recorded selection gates.

The non-transfer RFC15/16 default hook returns the original candidate
and does not change checkpoint format, selection, or calculations.
RFC17 migration from a quiescent RFC16 checkpoint retains byte-identical
nested RFC16 state including exact-affine evidence and resident history.
The new content addresses of numerical module plans use the fixed
NumPy/BLAS environment: a different numerical backend may reject a
recomputed ID rather than silently accepting a different certificate.
No claim of cross-platform portable bit-exact decomposition.

## 4. Tests and independent controlled experiments

Commands:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/relational_fiber/modularity_audit.py --out rfc17-modularity.json --checkpoint-dir rfc17-checkpoints

All 313 local relational-fiber tests passed (12 new RFC17 tests).
Pilot 1709/1711 separate from final aggregate. Final execution seeds
1753/1759; independent transfer seeds 1721/1733/1741. A previously run
pre-witness version is retained as development evidence only; final
version stores and validates paired witnesses. The risk-unit fixture
was strengthened from perturbation 3e-6 to 8e-6 after measuring that the
weaker perturbation did not actually violate the declared loss gate.

### A. Shared subspace execution, controlled low-rank fixture

Two nonproportional vector-valued genes, 8 features and 3 outputs each,
share a rank-2 latent basis with a nonzero 1e-8 perturbation. Compare
same geometry, exact same two resident IDs, issued ID and replay;
full-rank negative controls refuse shared execution.

| Metric | Baseline raw | RFC17 |
| --- | ---: | ---: |
| Rows of geometric observations per arm | 6144 | 6144 |
| Closed worlds | 96 | 96 |
| Accounted group contraction multiplies | 294912 | 202752 |
| Raw audit multiples (included above) | 0 | 30720 |
| Factorized contraction multiplies | 0 | 172032 |
| Module-only execution worlds | 0 | 86 |
| Paired audit worlds | 0 | 10 |
| Maximum absolute forecast difference | reference | 8.1363e-9 |

31.25% fewer counted multiplications **including the initial and recurring
paired audits**. Each module-only row: 48 -> 28 multiplies (-41.67%),
but adds the factorization/decoder, proof overhead, and extra array
work; not a measured runtime speedup. Maximum recorded gene envelope
1.7151e-8; prediction differences below 8.14e-9. All 24 midstream
restorations exact. First and recurring audits issue raw. Gate failure
tests explicitly perturb the derived runtime offset and separately
construct a future where an allowed numerical error fails paired risk,
showing raw issuance and revocation. Full rank and excessive gain
amplification are rejected.

### B. Matched few-shot transfer, source learned by actual RFC14

Each trial learns three original RFC14 charts from realized noisy Gram
relations, migrates them through RFC15 and RFC16, then tests four new
output transformations of the learned geometric laws. The evaluator
constructs new laws with independent two-channel linear transforms; the
learner receives only anchor geometry and outcomes. These laws are
deliberately in the frozen column-span family, not representative of
arbitrary natural language. The 12 trials use 24 fit rows, 24 selection
rows, 36 calibration rows and 60 strictly held-out rows each. Whole-gene,
free-coordinate and abstraction models see identical data/geometry.

| Predictor | Mean MSE on 720 held-out rows | Fitted coefficients per candidate |
| --- | ---: | ---: |
| Frozen whole-gene gains | 2.927773 | varies |
| Free-coordinate ridge pursuit | 0.01163144 | 10 |
| Frozen scalar-atom decoder | 0.01008935 | 6 |

12/12 transfer candidates chosen on independent selection and certified
on calibration; 40% fewer fitted coefficients than free refit, 13.26%
lower held-out MSE in this constrained family. For the ordinary scalar
mixture D, old recombination remains preferred (3/3 selection rejects
new abstraction). For pure noise and genuinely new geometry G, 0/6
abstractions are certified. The compact path cannot create new primitive
support; normal dense mutation is needed. All phases and negative
outcomes retained; held-out rows do not influence candidate selection.

### C. Online transfer and return, 432 worlds / 34560 events per arm

Same sequence of actual observations for each variant, not matched
probe work (because each learns and fails differently). RFC16 standard
and RFC17 both permit fallback dense mutation. The inherited-flat
control DOES NOT permit dense mutation, so its lower full schedule
work and its failure on G are not apples-to-apples on unknown geometry.
The separate paired few-shot test above controls the measured geometry.

| Model | Issued MSE | Coverage | Pair products | Probe rows | Accepted births |
| --- | ---: | ---: | ---: | ---: | ---: |
| RFC16 | 1.859724 | 168/432 | 809100 | 10956 | 15 |
| Inherited flat | 1.405280 | 216/432 | 254112 | 2700 | 12 |
| RFC17 | 1.277431 | 255/432 | 490188 | 5508 | 15 |

| Regime (worlds) | RFC16 MSE | Inherited flat MSE | RFC17 MSE |
| --- | ---: | ---: | ---: |
| New output transformations (216) | 2.579993 | 1.439913 | 1.440946 |
| Return (90) | 1.016054 | 0.838830 | 0.953001 |
| Noise (54) | 1.830903 | 1.830692 | 1.833833 |
| Unknown geometry (72) | 0.775123 | 1.690386 | 0.775123 |

Overall online MSE fell 31.31% versus RFC16; pair products fell 39.41%
and probe rows fell 49.73%. This is caused by earlier accepted inherited
transfer and fewer expensive dense probes, not reduced native energy.
RFC17 learns four independent abstractions per seed at world index 7
(eight observations) with six fitted parameters each; plus one dense
geometry birth, no births on noise, source roots untouched. All three
variants archive counts 8/7/8 (RFC16/flat/RFC17); gene counts 9/7/9.
72 exact midstream checkpoint continuations including 24 with nonempty
structural evidence. No low-rank execution module is economical for the
actual learned two-output genes in these transfer runs; the online gains
are from *learning/transfer*, not the controlled factorization speed
proxy. Return quality and transfer-phase issued MSE remain slightly
worse than the inherited-flat control; no universal dominance claim.

### D. Previous RFC16 checkpoint migration

Five actual final RFC16 checkpoints from policy 1531/1543/1553 and
capacity 1597/1601: migration preserved nested RFC16 bytes and exact
RFC17 roundtrip. Seven charts/five genes -> nine source atoms in each
policy archive; 21 charts/three genes -> six source atoms in each
capacity archive. No native/GPU/trainer or observed language claims.

## 5. Next stage

RFC-18 — Adaptive Semantic Operators & Recurrent Compositional Credit:
retain independently calibrated sparse decoders as first-class
content-addressed modules instead of materializing a new gene each time;
discover subspace overlap across heterogeneous coordinate supports,
learn when to factor by measured marginal work, improve return
selection, add causal observational language windows and role
permutation controls. Compare against matched free-coordinate refits
and existing native traces before proposing main integration. Current
research does not establish speech generation, model independence,
end-to-end acceleration, or physical energy reduction.
