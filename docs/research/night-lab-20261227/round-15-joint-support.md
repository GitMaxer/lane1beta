# R15 — joint chord/global/column support certificate on native frozen reads

Base `4fb26f7c28603a8dcab3b4e4120e4d213ecb66be`. Offline diagnostic only,
actual tiny CPU native Flat owners seed19/23, same synthetic role/filler
family geometry as R13 (plain input arm). No official trainer, original
G3, runtime, native weights, GPU or installation. All declared constraints
are mathematical tests on frozen reads, not proof of useful language.

## Mathematical proposal

For target/foil rows (x_i,y_i,z_i), baseline decoder columns (w_j) and
required margin `m_i`, a feasible final change (d_j) must satisfy
`x_i · (d_y - d_z) >= b_i = m_i - baseline_margin_i`.
For any nonnegative simplex coefficients `lambda`, aggregate
`G_j = Σ_i lambda_i x_i (1[y_i=j] - 1[z_i=j])`.
Then `lambda · b <= h(G)` for the support of the declared update set.
The existing certificate uses global Frobenius radius R and final column
norm ceiling S separately. It is not unsound; it simply does not encode
an additional per-column final delta/chord radius `r_j`.

Here add three **necessary** upper supports with independent exact
real-arithmetic geometry; their minimum is still an upper bound on
the intersection:
1. Individual chord balls: `Σ_j r_j ||G_j||`.
2. Joint global and chord balls: maximize `Σ a_j t_j` with
   `a_j=||G_j||, 0<=t_j<=r_j, Σt_j²<=R²`.
   KKT water filling `t_j=min(r_j, alpha*a_j)`, choose alpha via
   remaining radius and unsaturated squared norm. This is the exact
   support of just these Euclidean delta constraints (not final sphere).
3. Per-column intersection of delta ball and final norm ball:
   `||d||<=r, ||w+d||<=S`. If one unconstrained supporting extremum
   is feasible in the other ball, its support is exact. Otherwise
   at both active boundaries, along `u=w/||w||`,
   `a=(S²-||w||²-r²)/(2||w||)`; orthogonal radius
   `sqrt(r²-a²)`. Support
   `(G·u)*a + ||G-(G·u)u|| * sqrt(r²-a²)`.
   Near numerical branch boundaries fall back to the independent upper
   support, not a guessed lower. Sum across columns, use as upper
   bound regardless of the global radius. Zero native source columns
   remain fixed; no new use of zero columns.

A positive guarded violation excludes only the **declared** frozen
feature/margin/cap set. Failure to find a witness is inconclusive.
A monotone inversion of the support upper bound gives a conservative
necessary global radius lower bound for that one simplex witness.
One source-dtype materialized feasible patch gives an upper bound,
not nonconvex global optimality. This is numerical FP64 with explicit
1e−9+1e−8 relative guard, not formal interval arithmetic. The independent
sphere-aware existing search provides its own convex relaxation bound;
we do not relabel a weak simplex lower as an optimality certificate.

## Actual data and complete-witness controls

Recapture 16 actual family-disjoint synthetic prompt pairs on each
tiny owner via native teacher-forced physical paths, each two positions,
all observed and exact same-owner state rollback. **128 genuine physical
ticks per owner**, 256 total. Train16 positions, all31 other vocabulary
columns compared: 496 content+true EOS constraints, gamma .02, no EOS
ban or restricted scoring. Native source 32×516 decoder, full native
read input; no new teacher model or training corpus. Dev16 positions
are held out entirely from all witness selection and proposals.

For each global R=.5/1/2, existing generic witness search (24 bounded
iterations) supplies one simplex vector. Reuse it for chord caps
.1/.25/.5 and inspect the original independent support versus new
upper bound. All actual 18 grid rows are inconclusive under this
particular witness, even though support upper shrinks. Example R2,
chord .1: seed19 independent1.863417→joint .297801 (weighted
deficit .042117), seed23 1.862516→.297609 (deficit .030889).
For these weak witnesses no improvement in necessary minimum radius
(.045204 and .033170 respectively); this is a negative result, not
evidence of feasibility or automatic new trainer. The narrower declared
cap set is not identical to the old broader optimization problem.

### Stronger explicit training singleton witness
Separate deterministic maximum-deficit training constraint singleton
(the best coefficient vector for a different support set is not
necessarily informative here). Keep all 10 actual controls at global
R2 and declared chord caps .025/.05/.1/.25/.5. Seed19 witness native
content target2 vs competitor6 at captured train row4 requires delta
margin .46381644. Seed23 witness true EOS31 vs competitor0 at row9
requires .40341519. Existing independent support4.467860/4.404581 is
inconclusive. New support for the same witness:

| chord cap per column | seed19 new upper | seed23 new upper | exclusion (both) |
|---|---:|---:|---|
| .025 | .100579 | .100507 | yes |
| .05 | .201158 | .201014 | yes |
| .1 | .402316 | .402028 | yes |
| .25 | 1.005574 | 1.004603 | inconclusive |
| .5 | 1.991190 | 1.985417 | inconclusive |

6/10 actual cap cases have a positive numerical gap, including the
smallest gap .00138707 (seed23 at .1), above the declared guard.
Because the per-column caps alone bound support, no larger global
radius can repair those specified singleton constraints while
retaining those caps. At .25/.5 the inverted necessary global
radius lower .16303993 (19) and .14190926 (23). This is a
**narrower declared update set**, not refutation of the old
certificate or an unconditional capacity limit. We did not attempt a constructive full-train search or
find a full-train feasible witness; no global infeasibility
claimed outside these caps. Evidence covers both content and EOS
obstructions separately. Actual selected source fields remain exact.

### Materialized feasible single-row witnesses, not language

Existing offline sphere-aware search on one actual train position and
**all 31** other vocabulary columns (margin .02, R2; verify new
column chord<=.5 independently). No weight ever installed. Both actual
seeded source-dtype candidates pass full frozen score comparison (NumPy
FP32, individual native-style Torch FP32 dot, FP64), final normalized
columns and per-column chord cap. Existing lower and actual upper:

| Seed | existing convex relaxation lower | actual Frobenius delta | max column delta | native-style FP32 full margin | dev top1 |
|---|---:|---:|---:|---:|---:|
|19|.14520705|.14531610|.12861094|.02000313|0/16|
|23|.02999902|.03004037|.02537743|.02000085|0/16|

New independent cap-aware simplex necessary lower for those same
single-row constraints .08236773 and0 respectively (not superior to
existing convex dual lower). The actual candidate upper exceeds the
valid lower as required. Existing numerical gap about.000109/.000041;
not formal global sphere optimality (nonconvex norm shell). The
candidate succeeds locally on one frozen training row yet **0/16
actual frozen heldout positions** in each owner, even before native
free prefix feedback and live chemistry. Do not equate exact-constraint
fit with useful language or promote optimizer-only scaling.

[Complete native and numerical evidence](round-15-joint-support-evidence.json).

## Reproduction and safeguards

8 dedicated tests on exact waterfill support, two-ball geometry checked
against independent dense angular boundary sweeps (sampled lower oracle
only), stronger combined support, known materialized feasible witness
(no false rejection), and a tight declared per-column chord
infeasible case where independent old supports are inconclusive.
Actual native probe independently checks all owner restores and exact
source hash, literal score parity from existing native capture helper.
No source weights serialized in a candidate file, only materialized
digest and selected scalar metrics. No installation, no new default.
Run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/tests python tools/probes/nightlab_round15_joint_support.py`.
Primary references: [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/),
[SOCP](https://m.web.stanford.edu/~boyd/papers/socp.html),
[conic certificates](https://web.stanford.edu/~boyd/papers/scs.html).
These justify convex relaxation/weak-duality discipline, not native
language feasibility. E4 I4 C2 R0=14 offline support diagnostic.
