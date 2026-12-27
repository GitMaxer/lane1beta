# Round 15 — local physical drift and robust materialized pair margin

Base `4fb26f7c28603a8dcab3b4e4120e4d213ecb66be`. CPU PyTorch 2.6.0+cpu. Offline diagnostic only; no training, production runtime changes, checkpoint release, G3/GPU or main changes. E5/I4/C2/R0 = 16.

## Scope and actual observations

Round13 showed active-zone Mesh redistribution can change final native source ownership even while raw winners, spike raster and ordered active route remain unchanged. We reuse the actual 3×128 tiny Flat fixture, 64 input features, 32 registered artificial token columns, seed19, C_m=2, FF=.05, six physical ticks/token. Native route is not forced. Real initial native free generation pins the prepared state, then its first two non-EOS content IDs generate separately committed prefix anchors via actual FO and SON calls. This is diagnostic prescribed history, not a forced output or proof of linguistic knowledge.

A fixed pair of actual registered columns (token 7, token 9) is declared before the response measurements. Two artificial contrast tasks use signed labels (+,+) and (+,−) across the two prefixes. The labels are mathematical controls, not independently validated semantic targets, and concern only the specified pair, not all-vocabulary correctness. Requirements m=.02 and .10, final full-projector delta Frobenius radii R=.05 and .25, each mutable final column norm cap c=1.000002 (FP32 unit normalization rounding allowance). Only the two declared columns may change.

For each prefix, two positive-support row-mass-preserving Mesh direction pairs at ±1/32 yield four calibration observations, and three fixed signed combinations provide independent reserved responses. The maximum measured L2 read drift per prefix is the declared local radius epsilon. It is not a confidence interval, an exchangeable-family envelope, or an upper bound on unseen future physical drift. The two larger signed combination perturbations are explicitly outside the calibration step scale. A reserved measurement may fall outside the empirical radius; report this rather than claim robustness.

Each trial uses the actual native `_language_token_distribution`, validates source-tagged Mesh delivery and the exact native score/read receipt, and restores the exact prefix anchor inside the evaluation transaction and the original organism outside it. No checkpoint reloading is substituted for rollback. Candidate materialization is only in the same disposable exact-prefix owner, and each true observed trajectory is replayed with that original-dtype projector.

## Mathematical separation of necessary ceiling and actual feasible witness

Let y,z be the two specified columns. Denote the signed native decoder input by u_i=s_i x_i, the original column difference by v_0=w_y−w_z, and the final difference by v. A true materialized projector satisfying ||Delta W||_F≤R and each final mutable column cap c implies:

- ||v−v_0||≤b=√2 R (Cauchy-Schwarz, both columns allowed to move).
- ||v||≤2c (triangle inequality).
- L=max(0,||v_0||−b)≤||v||≤U=min(2c,||v_0||+b).

For independent declared balls ||d_i||≤epsilon_i, the exact worst signed pair margin at center is u_i·v−epsilon_i||v||. For any nonnegative simplex weight lambda, the minimum over constraints is bounded above by mu·v−epsilon_bar||v||, where mu=sum(lambda_i u_i), epsilon_bar=sum(lambda_i epsilon_i). Three independent necessary support upper bounds are:

1. mu·v_0 + b||mu|| − epsilon_bar L.
2. 2c||mu|| − epsilon_bar L.
3. qU if q≥0, else qL; q=||mu||−epsilon_bar.

Take the minimum, then a small explicit FP64 guard. Any simplex witness is valid; the heuristic singleton/two-row search need not be optimal. This is a safe upper bound on the relaxation, not a certificate of attainable weights. A positive exclusion at one declared margin rules out only this stated pair, budget, caps, observations/ball assumption. It says nothing about alternative acceptable continuations, noncaptured features, nonlinear changes to upstream modules or the entire SNN.

Two separate ceilings are computed:
- **Finite observed set:** epsilon=0; all actual captured signed reads, including reserve, give an independently verifiable necessary upper bound for these observations.
- **Declared uncertainty ball:** centers and calibration-measured epsilon. This can rule out a stronger hypothetical robust task even where finite observed constraints remain feasible. It must not be interpreted as measured native infeasibility for unobserved adversaries.

The constructive side is a deterministic offline calibration-only search of signed center directions, native FP32 normalization of both selected columns, and explicit final Frobenius distance and norm checks *after* normalization. All other columns remain bit-identical. The resulting materialized candidate has an explicit finite-set minimum and analytical declared-ball lower bound; the actual native replay of every center, calibration and reserve trajectory independently measures native pair margin and confirms whether the read/physical trace stayed exact. A numerical witness guard includes the maximum measured raw native score-rounding discrepancy. A lower bound above m constitutes only a witness for the specified pair and captured/declared conditions, not release or whole-organism success.

## Measured result: explicit exclusion and actual feasible witness are different

**80 actual native decision windows / 480 measured physical ticks**, all eventful, restored exact original and prefix SHA. Separately prepared/free-prefix reference is not included in this count. Six held-out physical responses include two outside the declared local-ball radius: actual read L2 0.0272485/0.0271869 with 5/3 final-source destination changes, versus calibration radii 0.00616040/0.00627974. Four of six reserved responses are inside their respective observed calibration balls. The read difference between the two native prefix centers is **1.27745278** (over 200× either local radius): a local physical ball does not model an arbitrary new prefix.

Actual bounds and materialization:

| Signed contrast | Final radius cap R | Finite observed necessary upper | Declared-ball necessary upper | Materialized actual delta norm | Actual native minimum pair margin | Declared-ball lower |
|---|---:|---:|---:|---:|---:|---:|
| (+,+) | .05 | .15963961 | .15111793 | .03533783 | .11810619 | .10913771 |
| (+,+) | .25 | .71796744 | .71125723 | .17562721 | .49147838 | .48263147 |
| (+,−) | .05 | .08404369 | .07593631 | .01767506 | .03063906 | .02238317 |
| (+,−) | .25 | .26477530 | .25835471 | .17493806 | .13849877 | .13013317 |

All four materialized projector alternatives replay **16/16** original physical/source traces and native reads exactly (64/64 total). All frozen other column bytes exactly preserved; final unit column norms within the explicit cap and *materialized* final update within each radius. Maximum absolute native score rounding difference against FP64 pair-dot calculation 3.5672e−7. All replay rows include raw 32-column scores and actual top-1 for inspection, but no all-vocabulary success is claimed.

The opposing artificial contrast under R=.05 provides a particularly clear example: the finite necessary ceiling .08404369 and ball ceiling .07593631 are both strictly below the required .10; neither certificate relies on finding a feasible optimizer iterate. Nevertheless the actual materialized projector yields minimum pair margin .03063906 on all observed native traces and .02238317 on the declared local balls, sufficient for .02 under the numerical guard. Increasing the final allowed radius to .25 allows an independently checked materialized .13849877 physical minimum and .13013317 declared-ball lower, sufficient for .10. This distinguishes scope-dependent budget exclusion from a general claim of lack of representational capacity.

The geometry-only independently repeated actual trace acquisition produced all 16 read/source hashes and all four materialized payload hashes identically to the complete replay. The evidence JSON combines raw actual read vectors and selected materialized columns from that repeat with full native replay outcomes; supporting simplex weights therefore remain independently recomputable. No estimate of unobserved future drift or universal robustness is made.

## Reproduction

```sh
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/probes/nightlab_round15_physical_margin.py
PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_nightlab_15_physical_margin.py tests/test_wave36_response_secants.py
```

**7 targeted tests passed**, including 6 new tests (80 random normalized column-pair bound controls in one test), one unrelated pytest deprecation warning, 29.50 s. Unit tests check random actual normalized column pairs, finite versus robust ball distinctions, signed contradictions, analytical ball lower via explicit adversarial displacement, final normalization budgets, and actual native same-prefix materialization/rollback. The evidence record includes both original and restored anchor receipts, actual source switches, observed raw logits, declared radii and reserved drift, all numerical inequalities, materialized column/candidate digests and complete actual native replay results.
