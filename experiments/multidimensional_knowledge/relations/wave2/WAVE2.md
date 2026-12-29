# Track C2 — self-inferred sensory factor chart and uncertain directional composition

This wave removes supplied latent coordinate supervision from C1. The synthetic environment still has a known factor product (only the environment/evaluator sees it). The learner receives the same raw independent noisy 16D sensory observations for each stable identity (8 repeats) and the same observed cue/start/end transitions including explicit observed closed-domain outcomes. No true factor slots/count/values, target answer or grammatical role IDs are passed at inference. Grounded identity/alias cue inventory remains supplied by observed training.

## Independent sensory chart

First candidate takes empirical pairwise distance gap and exact two-factor product graph certificate via maximal cliques and bipartite intersections. A discovered chart is accepted only if independent alternating repeat halves and full means infer identical stable coordinate assignments. Initial result at σ=.02: 3/3 true product charts; at σ=.12 and above, none. Initial evidence (including an underconstrained fixture mistakenly containing one observed sample) retained under `initial-global-gap/`; corrected explicit heldout-only uncertainty panel in `evidence-wave2-global-corrected.json`.

C2b separate local-rank candidate uses factor-pair-derived candidate neighborhood degrees from observed identity count alone, min local radius ratio1.02 and symmetric nearest-neighbor graph, exact product graph certificate and same independent half-repeat admission. This structural alternative avoids demanding a single global distance threshold. Original three seeds101/107/113 are exploratory; fresh fixed127/131/137 are independent validation. No relation-label/heldout outcomes select chart or degree. On both groups:

| Geometry/noise | Global-gap charts | Local-rank charts | Posthoc exact true pair geometry |
|---|---:|---:|---:|
| Product σ=.02 | 6/6 | 6/6 | all chart-admitted 120/120 per run |
| Product σ=.12 | 0/6 | 6/6 | all admitted 120/120 per run |
| Product σ=.30,.60,1.0 | 0/18 | 0/18 | unavailable |
| Interaction/random geometry σ=.02 | 0/12 | 0/12 | unavailable |

This confirms improved admission under moderate noise within the favorable product hypothesis, not robust arbitrary factor discovery. At each identity only the repeated sensory vector and raw stable ID are supplied to chart learner. Factors/coordinate sizes inferred from maximal clique intersections; the latent true factor values aren't used. The chart remains global and requires all registered identity combinations, repeated observations and a clean product metric. Irregular arrangements/strong noise abstain.

## Learned directional relation hypotheses

On the admitted chart, learn all observed-data-consistent partial univariate coordinate and domain hypotheses; no arbitrary selection among ambiguous candidates. For input X, every retained hypothesis must agree on domain and each output slot. Partial tables preserve unknown values. Explicit closed-domain differs from generic unknown. Contradictory actual same-source outcomes mark the entire cue unavailable. Multi-step chains use raw cue occurrence order, registered stable identity at each composed endpoint, return no categorical answer if any step unavailable but retain known prefix. No arbitrary nonlinear interaction or stochastic model in this bounded design.

Matched controls: exact graph chaining from same observed edges, and dense fixed-ridge sensory mapping from same actual sensor means and observed positive transitions, trained domain ridge with .45/.55 confidence band, nearest stable identity snapped each step. No latent coords to dense comparator. All use identical learned raw lexical cue parser. At fresh validation seeds127/131/137 and σ=.12:

| Panel | Learned local-rank chart | Dense ridge | Exact graph |
|---|---:|---:|---:|
| Unseen bijective transitions |63/63|63/63|0/63|
| Ordered noncommutative chain |96/96|96/96|27/96|
| Inverse round-trip |48/48|48/48|12/48|
| Nonbijective collapse unseen |21/21|21/21|0/21|
| Partial conditional unseen: defined / actual closed |9/9 & 12/12|9/9 &12/12|0/9 &0/12|
| Partial conditional chain: defined / actual closed |24/24 &24/24|24/24 &24/24|3/24 &3/24|
| Defined nonlinear interaction outside chart family |21/21 abstain|21/21 wrong|21/21 abstain|
| Underconstrained new states |12/12 abstain|12/12 unsupported outputs|12/12 abstain|
| Contradictory observed cue |12/12 abstain|12/12 abstain|12/12 abstain|
| Multi-step uncertainty |12/12 abstain with exact known prefix|12/12 same|12/12 abstain,9/12 prefix available|

**Dense sensor baseline ties in-class positive accuracy**, so no superiority claim. Learned chart's measured advantage is selective categorical safety under its explicit hypotheses. It is conservative: at σ=.30 dense still achieves63/63 unseen bijective while chart refuses all; at σ=.60 dense21/63 (42 wrong) versus chart refuses all. No confident behavior inferred from unavailable chart. Nonlinear out-of-class outcomes are *defined* in oracle but model cannot represent them; abstention is a limitation and safe refusal, not correct answer. Unknown/conflicting examples evaluated independently of training-observed positive states.

Role binding using actual C1 observed source/terminal/answer supervision and independently inferred compact factor chart: at fresh σ=.12 heldout lexical templates/identity pairs176/176, matching direct one-hot stable identity role bank176/176. Compact virtual address width16 vs32, but twice as many active addresses (4 vs2). No runtime/cost superiority or native semantics claim.

## Entry points and resources

```
cd multidimensional-knowledge-20261229/relations/wave2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_wave2.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python run_wave2.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python run_rank_validation.py
```
Actual 12/12 tests PASS; includes non-square 3×4 inferred chart, duplicate/nonfinite/random/no repeat-half agreement, partial/nonbijective, contradiction, known prefix, missing hypothesis support, matched real synthetic entry point. Actual complete C2b rerun byte exact,1.259s peak36,252KiB. No native owner, checkpoint, source, GPU, remote/default or other agents' directories.

Hashes: sensory_chart.py 9e4320f3cf93fad5e393e69d031e0a1f470428de198dd99cf6bd1c0d0ffb85b6; local_rank_chart.py 241ceb437972f2c4b81842f8e092c9623f5f61a2a6a023d802fb153b838d19ca; generalized_relations.py 7fbdd16f8b38c6f48a8a8e7b20093c2f0a1d1dcdd3d40c3d9573ab09bd58a9c5; run_wave2.py b8fe110153bc60c9d41ccd2f04b8e25a155ec4cfe09c1e2e54d0ef0f7c7d75e5; run_rank_validation.py 087d4d2adde39d5b25fff426c508d3f7cc01aab9f37c5e9ffc34201c70db713d; test_wave2.py 3e509caa033905b1e13e90c2f212badccf28ef80352bedac2e2a7f5e2856fc1d; corrected global evidence93763a06d5fd46809e8844989e6e74006f297ade629a155ff8f5c9614d638c48; local-rank fresh+exploratory evidence168b1b9687d9211a8b8dfd0db6af1dd39ad9f25b660eb15a4bb9f158cee06d72.
