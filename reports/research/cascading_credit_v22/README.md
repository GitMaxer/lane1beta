# V22 — observed multi-event delayed credit, actual native eligibility

Cycle phase started 2026-12-28 ~01:03 UTC. Research receiver is the
existing separate research branch; main V21 pin was independently
qualified, not merged. Scientific question from W39: can a bounded
temporal state decode one earlier **measured native local update** in
the presence of other events? This is not a claim that the organism
knows which event caused a reward, and no new native learning rule is
activated.

## Sources and mathematics

- [Cascading Eligibility Traces, Ralambomihanta et al. (2025 preprint)](https://arxiv.org/abs/2506.14598):
  temporal kernels derived from cascaded biochemical-style state.
- [Vassallo & Taherinejad, Three factor delay learning rules (2026)](https://arxiv.org/abs/2601.00668):
  distinct problem: changing spike transmission delays using local
  surrogate eligibility; no implicit change to Lane's native clocks.
- [COLA, Wang et al., ICML 2026](https://proceedings.mlr.press/v306/wang26be.html):
  approximate global credit through critical dynamics; [code](https://github.com/Criticality-Cognitive-Computation-Lab/COLA).
  Requires a separate measured stability and exact local-adjoint control.
- [Traces Propagation, Pes et al., 2025 preprint](https://arxiv.org/abs/2509.13053):
  layerwise local contrastive teaching rather than native signed DA;
  worth a different experiment; not evidence of text learning here.

At each actually executed native event the pre/post/error observation
goes through GenesisSynapse and USNeuronPool. Let
`e_t^+=eligibility after learn`, `e_t^-=eligibility after elapsed time`.
Measured signed contact increment `g_t=e_t^+-e_t^-`. For an age query a,
the supervised offline oracle is the **original measured increment**
at the known fixture event tick T-a (not biological causal truth).
Physical synaptic time advances on every local tick; native neurons
step only on five marked event seams. No whole organism ticks claimed.

Native decay `e_T≈Σ exp(-(T-t)/1000)g_t`. Compare native scalar
with age-normalized and fitted gains, 5 parallel exponential states
(taus 4/12/32/96/256), and one 5-stage cascade with tau16.
Cascade exact update `C_ij(dt)=exp(-dt/τ)(dt/τ)^(i-j)/(i-j)!`
for i>=j, zero otherwise; add g only in channel zero. The decoder
learns a shared coefficient vector per declared age 16/40/80 using
calibration seeds only. Relative-calibration objective weights each
train example by 1/||g||². Equal five FP64 state channels 2560 bytes;
native FP32 single channel 256 bytes. Fitted readout metadata excluded.
Shadow state never replaces native eligibility or changes weights.
The stock reward call is only a matched observation of extant native
behavior, not a cascade reward experiment.

## Actual independent panels and negative evidence

Initial: 3 train, 3 heldout seeds, 45 train/72 heldout trajectories.
585 actual native event increments, 14,976 local synaptic ticks,
117 stock reward calls; max measured FP32 aging residual 1.991e-6.
Separated distractors, mean relative error/cosine over 36 heldout:
native fitted .79817/.74457, five-exp .80334/.85559, cascade
.73624/.87995 (30/36 relative-error wins vs native, 26/36 vs five-exp).
Adjacent distractors 36: native 1.44581/.78881, exp 1.78313/.81459,
cascade 1.81380/.83151. **Higher directional cosine but worse magnitude
error.** No acceptance based on a single favorable metric.

Fresh robust panel: 3 new train /3 new holdout seeds, calibration includes
both regimes and relative weighting, 90 train/72 heldout trajectories.
810 actual event increments, 20,736 local ticks, 162 stock reward calls;
max aging residual 2.029e-6. Separated mean relative error/cosine:
native .92294/.76741, exp .78872/.83543, cascade .76191/.85399.
Adjacent native .78407/.80206, exp .80262/.83632, cascade .82195/.86227.
Cascade wins relative error vs native 30/36 separated, 26/36 adjacent,
but adjacent mean loss worse due to tail errors. Native is a credible
low-state competitor, and cascade is not a safe replacement. Panels
use different seeds, so improvement between panels is not a causal
effect of calibration. No masked shadow contribution, no eventless
increments. Total 1395 measured native event increments, 35,712 local
synaptic ticks and 279 stock reward calls, 144 heldout trajectories.

## Reproduce

```sh
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_cascading_credit.py tests/test_research_delayed_credit.py
python tools/probes/deep_research_v_cascading_credit.py --output-dir /tmp/v22
python tools/probes/deep_research_v_cascading_credit.py --train-seeds 523 541 547 --test-seeds 557 563 569 --train-families 5 --test-families 4 --robust --output-dir /tmp/v22robust
```

9 focused tests passed. The trace bank admits only monotone finite
local ticks and measured finite signed impulses, exact kernel and
semigroup checked. Returns reject unsupported ages and mixed geometry.
Raw native receipts include event times, actual error/pre/post spike
counts, full contact increments and hashes. The robust panel is
[separate](../cascading_credit_v22_robust/summary.json).

## Admission

Not promoted: 10x persistent trace bytes, neighboring impulses remain
ambiguous, unknown delays unsupported; no actual retention or
end-to-end language loss tested. Next V23 compress state through
train-only spatial projection with explicit byte accounting, including
basis weights and low-rank residual; test unseen contact patterns and
ambiguity rather than promising equivalence.
