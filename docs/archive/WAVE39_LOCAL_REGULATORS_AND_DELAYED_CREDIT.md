# Wave39 — local protection ledgers and delayed-credit research

Baseline: `b61426432de6c59a54c5c2c787018db81c063d2b`.
No external trainer modified, no exact G3 checkpoint, no GPU, no language release.
The direct module fixtures exercise local regulators of the dendritic plateau
matrix readout (not evidence that the G3 SLL decoder uses these regulators).

## Reproduced defects

* Finite FP32 weight 1e20 and drive 1 produced an infinite squared
  contribution, then inf/inf and a persistent NaN MCA susceptibility.
  A finite FP64 weight 1e200 also failed.
* A nonzero FP32 contribution of 1e-25 squared underflowed to zero
  despite half-saturation 1e-45 and a nonzero mathematical ratio.
* Manual MCA impulses could exceed the declared budget (three entries
  with max_entries=1), and malformed late keys could partially write.
* Finite FP32 inputs with scale 1e20 and drive 1e20 generated infinite
  Fisher importance; the next proximal pull turned a finite bank into NaN.
* Malformed duplicate, negative and nonfinite importance and mismatched
  anchor contact sets could be loaded. Nonfinite/out-of-range MCA
  susceptibility could also be loaded.
* Finite scalar proximal inputs could overflow combined strength or contact
  gain, leading to NaN or partially applied scalar writes.

The patch retains ordinary arithmetic and repairs only problematic MCA
contacts using the exact mathematical transformation
`x²/(x²+h) = sigmoid(2 log|x| - log h)`, where x = drive × weight.
Compute the log-product in FP64 without forming the overflowing product.
For the Fisher ledger, reject unrepresentable gradients/results before
persistent writes; reject malformed state before publishing it. Manual
MCA receipts undergo admission and the same smallest-susceptibility
budget eviction policy as ordinary observations. No altered default rule.

The additional validation has a cost, particularly device synchronization
in the rare-path detection and proximal result admission. This is a
correctness patch, not a GPU acceleration claim.

## Mathematical research: delayed credit without immediate full history

Source audit: `core/synapse.py` currently ages an eligibility tensor with
an exponential time constant 1000 ms, and delayed signed DA can act on
old eligibility during silence. This is a sensible existing mechanism
but a single scalar exponential at a contact cannot identify which of
several impulses produced the same trace value. Do not equate larger
reward sensitivity with causal assignment.

For an impulse at age s, the exact response of a chain with k equal
first-order time constants is proportional to
`exp(-s/τ) (s/τ)^k/k!`. By choosing τ=p/k for desired peak delay p and
normalizing at that peak, its relative sensitivity is:

`K_p(s) = (s/p)^k exp(k(1-s/p))`.

Analytic example, k=4 and p=500ms (the fifth state of a cascade):
the original 1000ms exponential, normalized at 500ms, gives relative
sensitivity at ages 50/250/500/1000ms of
1.568312/1.284025/1/0.606531, whereas the cascade gives
0.003660/0.461816/1/0.293050. Recent false credit can be much smaller
when the correct delay is known, but adjacent delays still overlap, and
an unknown reward delay is not identified by a single cascade.

For a deliberately small synthetic experiment with candidate impulse ages
[50,250,500,1000]ms and peak choices at those same values, the 4×4
peak-normalized matrix K has singular values
[1.559256,1.005265,0.962225,0.488165] and condition number 3.194114
(NumPy SVD in FP64). This shows possible identifiability on that discrete
basis, not exact delay recovery in continuous or native settings. Four
separate k=4 cascades are costly: up to 20 state scalars/contact versus
one exponential; do not install dense copies per G3 synapse.

A **research-only next step**: on protected, same-state native captures,
log provenance-bearing event times, actual DA/ACh/NE exposure and
physical delays. Compare fixed exponential and a small shared
zone/channel cascade dictionary against a known delayed attribution
oracle from controlled intervention pairs. Fit gains externally; require
rank and conditioning on held-out delays, report cross-talk/missed
credit, retention, cost and native event exposure. Shared zone dynamics
must not be claimed equivalent to per-contact history. No artificial
feedback or changes to native chemistry are proposed as defaults.

Complementary diffusion can distribute feedback in a sparse recurrent
circuit, but spatial diffusion has different causal semantics from
temporal credit. The current organism already owns volume transmission.
Before testing another diffusion rule, separately test graph transport
mass, sign-preservation, arrival delay and causal localization; avoid
double-counting existing chemical modulation.

## Primary sources and boundaries

* [Raharison Ralambomihanta et al. (2025), Cascading Eligibility Traces](https://arxiv.org/abs/2506.14598):
  preprint motivates temporally selective state-space traces; the
  numerical example here is our analytic illustration, not their data.
* [Barretto-Bittar et al. (2026), Diffusion of Neuromodulators for Temporal Credit Assignment](https://arxiv.org/abs/2603.08949):
  preprint reports diffusion-based local error signaling on three
  recurrent spiking tasks; not language, nor validation of Ziwago.
* [Liu et al. (ICML 2026), LIF Recurrent Memory](https://proceedings.mlr.press/v306/liu26do.html):
  recurrent microcircuits can improve temporal retention on their
  benchmarks. Relevant to architecture-level memory rather than adding
  expensive per-neuron state, but their reported efficiency is not
  measured Lane1 throughput.
* [Aguiar et al. (L4DC 2024), Learning flow functions of spiking systems](https://proceedings.mlr.press/v242/aguiar24a.html):
  continuous-time recurrent surrogate modeling complements external
  response-twin calibration; fit of sample states alone is not a
  certificate of native responses under interventions.

## Verification

- 16 new regression cases independently fail the pristine base and pass
  the revised source. 69 focused CPU tests (including existing Fisher,
  MCA and readout integration tests) passed.
- Identical ordinary local regulator full-ledger+weight hash after 80
  steps: `7109abefe69754ee930cca91c264fac8fe31098efd4092bd4f1c22d2f2ccbb78`.
- Identical legacy readout hash after 30 local token-credit steps:
  `98055ca35e3617598d1c7c4f192a68de6994a5d00a4998e35663b1c52597ad2e`.
- CPU timing under competing swarm workloads was highly variable;
  no measured acceleration claim.
