# Wave30: criticality calibration and stability diagnostics

Evidence pinned to main source `a9230fdec6ccd99fadb5b34cc41ac42e7b4eecf7`.
No change to the live controller, weights, chemistry, anatomy, seed or native
learning. All new code is an **offline research tool**. No G3 or GPU run.

## 1. Why phase-dependent input needs its own calibration

Observed in current source:

* `ziwago/core/criticality.py:262` computes correlations on one activity
  history, uses positive lags only for its hybrid log-slope estimate, and
  does not explicitly detect cyclostationary stimulus input. A value marked
  ready is not itself proof of a stationary AR(1) process.
* `ziwago/organism/integrated.py:1378–1408` passes the global spike total.
  Its configured 512-tick window and update cadence of 32 physical ticks
  combine potentially different stimuli, routing, chemistry and exposures.
* `ziwago/core/reverberation_diagnostics.py` already contains a much stricter
  **single uniformly exposed stationary window** diagnostic. The new
  experiment does not replace or contradict that scope.

Primary sources: [Wilting & Priesemann 2018](https://doi.org/10.1038/s41467-018-04725-4);
[de Heuvel et al. 2020](https://doi.org/10.1103/PhysRevE.102.040301);
[MR estimator toolbox](https://github.com/Priesemann-Group/mrestimator).
The latter paper addresses repeatable time-dependent drives via across-trial
mean subtraction; the derivation below uses a fixed origin set at all lags
to avoid changing the weighting as lag changes.

Assume a common deterministic input expectation `h_t`, independent trials,
constant internal propagation coefficient `m`, and

`E[A_(t+k) | A_t] = m^k A_t + Σ_(j=0)^(k-1) m^(k-1-j) h_(t+j)`.

Then after subtraction of the per-phase ensemble average,

`Cov(A_t,A_(t+k))=m^k Var(A_t)`.

With independent binomial thinning at each time and constant observation
probability `p`, observed counts satisfy

`Cov(a_t,a_(t+k))=p² m^k Var(A_t)`,
`Var(a_t)=p² Var(A_t)+p(1-p) E[A_t]`.

For a fixed origin set `S={0,...,T-1-K}` with max lag `K`, sum the above
over exactly the same origins for **every** lag. The ideal population
regression coefficient is now

`r_k = [p² Σ_(t∈S) Var(A_t) / Σ_(t∈S) Var(a_t)] m^k = b m^k`.

The amplitude `b` remains k-independent even when the time-dependent
variance/mean changes, under the stated assumptions. In finite samples
covariance estimates are noisy and their ratios are not exact unbiased
estimates. No theorem here identifies the actual multi-zone nonlinear
organism with this simple branching process.

`tools/probes/criticality_ensemble_mr.py` implements phase-wise centering
and signed fixed-origin lags, finite coverage/clock/shape checks, grid fit,
and explicit independence/same-condition provenance declarations.
It rejects identical entire traces as a pseudo-replication risk. Such
a rejection is conservative, not a statistical test of independence:
even different traces may be dependent. Repeating an exact deterministic
rollback with the same RNG stream is **not** an independent trial.

### Synthetic benchmark

Poisson branching with known m, periodic deterministic immigration h=20/80
per 64 ticks, seeds 20261227; 128 independent trajectories of 1024 ticks,
K=16. Column “native” is median of actual current
`CriticalityMonitor._mr_estimate` on each last-512-tick observed trajectory;
all 128/128 were marked ready in each arm. “Pooled” is the same fixed-origin
fit without trial-ensemble subtraction. The comparison is not matched-cost
or a speed benchmark: ensemble uses more information.

| true m | observation p | phase-corrected | naive pooled | native median |
|---:|---:|---:|---:|---:|
| .70 | 1 | .696 | .963 | .95910 |
| .70 | .2 | .701 | .963 | .95907 |
| .85 | 1 | .847 | .969 | .96288 |
| .85 | .2 | .844 | .969 | .96290 |
| .95 | 1 | .949 | .977 | .96695 |
| .95 | .2 | .949 | .977 | .96663 |

Phase-corrected fit R² >= .9977; uncorrected pooled fit R² >= .9539.
High goodness of fit alone therefore does not identify internal
reverberation. Example true m=.70 can appear close to the configured native
target .97 in this artificial process.

This is evidence of a possible confound, not evidence that native G3
occupies any one of these regimes. The exact MR controller remains unchanged.
A real pilot would require predeclared repeated same-phase trials (verified
condition and independent physical inputs/noise provenance), full exposure,
and common tick intervals; per-zone traces cannot be pooled across dormant
zones. Do not change the organism seed to generate an artificial ensemble.
Independent naturally repeated conditions or explicit experimental input
perturbations have to be documented separately from exact deterministic
source-restoration receipts. If suitable ensembles cannot be collected,
report no ensemble estimate. On train-only diagnostic trials, bootstrap whole
independent trials for uncertainty; do not treat time bins as independent
or feed a point estimate into the live controller. Stratify by physical
phase, route, energy state and plasticity status; include open-loop
perturbation controls to distinguish external drive from propagation.

## 2. Delayed homeostatic loop stability

Observed: `integrated.py:1412–1430` uses feedback

`g_(t+1) = .9 g_t + .1 exp(k(m_target-m_hat_t))` (clipped at the bounds),

with k=.5 by default and updates only at homeostasis cadence.
Additional SOC/interoception/threshold/chemistry actuators exist and cannot
be represented by one scalar gain. Primary theoretical context:
[Zenke, Hennequin & Gerstner 2013](https://doi.org/10.1371/journal.pcbi.1003330)
shows coupling of rate-detector timescale and learning in recurrent spiking
networks; [Naumann & Sprekeler 2020](https://doi.org/10.1371/journal.pcbi.1008118)
examines rapid presynaptic inhibition as a way to increase stability range.

For an interior equilibrium g*, linearize a declared model of estimated m:
`δm_hat_t ≈ β Σ_(j=0)^d q_j δg_(t-j)`, q_j >= 0, Σq_j=1.
This is a hypothesized delay kernel, NOT the native nonlinear MR estimator.

Then with retain ρ=.9:
`δg_(t+1)=ρ δg_t-(1-ρ)k g* β Σ_j q_j δg_(t-j)`.

The companion matrix supplies local linear poles and finite-horizon
amplification. A sufficient condition uniform over all normalized
nonnegative delay kernels is
`ρ+(1-ρ)|k g* β| < 1`: the maximum absolute history deviation shrinks
by at least this factor every d+1 steps. This is a conservative condition
for the scalar *declared linear model*, not a theorem about the organism.

Toy counterexample at β=20, k=.5, g*=1, ρ=.9:
instantaneous observation yields pole magnitude .10 (stable); a pure
four-update delay gives maximum pole magnitude 1.16707 (unstable).
A stable instantaneous calculation cannot certify the delayed loop.
The native 32-tick update interval and 512-tick MR window do not establish an
eight-step delay; the actual nonlinear sensitivity/lag must be measured.

Pilot: on the exact same protected anchor, experimentally perturb the relay
gain in paired +ε/-ε arms under a pinned task/route and record changes in
signed spikes, MR, ATP/Ado, threshold, chemistry, and learning permission.
Repeat with half ε and check sign consistency. Quantify a FIR response
and its uncertainty; account for parallel SOC actuators rather than
assuming causal separability. Report any saturation/discrete switches as
outside the local linear model. Do not tune gain or replace the estimator
until the exact-G3 integrity gate, retention and independent free-generation
are verified.

## 3. Credit-horizon calibration for the external trainer (research only)

[Adaptive TBPTT, Aicher et al. 2020](https://proceedings.mlr.press/v115/aicher20a.html)
suggests choosing a tolerable bias instead of a fixed gradient horizon on
smooth RNNs. TRACE-FIRST presently configures `sequence_length=32`,
`context_tokens=128` at `ziwago/cortex/trace_first_trainer.py:39–40`.
The analysis must be external surrogate only: hard spikes differ.
A shortened **forward** context also changes the initial state, so it
cannot be treated as pure TBPTT.

For the same complete forward state trajectory and a smooth external
objective, let v_k be the contribution to a chosen slot's gradient from
lag k; g_K=Σ_(k=0)^K v_k. If a geometric tail bound
`||v_(k+1)||<=r||v_k||`, r<1, holds for all k>=K, the omitted tail norm
is bounded by `B=||v_K|| r/(1-r)`. If `||g_K||>B`, relative omitted
gradient error ≤ `B/(||g_K||-B)`. Measuring only a few recent ratios is not
a proof of the bound, particularly with gated/non-normal/recurrent
transients or hard threshold events. Use independent long-context
surrogate gradient audits and report sign/cancellation, per-zone and
FF/FB/REC tail ratio, norm, event exposure and chemistry/energy corridor
separately. A verified short horizon reduces external backward compute
without claiming native memory loss or speed-up. Retain the original
scientific forward-context and native acceptance constraints.

## Reproduction

```bash
PYTHONPATH=$PWD python tools/probes/criticality_ensemble_mr.py --compare-native
PYTHONPATH=$PWD pytest -q tests/test_w30_criticality_ensemble.py
```

All benchmarks in this note are synthetic CPU evaluations; no native
controller is altered, and no G3 result or native language gain is claimed.
