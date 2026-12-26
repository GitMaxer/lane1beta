# Wave34 — release/receptor/physiology numerical contracts

Base `9ff448f`, CPU only. No default chemistry coefficients, anatomy,
clock rate, training objectives, weights, or new actuators changed.

## Verified repairs

- **Stable 2-AG release.** For Hill exponent 2 the existing residual
  release is algebraically `IC50²/(e²+IC50²)`, multiplied by p0.
  Baseline e=1.2, IC50=1e-10 returns exactly zero rather than
  approximately 6.94444e-21; e=IC50=1e-200 raises division by zero;
  IC50=1e200 raises overflow. Finite physically nonnegative evidence
  is checked. The usual range keeps the exact historical expression;
  cancellation/underflow/overflow use ratios at most one. Multiply
  p0 before the tiny ratio's second multiplication so a representable
  residual with a large finite p0 is not prematurely rounded to zero.
- **Legacy 2-AG held source.** Tiny positive dt formerly erased
  the synthesized source through 1-exp cancellation. Use expm1
  with the continuous limit only for ratio below 1e-8, like Wave33's
  volume integrator. Admit finite bounded prior 2-AG and valid
  kinetics; ordinary legacy arithmetic unchanged.
- **Calcium saturation.** Actual physiology entry point with
  finite calcium=half-saturation=1e308 previously reported both
  scalar and zonal saturation zero, effective calcium load zero,
  and no 2-AG/NO source. Sum overflow fallback evaluates the
  equivalent ratio and returns 0.5. No clipping/calibration change.
- **Rate and clock admission.** Tiny positive ATP recovery tau
  1e-310 previously emitted NaN ATP, lactate alias and f_mod while
  advancing the tick. Verify finite combined ATP/ADO rates in both
  phases and pressure reciprocal before mutation. Positive dt=.001
  at current time=1e15 formerly incremented tick and phase dwell
  but left absolute time unchanged; dt=1e20 leaves remaining
  unchanged under a default 10ms substep (would hang). Reject these
  unrepresentable physical intervals before committing.
- **Reward receipt before commit.** Reward previously changed both
  its state/ledger before producing `bundle()`, which can raise
  on corrupt unrelated receptor evidence. Compute a finite
  prospective bundle first, substituting new DA-phasic and HT direct
  output values; neither is an input to p_release or f_mod.
  Commit axes and ledger only after successful observation.
  This composes with the separately owned action-settlement hook,
  without modifying action/integration here.
- **DA/NE profiles** reject nonfinite evidence instead of letting
  min/max hide it as a plausible bound. Extremely large finite DA
  reaches zero representable D1 Gaussian response without squaring
  overflow. Ordinary D1/NE calculations unchanged.

## Exact CPU receptor work reduction

The three extended-chemistry relative receptor references (NMDA,
presynaptic release scale, GABA retention) depend on the immutable
default AgentLevels, not the organism state. Precompute them once
at module import. There is no checkpoint field or trainable cache.
Overridden kernels keep their existing dynamic reference dispatch.

Independent benchmark of actual old/new modules, 10 alternating
repetitions x 10,000 calls, CPU, median us/call:

| isolated callable | old | new | ratio |
|---|---:|---:|---:|
| NMDA + release + GABA reference consumers | 62.227 | 21.448 | 2.90x |
| 16 local H2S D-serine NMDA overrides | 221.051 | 83.904 | 2.63x |

Shared machine workloads affect absolute timings; not a whole organism
or GPU speedup. H2S remains default off. No local gain policy changed.

Exact independent parity: 240 mixed-duration normal transitions with
16-zonal physiology, legacy core and extended chemistry, including
signed reward, sleep requests, per-zone calcium, receptor queries;
complete output JSONL (telemetry and agent state) was byte-identical.
SHA256 both: `490ed9dcffa6edb2475d269934ef0f0294fabd3c3bfafc85b3f683a50b4bc66e`.

Regression: 27 new targeted cases pass. Combined 197 tests passed
(including default-off and opt-in native H2S integration, Wave30/33
chemistry boundaries, native v20 physiology); zero failures.
Exact baseline new-case replay: 24 fail, 2 pass, 1 intentionally
deselected because dt=1e20 would not terminate. This case is proven by
the baseline arithmetic `dt-10==dt`, not executed as a hanging fixture.
No GPU, Kaggle, G3, model weights, or generation-performance claim.

## Future scientific diagnostic: spatial ATP–A1–CB1 attribution

The existing local engineering release factor is
`R_i = E_i * g(A_i)`, `g(A)=1/(1+(A/.35)^2)`.
Its mean is not a function of mean ATP and ADO alone:
`mean(R)=mean(E)*mean(g(A))+Cov(E,g(A))`.
Changing the spatial pairing changes the covariance and hence
the mean gain despite preserving both marginal means and distributions.

A measured SCCO toy Chemistry.actuation two-zone fixture (not native
organism behavior): ATP=[.2,.9]; ADO=[.05,.8] yields release
[.196,.14459016] (mean .17029508); swapping only ADO between zones
yields [.03213115,.882] (mean .45706557), about 2.68x, while mean
ATP=.55 and mean ADO=.425 both stay fixed. Report paired zonal
release distributions, covariance and active-zone mask alongside
global pool telemetry; do not average away local metabolic deficits.
No SCCO toy chemistry activation or implementation change.

Primary biological evidence supports *investigating* targeted
causal effects, not calibrating the constants or directly applying
a new gate:
- [Adenosine gates synaptic plasticity at hippocampal mossy fiber synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC283603/):
  local presynaptic A1 signalling maintains low baseline release;
  depends on synapse pathway and activity.
- [Presynaptic cannabinoid sensitivity determines depolarization-induced retrograde suppression](https://pmc.ncbi.nlm.nih.gov/articles/PMC6757662/):
  CB1-mediated effects differ across excitatory and inhibitory contacts.
- [CB1 suppression of GABA release via presynaptic calcium channels](https://pmc.ncbi.nlm.nih.gov/articles/PMC6608264/):
  suppressing inhibitory release can disinhibit the postsynaptic unit;
  a global inhibition-of-everything assumption is not generally justified.
- [A primary cortical input to hippocampus expresses pathway-specific endocannabinoid-dependent LTP](https://pmc.ncbi.nlm.nih.gov/articles/PMC4976302/):
  2-AG can also mediate enduring enhancement in a particular pathway.
  Do not assume one uniform long-term sign for all zones.
- [Distinct roles of calcium in rapid control of neuronal glycolysis and TCA cycle](https://pmc.ncbi.nlm.nih.gov/articles/PMC7870136/):
  calcium extrusion has energy demand, while calcium metabolism and
  pump load are distinguishable; no biological conversion of Lane1
  normalized traces into joules follows.
- [Energy demand of synaptic transmission at hippocampal Schaffer-collateral synapse](https://pmc.ncbi.nlm.nih.gov/articles/PMC3493999/):
  measured pre/post contributions vary with activity and pathway.

The native local volume 2-AG currently affects attractor ejection
and recurrent resource u_syn; the current integrated telemetry explicitly
says it does not directly scale presynaptic release. Future experimental
arm: trace source Ca/2AG, source polarity/type, causal contact release,
receiver spike count, energy/pump load and recovery in paired exact-state
counterfactuals, using separate excitation/inhibition accounting. Keep
the current global 2-AG and local ejection controls separate; test
whether any added contact-level receptor gate duplicates existing
global suppression before activation. A future diffusion/source
conservation assay should retain Wave33's separation of physical
concentration and relative NO gain. No new gate connected here.
