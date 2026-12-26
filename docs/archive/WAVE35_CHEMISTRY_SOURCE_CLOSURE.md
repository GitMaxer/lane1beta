# Wave35 — held-source precision, phase rates and a spatial source ledger

Base `179baf4`; CPU only. Native chemical parameters, default
actuators, cortical anatomy, learned weights and training unchanged.
No G3, GPU, Kaggle or pilot access.

## Verified numerical defects

1. **Coincident fast-rate limit** of Process S:
   `k dt exp(-k dt)` is zero in the large-positive limit.
   For finite `k=1e308, dt=10` the product intermediate was +Inf
   and exponential zero, producing NaN; Python min/max turned it
   into full sleep pressure. Baseline actual `advance` on zero
   source, ADO clearance tau=pressure tau=1e-308 and clearance
   multiplier 1, returned pressure=1. Patched exact limit is 0.
2. **Slow-phase rate underflow**: Wave34 checked maximal combined
   rates, but the sleeping idle rate could still be exactly zero.
   In the baseline with ATP recovery tau=1e100 and sleep multiplier
   1e-300, requested sleep and idle advanced into NaN ATP. ADO has the
   analogous case. Check both the minimal and maximal possible
   rates for the supplied load over both phases before ticking.
3. **Tiny physical held-source increments**: exponential target+
   offset form cancels the real ATP/ADO response if dt is small.
   At dt=1e-15, unit load and ATP0, baseline produced zero ATP,
   zero ADO and zero Process S. The stable exponential increment
   uses expm1 only when rate*dt<1e-8; ordinary path unchanged.
4. **Tiny coupled pressure source**: with x=k dt, y=ADO_rate dt,
   `S1=S0+(A0-S0)*(1-exp(-x))+(A_target-A0)*F(x,y)` where
   `F=Integral_0^1 x exp(-x(1-u)) (1-exp(-yu)) du`.
   For tiny x and y, directly subtracting two O(dt) terms erases the
   real O(dt²) pressure source. The small-x fallback evaluates
   `F=(xy/2)[1-(x+y)/3+(x²+xy+y²)/12
      -(x³+x²y+xy²+y³)/60+O((x+y)^4)]` for y<1e-4.
   For larger y, scale out y and use expm1 in the equivalent
   finite formula; y→Inf gives 1-exp(-x). Verified against an
   independently evaluated 100-digit Decimal exact expression
   at dt=1e-15, 1e-8, and 1e-7, with mixed slow/fast source rates.
   This is a numerical representation fix, not a new sleep controller.
5. **Extended chemistry BDNF tau admission**: baseline tau=0
   caused nineteen previous concentration axes to change before
   ZeroDivisionError, while NaN/Inf could be silently absorbed.
   Validate positive finite BDNF tau before mutating any axis.

## Measured CPU work reduction and regressions

Input load and calcium are detached CPU float64 snapshots, as before.
Use a *single* mandatory copy with .to(copy=True) rather than conversion
followed by clone; consolidate finite/nonnegative checks via aminmax.
Combine effective-load extrema with rate admission. No mutable caches.

Independent old/new process run: 240 mixed-duration normal transitions
(0.1/1/10/100ms, 16 zones, rewards, sleep requests, extended chemistry),
full physiology telemetry and extended state JSONL byte identical.
Both SHA256 `036e368c1809f1762fb2927f9805a6855d0f9f98bbc79252581ec535a095d7ca`.

Isolated CPU actual advance, B=1 16 zones, dt=1ms, mixed source load
and calcium, OMP/MKL threads 2, ten alternating repetitions x500
calls, 50 warm-ups, median microseconds/call:

| input dtype | baseline | patch | observed speedup |
|--|--:|--:|--:|
| FP32 (conversion to float64) | 1532.80 | 1401.88 | 1.09x |
| FP64 | 1770.69 | 946.27 | 1.87x |

Absolute times vary on the shared machine. These are isolated
measurements, not a whole-organism or GPU performance claim.

New 14 tests pass (10 baseline numerical failures plus 4 offline
diagnostic controls that pass on unchanged native operators).
Combined relevant suite 211 passed, including prior Wave30/33/34
chemistry boundaries, native v20 physiology and integrated volume-H2S
default-off/opt-in tests. Independent ordinary parity does not cover
all possible states or a G3 checkpoint.

## Offline source conservation and spatial release attribution

`tools/probes/volume_source_ledger.py` is read-only. It uses detached
CPU float64 copies and acknowledges the actual effective kernel dtype;
it is not called from any native tick. Two independent diagnostics:

- `no_budget(previous_no, ca, next_no, kernel, dt_ms, tau_ms)`
  reports decay loss, retained old mass, nominal source, admitted
  source within the finite index domain, truncated source and
  closure residual. For source position j and kernel sample k, the
  present correlation operator deposits into i=j+radius−k; only
  valid output indices count. Coverage is the sum of those kernel
  coefficients. Neither source truncation nor decay is falsely
  classified as numerical loss.
- `release_covariance(atp, ado, active_mask)` reports exact
  `mean(ATP*g(ADO))=mean(ATP)mean(g(ADO))+Cov(ATP,g(ADO))`,
  active-zone mask, per-selected-zone gains and minimum release.
  No multiplication into the living organism, no new actuator.

Observed native VolumeTransmission fixture, n=64, radius=16, default
diffusion coefficient, one unit Ca impulse, dt=1:

| source index | nominal held source | admitted | observed total | closure residual |
|--|--:|--:|--:|--:|
| 0 | .999500155 | .534596574 | .534596564 | -1.01e-8 |
| 32 | .999500155 | .999500155 | .999500136 | -1.86e-8 |
| 63 | .999500155 | .534596574 | .534596564 | -1.01e-8 |

Identical edge sources are truncated by approximately 46.5% because
existing convolution zero padding clips the newly blurred source.
This is source admission at the boundary, not a measured physical
diffusion flux or proven anatomical defect; no boundary policy changed.
Source-free intervals showed the expected simple mass decay. The
present spatial operator still spreads only the source and does
not evolve reaction-diffusion after source cessation.

### Primary research and next ablation, not an activation

- [Philippides et al., modeled cooperative NO plexus signaling, 2005](https://doi.org/10.1523/JNEUROSCI.1264-05.2005):
  many distributed sources produce different spatial/temporal effects
  than one strong source. Source geometry and explicit discretization
  matter; this does not calibrate Lane1's index neighbourhood.
- [Reaction-diffusion in NEURON, 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3828620/):
  concentration solvers can be tested independently against numerical
  references and analytical wave solutions. Useful approach: verify
  conservation, positivity, mesh convergence and physical time before
  coupling a proposed diffusion operator to plasticity.
- [Spatiotemporal NO diffusion-reaction modeling](https://doi.org/10.1109/IEMBS.2005.1615881):
  reaction and transport need distinguishable accounting.
- [Neuronal/astrocytic MAGL limits spatial spread of endocannabinoids](https://pubmed.ncbi.nlm.nih.gov/27182552/):
  local degradation changes spatial spread and synaptic specificity.
- [Endocannabinoid signaling depends on spatial activation pattern](https://www.nature.com/articles/nn1458):
  clustered vs dispersed activation can have different downstream
  signalling at equal gross activity.
- [Molecular architecture of 2-AG release at glutamatergic synapses](https://pmc.ncbi.nlm.nih.gov/articles/PMC1698282/):
  postsynaptic source and presynaptic receptor localization matter.

An explicit future counterfactual should pin source mask, current
organism and time; compare interior vs boundary, paired clustered
vs dispersed activity, and phase matched release. First test finite
domain source budgets and nonnegative no-flux versus open-boundary
transport on synthetic compartments while fixing decay. Only after
actual anatomy and input/receiver identities are defined, test
native impulse response using physical ticks and full reversible
state, separate pre/post-target receptor occupancy and global
versus local 2-AG contributions, then plot source/decay/boundary
closure and learning retention. Use current relative NO gain
separately from absolute field mass; do not activate any candidate
or infer chemical concentrations from normalized state.
