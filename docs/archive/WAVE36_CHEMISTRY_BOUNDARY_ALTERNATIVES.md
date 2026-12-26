# Wave36 — positive trace-source precision and boundary counterfactuals

Base `f0ff9fe`; no alteration to native anatomy, default chemistry gains,
NO kernel, volume boundary policy, weights or learning rule. No G3,
GPU, Kaggle or running pilot access.

## Verified native stability defects

- **Lost small positive 2-AG source.** The current direct subtraction
  `sigma(8*Ca−4)−sigma(−4)` rounds to zero for some small positive Ca
  even when the final held source is representable. Baseline actual
  FP32 Ca=1e-9, dt=1000ms yields exactly zero local 2-AG; FP16/BF16
  Ca=1e-5 reproduces the same defect. For a collapsed legacy source
  with 0<Ca<2 machine eps, compute the equivalent stable difference
  `b*(1-b)*expm1(8*Ca)/(1+b*expm1(8*Ca))`, b=sigma(−4), and combine
  with the held integral in FP64 before narrowing. Other legacy
  source values, including nonzero low-precision values, unchanged.
  This is not a new receptor or source policy.
- **Lost small positive H2S source.** Baseline FP16 spike fraction
  ~1.00136e-5, dt=1000ms, is lost at the early x0.001 multiply,
  before a representable held integral can amplify it. For an
  otherwise collapsed positive source below 2 machine eps, evaluate
  spike·(0.001·integral) in FP64 then narrow. Other values unchanged.
  Small sources whose final result is actually unrepresentable
  appropriately remain zero. Both source fallbacks are tested on
  normal CPU dispatch and simulated packed checks. No H2S activation.
- **Candidate integrity:** a malformed restored negative NO stencil
  can produce a finite negative NO field; baseline commits it, then
  rejects only on the next step. Validate candidate nonnegativity in
  the same precommit stage as finiteness. All five field values and
  batch geometry remain unchanged on rejection. This does not certify
  the original stencil identity or assert a physical kernel model.
- **Owned physiology admission:** baseline restored NaN ATP advanced
  tick and gave NaN ATP; unknown phase and NaN phase dwell also
  advanced the clock. Validate finite bounded zonal ATP/ADO, pressure,
  VLPO, orexin, explicit phase/awake consistency and finite nonnegative
  clock/dwell before a positive physical advance. Existing expired REM
  restore reconciliation remains supported. Guard is local to this
  owner, not a claim about transaction rollback of unrelated owners.
- **Restored receptor evidence:** baseline NaN glycine produced
  NMDA gain 2, NaN NPY release gain 2, NaN enkephalin disinhibition 1
  via Python clamps. Native relative receptor calls validate their
  relevant prior concentration axes and resulting finite drive before
  clamping; overridden kernel dispatch remains distinct. Extended
  chemistry update also validates the prior concentration pool and
  tracked hormone phases before the first write, so corrupted tonic
  inputs cannot be silently clamped to plausible values ahead of a
  default native receptor consumer. Normal concentration and gain
  calculations untouched.

## Exact parity and measured cost

Independent old/new VolumeTransmission, 480 ordinary transitions with
FP16/BF16/FP32/FP64, B=1/2, widths=35/16384 (half types at 35), quiet
and emitting Ca, 0.1/1/10/201ms, CPU and simulated packed path:
all five volume field tensors bitwise equal.

Independent 240 mixed-duration normal transitions with 16-zonal
physiology/reward/sleep, extended chemistry and receptor queries:
complete serialized telemetry/state byte-identical.
SHA256 both `92220ed2e23b19a0b2b2991b8cfc98ec8dc1ededbac28aae6ae004b1a994bbd6`.

CPU candidate verification uses extrema for finite and nonnegative
bounds instead of repeated full-field masks. CUDA input predicates
for tiny positive sources share the existing packed host read;
the finite/nonnegative candidate check also shares one host read.
Fallback FP64 source work happens only when small positive input
may rescue a lost update. No GPU measurement.

Isolated CPU volume entry point, N=16384 B=1, 10 alternating reps
x100 steps after 20 warm-ups, OMP/MKL threads 2:

| condition | baseline ms | patch ms | observed ratio |
|---|---:|---:|---:|
| Ca below NO threshold | 1.62190 | 1.21281 | 1.34x speed |
| emitting Ca | 2.61782 | 2.30228 | 1.14x speed |

Fail-closed owner/receptor checks carry cost. Two isolated physics
advance runs on the shared machine produced 518.56→590.49us and
716.53→641.86us per call; no reliable advance speedup claimed.
Isolated three-receptor reference consumers after optimizing normal
bound check dispatch: 5.989→7.816us, an observed +30.5%/+1.827us
guard cost. These are isolated CPU observations, not end-to-end
or GPU performance.

Regression: 34 new tests, exact baseline 26 failures and 8 offline
controls passing (diagnostic-only code copied to base to test the
unchanged operators). Earlier broad relevant union 249 passed,
2 CUDA skipped; final related native/source/receptor suite 122 passed
after extending the preflight. All 34 new tests passed.

## Explicit offline boundary alternatives (not native wiring)

`tools/probes/conservative_volume_boundary.py` compares current open
zero-padded deposition with per-source renormalization and reflected
destination scatter. No runtime imports this tool. Reflection of
*deposits*, not reflection padding of the input signal, is essential:
mirror each outside destination at the voxel face (−1→0, n→n−1).
Renormalization conditions each source's stencil on in-domain support.
Both retain the stencil's nominal unit mass, but differ in spatial
profile and therefore could change native LTP. Their physical
assumptions are explicitly distinct.

Actual default normalized stencil examined in n=64 unit-source fixture
(before held-duration scale):

| source index | policy | deposited mass | peak | second moment about source |
|---|---|---:|---:|---:|
| 0 | open (native) | .534863917 | .0697278455 | 29.70922 |
| 0 | source-renormalized | .999999988 | .130365580 | 29.70922 |
| 0 | reflected faces | .999999988 | .138407171 | 27.72923 |
| 32 | all three | .999999988 | .0697278455 | 31.78078 |

Restoring nominal edge mass alone is not a neutral optimization: peak
increases by ~87% (renormalized) or ~99% (reflect), and reflection also
changes normalized spatial shape. No policy chosen for the organism.

A separate offline finite-volume transport experiment is not the
source blur. Uniform-grid diffusion flux per internal face is
`alpha*(C_i-C_{i+1})`, `alpha=D dt/dx²`; admit only 0≤alpha≤1/2
for nonnegative explicit update. Reflecting wall gives zero boundary
flux. Absorbing variant uses zero exterior ghost cells (not an
assertion about an anatomical wall). Starting unit edge impulse,
n=64, alpha=.33, 50 source-free steps without chemical decay:

| boundary | final mass | accumulated outward flux | max abs local ledger residual |
|---|---:|---:|---:|
| no flux | .9999999999999999 | 0 | 2.22e-16 |
| absorbing ghost | .137353117 | .862646883 | 7.29e-17 |

Here mass transport continues after the initial source, unlike current
native static source spreading plus independent decay. Both flux
ledgers close; lost mass in the absorbing arm is intentional boundary
outflow, not numerical loss. Source deposition costs O(N*stencil_width)
for this simple offline scatter; the transport step stores O(N)
faces/result. Neither benchmarked as live physiology. A real chemical
model additionally needs measured spatial geometry, volume fractions,
sinks, reaction/decay, correct receptor locality, and an explicit
boundary justified by the organism's anatomy.

### Primary sources and next controlled research

- [Newton et al., Using NEURON for reaction-diffusion modeling of extracellular dynamics (2018)](https://doi.org/10.3389/fninf.2018.00041)
  validate analytic solutions, mass conservation, and comparison with
  a finite-volume solver. Extracellular geometry and volume fractions
  are specified separately, not inferred from index proximity.
- [Philippides et al., Modeling cooperative NO volume signaling (2005)](https://doi.org/10.1523/JNEUROSCI.1264-05.2005)
  checked finite-domain size and boundary-gradient sensitivity in a
  spatially calibrated NO model. The observed Lane1 edge difference is
  a reason to run a similar independent sensitivity assay, not proof
  which policy is physically appropriate.
- [Neuronal/astrocytic MAGL limits spatial endocannabinoid signaling](https://pubmed.ncbi.nlm.nih.gov/27182552/)
  supports testing local degradation and source spread independently.
- [Endocannabinoid signaling depends on spatial activation pattern](https://www.nature.com/articles/nn1458)
  motivates paired clustered/dispersed tests rather than uniform
  scalar receptor rescaling.

A future exact-state experiment should pin initial concentrations and
physical anatomy; compare equal total source in edge/interior/clustered
conditions, trace end-to-end field mass and contact-local receptor
occupancy with decay and flux ledger, quantify peak/second moment/
zone-boundary leakage, and only then compare native credit/retention.
Neither edge correction nor transport activation is justified without
that comparison. No scientific rule activated here.
