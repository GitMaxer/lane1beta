# Wave38 — coupled-filter precision, gain interference and phase timing

Base `6a7390794a336a9ba889dcb72b88261a53503225`; CPU controlled
fixtures only. No G3 or pilot access, GPU, learned weights, native
anatomy, source gain policy, sleep guard or physical clock rate changed.

## Reproduced defects

### Near-coincident pressure propagation (normal 1ms interval)

Prior Wave37 fixed confluent rate misclassification for large
dimensionless separation and fully lost exponential differences.
There remains a narrow branch just *outside* its historical
absolute coincidence threshold of 1e-12 where the ordinary subtraction
of two nonzero exponentials is materially inaccurate. On the prior
native actual one-zone advance, k=.0005, initial ADO=.5, pressure=0,
zero production, dt=1ms, with r=k+gap:

| gap | baseline pressure | independent 80-digit Decimal | baseline relative error |
|---|---:|---:|---:|
| .99e-12 | .00024987503124479233 | .0002498750312446686 | 4.95e-13 |
| 1.01e-12 | .0002498826163322064 | .00024987503124466613 | 3.04e-5 |
| 2e-12 | .0002498834482659921 | .0002498750312445424 | 3.37e-5 |
| 1e-10 | .0002498751205096135 | .0002498750312322986 | 3.57e-7 |

This is numerical cancellation and a discontinuity at a solver
threshold, not physical modulation. Extend the previously stable
divided difference only to noncoincident rates with dimensionless
gap <1e-9 and representable exponentials. Ordinary legacy
arithmetic and exact prior coincidence handling are otherwise kept.
The actual repair is the analytic positive weight
`k/abs(k-r) * exp(-min(k,r)dt)*[-expm1(-abs(k-r)dt)]`.
A scalar reduction on the usual CPU path avoids extra masks when
no near-cancellation is possible. Existing Wave37 exceptional and
subnormal branches remain supported.

### Interfering gain factors and exact zero

The native multiplicative suppression in f_mod is a true zero gate,
not an arbitrary floor. Nevertheless extreme **finite** configured
alpha_DA=beta_NE=1e308 with bounded DA=NE=2 previously overflowed the
unattenuated raw sum to +Inf. With closed eCB gate (kappa=1, eCB=1.2)
or energy_ok=0, multiplication yielded NaN rather than zero. With
no attenuation it yielded +Inf despite being published as a gain.

- Preserve the usual historical calculation when the raw sum is
  representable; explicit closed eCB or optional energy gate returns
  exactly zero.
- For a rare overflowing raw sum, compute each DA/NE contribution
  with the suppressive factors by scaling binary mantissas and
  exponents before addition. This retains a representable attenuated
  answer without Inf*0 or premature underflow; reject an actually
  unrepresentable result. Example same raw coefficients, eCB=.9,
  kappa=1 gives about 4e307, not Inf. No artificial model gain cap.
- Before a *live* physical advance with such extreme coefficients,
  bound the reachable unattenuated sum over current/target tonic
  DA/NE relaxation envelopes. If that sum could exceed finite
  representation, reject before tick/load/pools commit — attenuation
  may itself change during the physical interval. This conservative
  admission only occurs for extreme coefficients above MAX_FLOAT/4;
  large but representable configurations continue to advance.
  It is distinct from the direct read-only attenuated gain calculation.

### Known first positive phase gap must advance time

The previous nominal substep check ignored a shorter *current*
REM/NREM dwell boundary. At current absolute time=1e15, REM dwell one
representable epsilon below its configured end, dt=1ms: baseline
consumed a physical tick and recorded wake transition at exactly the
old absolute time despite a positive elapsed gap. Check the actual
first positive substep including the known current dwell boundary
before any physical write. A representable phase gap still integrates
and emits the proper transition timestamp; expired restored REM
reconciliation remains supported. Scope: the known first positive
gap, not a general all-owner transactional rollback of unexpected
later boundaries.

### Finite pre-tick read receipt

Some planning code reads bundle() before the next physical admission.
Previously a malformed restored ACh/NO/lactate value could be exposed
as NaN in that dictionary although the next advance would reject
the state. Validate finite published numeric observations and direct
f_mod mean energy/pressure. Reward and normal physical advance use
the same read contract. This is not a full alternate-state migration
or validation of all unrelated owners.

## Evidence and computational cost

17 new tests passed; exact old base replay 15 fail and 2 positive
controls pass. Broad relevant native chemistry/previous regression
suite: 330 passed, 2 CUDA skipped, 6 subtests passed. The two positive
controls cover ordinary representable boundary time and large
but representable gain admission. Decimal oracle independent of
the modified divided-difference implementation.

Independent 240 mixed-duration normal transitions, same 16-zonal
physiology/reward/sleep, extended chemistry and receptor queries:
complete serialized telemetry/state byte-identical.
Both SHA256: `92220ed2e23b19a0b2b2991b8cfc98ec8dc1ededbac28aae6ae004b1a994bbd6`.

CPU isolated actual 16-zone advance, 1ms, OMP/MKL threads 2,
10 alternating repetitions x500 calls following 50 warm-ups.
Two measured runs with shared machine load: before final mask
optimization 781.49→958.38us, after it 566.99→861.33us.
Integrity/precision checks have a measurable cost and timings
vary; no speedup, whole-organism or GPU claim. Ordinary path
uses a single small CPU min reduction to determine whether additional
near-gap masks are necessary; exceptional stable expression and
scaled gain products not computed on ordinary cases.

## Quantified native chemical coupling — diagnostic, not native dW

The current global chemistry owner publishes both presynaptic release
`R(e)=1/(1+(e/IC50)^2)` and normalized chemical plasticity
attenuation `Q(e)=max(0,1-kappa*e)` for scalar eCB=e. Other
native factors fixed at ordinary initial values, explicit actual
read-only owner queries give:

| eCB | native p_release | native f_mod/f_mod0 | hypothetical serial product R*Q | elasticity d log(RQ)/d log(e) |
|---|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 0 |
| .16 | .800000 | .888 | .710400 | -.5261 |
| .32 | .500000 | .776 | .388000 | -1.2887 |
| .60 | .221453 | .580 | .128443 | -2.2812 |
| .80 | .137931 | .440 | .060690 | -2.9969 |
| 1.20 | .066390 | .160 | .010622 | -7.1172 |

This product is an **analytical sensitivity diagnostic**, not
the actual weight update: release changes spikes, activity,
eligibility and other nonlinear closed-loop dynamics before
credit arrives. Exact derivation inside the positive gate:
`d log(RQ)/d log(e)=-2*(e/ic)^2/(1+(e/ic)^2)
 -kappa*e/(1-kappa*e)`.
The existing double suppression may compound sharply, particularly
when near gate closure. A zero the organism sees can be caused by
presynaptic inactivity, diminished eligibility, fully suppressed
plasticity, or a mixture; do not infer one from the other.

A future paired exact native-state causal ablation could compare
separate and jointly varied effective release vs plasticity gates
using the *same* prescribed native input prefix, source history,
physical ticks and fixed initial weights. First measure a
nonlearning/rollback trajectory (spike rates, local eligibility,
Mesh route, ATP/ADO, receptor gains and continuation margin), then
an explicitly admitted *single* bounded perturbation/credit
measurement with full state restoration. Report joint interaction
`delta_joint-delta_release-delta_plasticity` for predeclared
state and content endpoints; don't use the hypothetical product
to prescribe a new global release factor. Separate excitatory
and inhibitory target identity and D1/D2 or CB1 contacts if
the actual anatomy exposes that identity. Compare retention and
recovery before any live deployment.

Primary evidence suggests receptor- and pathway-specific
interactions rather than a universal sign:
- [Dopamine modulation of state-dependent endocannabinoid release and LTD in striatum](https://pubmed.ncbi.nlm.nih.gov/16280591/):
  metabotropic receptors, Ca activation and D2 interactions.
- [Dopamine–endocannabinoid interactions mediate spike-timing-dependent potentiation in striatum](https://doi.org/10.1038/s41467-018-06409-5):
  positive/negative plasticity can both emerge, mediated by
  specific receptor and timing conditions.
- [Dopaminergic modulation of eCB-mediated plasticity at PFC GABAergic synapses](https://doi.org/10.1523/JNEUROSCI.0736-10.2010):
  coactivation can depress inhibitory transmission, not simply
  uniformly reduce excitation. The actual modeled cortical
  contact identity is necessary before borrowing this result.
- [Mechanisms for synapse specificity during striatal LTD](https://pmc.ncbi.nlm.nih.gov/articles/PMC6672378/):
  coincident presynaptic activity and CB1 activation matter for
  specificity, rather than one bulk chemical level.
- [Rotter & Diesmann, exact digital simulation of time-invariant linear neuronal systems](https://pubmed.ncbi.nlm.nih.gov/10592015/):
  analytic propagators are useful for separately identified linear
  subdynamics; do not assume nonlinear switching is exact.

No intervention or scientific coupling modification connected here.
