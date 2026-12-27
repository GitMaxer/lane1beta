# Wave40 — chemistry scalar tails, input admission and exact receipts

Baseline `eaf2911e40064092ed7d88f0cdbca49d07b4c025` (the chemistry code itself
is unchanged from Wave39 `10ab532`). CPU PyTorch 2.6.0; no GPU, G3,
checkpoint, new default wiring or trainer modifications.

## Reproduced defects

1. Native physiology scalar relaxation `v+(target-v)*(-expm1(-dt/tau))`
   cancels at the other end of the interval. With NO=1, no source, tau=1 ms,
   one duration=40 ms substep, actual baseline NO=0, exact `exp(-40)`=
   4.248354255291589e-18. At dt/tau=20 the baseline loses significant
   digits; at ratio750 and initial NO=1e308, even forming the exponential
   first loses a representable product. Shared scalar relaxation now uses
   the historical expm1 expression except when alpha>1-1e-8, where the
   exact complement `target+(v-target)*exp(-ratio)` is stable. If exp itself
   underflows, the product is formed in log scale. Includes the real tiny
   held NO target case and Decimal oracle. No default chemistry constant
   or physical clock policy changes.
2. Scalar legacy ECB logistic difference near Ca=0 loses the source:
   Ca=1e-20, dt=1 ms gives 0 in baseline versus about 1.05765e-23 from the
   independent held-source integral. For `0<Ca<1e-8`, with baseline
   `b=σ(-4)` and `y=expm1(8 Ca)`, evaluate
   `σ(-4+8 Ca)-b=b(1-b)y/(1+b y)`. The ordinary expression and nonpositive
   rectification stay unchanged.
3. Mutated `ht_tau=0` was rejected only after updating DA, NE and ACh;
   a finite string threat in ExtendedChemistry similarly passed the
   `float` precheck and consumed histamine/NPY before failing arithmetic.
   Legacy scalar update now admits real evidence, mutable kinetics, state
   and clocks first, computes all candidate axes and publishes them only
   after finite checks and the same bounds. Extended owner canonicalizes
   real scalar inputs and rejects overflowed ATP_ext/BDNF combined sources
   before advancing any agent. Finite strings and bool drives are not
   treated as measurements; zero-duration legacy behavior is unchanged.
4. Negative restored volume `tau_no=-1000` grew NO from 1 to 2.71828 over
   1000 ms, without source. Both restored field taus now require finite
   positive real values before a positive tick. Concentrations, kernel,
   ejection and batch semantics are otherwise unchanged.
5. Malformed `reward_events="bad"` caused `reward(1)` to write DA-phasic
   .05 before the receipt increment failed. Validate reward/wake/sleep
   counters before any owner mutation; integer subclasses (e.g. NumPy int64
   admitted by the old Integral check) convert to exact Python counts before
   increment rather than wrapping. Receipt tick IDs are Python integers.

## External experimental notes (not integrated)

- Main already has opt-in **H2S→effective D-serine→NMDA**, using previous
  measured zonal occupancy H/(1+H). Do not clamp the actual H2S field to [0,1]
  or enable a second causal pathway by default. To investigate BCM, compare
  separately (a) no intervention, (b) existing NMDA path, (c) zonal
  occupancy-driven `theta_m` shift with the same t-1 receipt and no NMDA
  change, (d) both. The existing BCM coefficient `-0.2*h2s` is an engineering
  hypothesis, not a calibrated physiological effect. Determine direct
  threshold response on identical state, active/inactive zone learning
  credit, warmup corridor, previous knowledge retention, then real-language
  free generation with exact restored native anchor. Do not equate altered
  firing with better learning.
- `ExtendedChemistry.glutamine_replenish_rate()` already returns
  `r(g)=0.6+0.6*g/(g+0.4)`. Its default g=.9 maps to 1.015384615, not one;
  wiring it directly would change resource dynamics even at baseline.
  A *separate opt-in hypothesis* is `r(g)/r(.9)`; at g=0 it is .590909..., at
  g=2 it is 1.083333..., and the baseline is exactly neutral. Test analytic
  `u(t)=1-(1-u0)*exp(-r_norm*t/500)` in isolation, separately from the spend
  event and learning switches. Use a matched baseline/low/high trace with
  exact resource, credit and native output accounting before contemplating
  real wiring. No change to current synaptic resource law in this patch.

## Verification

- All **27** new regression cases failed on baseline (test file copied to
  `/tmp` so pytest could not import candidate sources accidentally). Final
  candidate selected chemistry suite: **366 passed, 2 CUDA skipped**;
  19.10 s wall, no failures.
- 240 identical ordinary steps for each of *actual* OrganismPhysiology
  (8 zones, controlled rewards and sleep), ExtendedChemistry,
  NeuroChemistry incl. ECB, and VolumeTransmission (64-neuron field,
  independent seeded activity/Ca, dt ladder .5/1/2/5/10 ms). All **960**
  exact raw `export_runtime_tree`/`data_sha256` states match unchanged
  Wave39 chemistry; JSON file SHA256
  `42827b38d93e8b137ed7de7800df33a75ab3bc11fc96f36d249d771760e88b98`.
  This is controlled owner-level parity, not full G3 or a native GPU run.
- Timing under concurrent swarm was noisy, so no speed claim. Legacy
  positive updates pay for full candidate preflight; native short scalar
  relaxation keeps the same expm1 expression and no new serialized state.
