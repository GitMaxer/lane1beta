# Wave37 — configuration admission and dimensionless pressure-filter numerics

Base `a18c5f03423eeaf1bc414ccc47d6cdca9fa34d0a`. No default
physiology constants, anatomy, weights, training rule, physical
tick duration, sleep guard or native actuation policy changed.
CPU controlled fixtures only, no G3/GPU/Kaggle/pilot.

## Reproduced integrity defects

**Mutable/restore config:** the prior native constructor validated
ChemistryCfg, but subsequent explicit migration validated only
PhysiologyConfig. Actual baseline on a one-zone organism:

- Mutated/restore `ne_tau=0`: normalize returned `{}`; advance
  raised ZeroDivisionError after tick=1, ATP=.9998000366621856,
  ADO=.000399886688071005 (time remained 0).
- Mutated/restore `ecb_ic50=0`: normalize returned `{}`; advance
  raised receptor ValueError only after tick=1, time=1 and changed
  zonal pools.
- A zero/invalid mutable VLPO/OX/NREM-ACh tau or out-of-range target
  similarly survives a mutation and can fail after a partial write.

Refactor constructor chemistry-config validation into one reusable
read-only rule, with equivalent physiology range validation, before
explicit restore migration and before calculating rates of an advance.
Tests also reject violations of existing cross-phase thresholds.
Configuration errors no longer permit partial tick/pool/ledger changes
or normalized state changes during migration. Valid directly edited
scalar configurations retain ordinary behavior. Runtime chemistry
constants must be real nonnegative finite scalars (not mutable tensor
overrides). Legacy unused ChemistryCfg fields are not activated.

The preceding Wave36 guarded the zonal and phase pools. Wave37 also
checks existing tonic DA/NE/ACh/5HT/cortisol and 2AG state bounds,
finite nonnegative NO, and signed DA trace against its configured
limit before positive advance. Mirrored lactate and unconsumed legacy
axes are not new owners. Valid explicit restore normalization remains
available; a malformed current state is not silently repaired on a
physical tick. This is local owner admission, not a claim that every
external application action or concurrent mutation is transactional.

## Stable, dimensionless coupled pressure-filter evaluation

The native awake linear source with held load has ADO pole r and
pressure pole k. For noncoincident rates the weight on the decaying
ADO offset is

```
Q = k (exp(-r dt) - exp(-k dt))/(k-r)
  = (k/abs(k-r))*exp(-min(k,r) dt)*[-expm1(-abs(k-r)dt)].
```

At coincident rates the limit is x exp(-x), x=k dt.
The old fallback selected coincident treatment by absolute
`abs(k-r)<1e-12`, regardless of dt. Two actual native witnesses:

| held-source fixture | baseline pressure | analytical reference | repaired |
|---|---:|---:|---:|
| ADO0=.5,S0=0, production0, k=1e-13,r=5e-14,dt=1e13, configured single substep | .18393972058572117 | .2386512185411911 | .2386512185411911 |
| ADO0=.5,S0=0, production0, k=1,r≈1+2e-12, dt=1e-8 | 0 | ~4.99999995e-9 | 4.99999995e-9 |

In first case the dimensionless separation is .5; the old
coincident estimate understates pressure by about 23%. In the second,
distinct exponentials round to the same value and erase the physical
offset contribution. Ordinary operation order and historical small-gap
limit are preserved. Exceptional durations/products detect the faulty
absolute approximation or zeroed distinct exponential difference and
evaluate with expm1. If the coincident exponential itself underflows but
the weighted limit is still representable, combine the offset in
log-space before the final narrow rounding (avoid double rounding).
Tests include independent 100-digit Decimal formulas, including
x=750 with ADO0=.5, not a changed scientific pressure model.

## Admission hot path and experimental accounting

The validation memo is private process-local weak owner state, not a
serialized/runtime-tree field. It admits only a **concrete**
OrganismPhysiology with concrete PhysiologyConfig/ChemistryCfg
dataclasses whose stored values are all immutable builtin floats/ints.
It compares the two config *objects* and every stored key/value
*identity*, not permissive numeric equality (e.g. a tensor could
otherwise masquerade as an equal float). Fresh restore forces full
validation. Changed config fields/objects, custom objects or subclasses
revalidate. Tests mutate a previously admitted config, replace an
equal-valued scalar with a tensor and replace the whole config; no
stale admission is reused. No new checkpoint attribute.

Observed isolated CPU config validation median 35.84us without memo,
20.32us with memo, about 43% less work in unchanged case. Full isolated
16-zone 1ms advance on shared host ranged from 660.37→780.67us for
first validation implementation, to 405.77→392.81us for the optimized
case (10 alternating reps x500 calls, 50 warm-ups, OMP/MKL threads2).
Absolute machine timing varies; no reliable whole-advance speedup,
end-to-end or GPU performance claim.

Independent 240 mixed-duration normal transitions, 16 zones, 0.1/1/10/100ms,
per-zone loads/Ca, rewards, sleep requests, extended chemistry and
receptor queries: complete telemetry and scalar state was byte-identical.
Both SHA256 `92220ed2e23b19a0b2b2991b8cfc98ec8dc1ededbac28aae6ae004b1a994bbd6`.

New 24 cases pass; exact baseline 22 fail and 2 controls pass
(21 behavioral regression failures, one new memo-presence test absent).
Final relevant union 313 passed, 2 CUDA skipped, 6 subtests passed,
including prior Waves30–36 chemistry, native physiology, integrated
volume H2S, and restore migration. No new default mechanism.

## Offline phase-boundary convergence and possible scientific next arm

A near-threshold, valid one-zone awake physiology fixture
ATP=.8, ADO=.9, pressure=.9, VLPO=.595, OX=.14; held load=.8 for
100ms in a single ordinary owner advance, zero other drive.
Only internal max subdivision differs:

| max substep (ms) | natural NREM transition timestamp (ms) | final ACh | final ATP | final pressure |
|---|---:|---:|---:|---:|
| 10 | 10 | .27682072 | .79666277 | .84758531 |
| 5 | 5 | .27128723 | .79697747 | .84476680 |
| 2.5 | 5 | .27128848 | .79697747 | .84476680 |
| 1.25 | 3.75 | .26994256 | .79705587 | .84406342 |
| .625 | 3.75 | .26994264 | .79705587 | .84406342 |
| .3125 | 3.75 | .26994266 | .79705587 | .84406342 |

Thus even when the physical linear pools are integrated analytically
within each held phase, the nonlinear guard timestamp and subsequent
NREM-specific chemistry depend on internal step resolution (6.25ms
coarse/fine difference in this fixture). This does **not** show current
1ms native calls have the same delay, nor does it justify changing
physical clock calibration.

A possible independent research arm is deterministic event-localized
internal chemistry integration: bracket simultaneous sleep/wake guard
crossings using chemistry state only, compare coarse against two
half-substeps near guard surfaces, localize the first event within
an explicit time tolerance, commit one transition and integrate the
remaining held interval in the new phase. Keep the externally owned
physical tick, prior observation provenance, spike/mesh and plasticity
clock unchanged; trial substeps must not leak callbacks, event ledger,
or chemistry rewards. Nonmonotone guard trajectories can cross and
return between endpoints, so endpoint bisection alone is not generally
sufficient; measure missed crossings against a fine reference and
report work overhead. No new regulation activated.

Primary sources for these two distinct numerical/modeling questions:
- [Rotter & Diesmann, Exact digital simulation of time-invariant linear systems with applications to neuronal modeling (1999)](https://pubmed.ncbi.nlm.nih.gov/10592015/):
  exact discrete propagators for linear submodules, not proof that
  nonlinear switching is exact.
- [Phillips & Robinson, A quantitative physiology-based sleep-wake model (2007)](https://doi.org/10.1177/0748730406297512):
  mutual inhibition and physiologically constrained hysteresis.
- [A physiologically based model of orexinergic stabilization of sleep and wake (2014)](https://doi.org/10.1371/journal.pone.0091982):
  orexin, mutual inhibition and homeostatic/circadian drives can alter
  stability and threshold crossings. Their calibrated model is not
  the Lane1 compressed physical-time constants.

A paired exact-state fixture should evaluate guard-time error,
event-order integrity, ATP/ADO mass trajectories, ACh/NMDA recovery,
native sleep replay opportunities, and actual wall-clock overhead,
before selecting any adaptive-step policy. Do not equate this CPU
numerical evidence with improved language generation.
