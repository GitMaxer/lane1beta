# State-carrier follow-up protocol (lab only)

## Purpose

The paired 0/4/12-tick experiment changes some fixed-W choices, but it does not
identify a transmitter or a single physiological carrier. This follow-up adds
read-only telemetry to an otherwise unchanged disposable run. It is not a
production patch and does not change any equations, thresholds, or state.

## Capture contract

For every prompt, record `state_carrier_snapshot.snapshot(core)` immediately
after identical native preparation and after each permitted physical tick.
Keep the existing selected-source event, spike, membrane, refractory, chemistry
tick, feature, and decoder records. Use `compare(before, after)` only as a compact
summary; retain each tick's raw runner trace and source hashes.

Fields include FF/FB/REC `u_syn`, `stp_gain`, and the read-only effective
synaptic matrix summary `(w_slow + w_fast) * mask * u_syn * stp_gain`; astrocyte Ca and its `theta_ca`
parameters; dendritic branch voltage, plateau state and `theta_ca`; pyramidal
membrane/refractory/energy/calcium state; per-zone `_vol_eject`; and all scalar
`ChemState` fields. The snapshot reports shape, range, mean, L2 norm and SHA-256
for arrays. It never writes to those objects.

## Paired protocol

1. Reuse an already approved, matched seed/query/head plan; do not choose seeds
   based on results. Capture 0 and 12 extra zero-sensory ticks after identical
   preparation, with fixed learned/structural weights and the same locked W.
2. Record pre-intervention and every added tick, including actual chemistry tick
   and RNG provenance. Preserve all prior resource gates and existing markers.
3. If testing common downstream noise, restore only the RNG streams to a
   predeclared common continuation state after the state ticks. Do not reset or
   clamp membrane, chemistry, refractory, `u_syn`, astrocyte, or any other
   physiological state. Label this as RNG control, not a pure mediator test.
4. Score identical teacher-forced targets and genuine free generation. Require
   same preparation, learned-weight hashes, topology, train-only head, vocabulary
   and protected independent rescoring. Report event availability separately
   from correctness and exact sequence completion.

## Interpretation gate

A changed carrier is correlation with the state treatment. Do not call it causal
or change production based on its correlation with correctness. Any future
carrier-specific manipulation requires a separately approved causal protocol;
this candidate deliberately has no state-writing API. No transmitter, wait
duration, event quota, or readiness threshold is accepted by the current data.

## Current evidence that motivates this follow-up

Across four new seeds, 59 common fresh teacher-forced positions changed by +1
correct item at 4 ticks (6 gains/5 losses; paired mean ΔNLL −0.0134) and +4 at
12 ticks (10 gains/6 losses; paired mean ΔNLL +0.0070). Per-seed directions were
mixed. Free generation had 0/16 exact sequences at 0, 4 and 12 ticks; first-token
correctness was 1/16, 1/16 and 2/16. Thus the current treatment can alter scores,
but it does not provide stable speech.
