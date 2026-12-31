# VSA 2.0 Stage 7 — Event-Aligned Native Composition & Evidence-Gated Relational Credit

## Problem and boundary

Stage 5 actual Flat CI executed successfully but semantic qualification was
negative: 0/64 independent apical readouts qualified; the detached 256/512D
codec parity was 64/64 each, not semantic readout quality. Stage 6 introduced
versioned ordered factorial composition; its synthetic results do not prove
physical transfer. Stage 6 contracts passed; its native job was still queued
when Stage 7 was developed.

Stage 7 is research-only. Semantic identity, chart dimensions and the
256D/512D HKB representation do not change. No checkpoint, no core weight,
no memory, no production decoder or native plasticity is modified. It is not
a proof of unrestricted semantic composition or speech.

## 1. Physical event receipt

A scope binds the exact runtime identity, operator revision hash, origin,
regime/gain/horizon, zone count and physical cell count. An acquisition binds
scope, source receipt, group, state receipt, arm, exact 64D cue and contiguous
physical event frames. Native adapter uses the existing Flat
`evaluation_context(strict_content=True)` and the complete
`_single_tick_cortical_step` pathway, single thread, fresh 2x128 organism.

At tick t, let s(t,j) be the actual final MESH source tag for cell j
(`mesh_final_source`, NOT raw winner proposal). Let m(t,j) be its actual
MESH activity. Read:

    Y[t,z,j] = m[t,j]  if s[t,j] == z and z is active with actual source spikes
               0      otherwise

Recurrent-only (-2) and no-source (-1) signals receive no zone credit.
Zero activity and a final tag without same-tick source spikes also do not
qualify. No fallback from final sources to raw proposal metadata.

For fixed-state arms, use exact physical tick IDs and the same phase,
active route and nonempty final source-zone set. No first-spike realignment.
Require at least two matching ticks and >= 50% coverage of the union of
observed event ticks. Baseline repeat must reproduce full-window routing,
source IDs/spike counts and response within 1% relative error, including
events outside the aligned interval. Missing evidence is a refusal.

## 2. Interaction attribution and calibration

One acquisition group is a complete ordered 2x2 factorial (00,01,10,11)
and an exact repeated 00 cue. Group and receipt IDs cannot leak across
fit/calibration/held. For each admitted aligned event:

    E[t,z,j] = Y11 - Y10 - Y01 + Y00
    mass[z] = ||E[:,z,:]||_F / sum_z ||E[:,z,:]||_F

Require relative interaction strength >= .05 and >=5x repeat residual.
Fit selects zone direction/mass support; >=80% fit consistency, >=15%
source mass for a zone, >=8 observed fit groups. Calibration requires >=12
admitted independent groups, >=50% coverage, cosine >=.8 on each selected
zone, exact one-sided 95% binomial upper risk <=.25. Held candidate reports
only admitted source zones. The denominator is groups, not events/cells.

This is source-resolved interaction attribution under controlled input
interventions, NOT proof of a zone's necessity or that an association is
true in the external world. Recurrence, physiology and routing can mediate
effects. A general zone-lesion intervention is not conducted here. Source
receipt authenticity/independence is a trusted acquisition boundary.

## 3. Residual-verified local cue correction

For a qualified same-scope gate, independently acquire candidate baseline,
observed target, repeat, and +/- probes on 1..8 orthonormal cue directions.
Require all event-union ticks aligned, including protected source zones.
The Jacobians are measured finite differences in actual event/cell axes:

    J = (Y(x+h*d) - Y(x-h*d))/(2*h)
    J_T = target-zone rows; J_P = all non-admitted-zone rows
    N = null(J_P)
    a = N argmin_b ||r - J_T N b||_2

Bound the step in actual 64D cue norm by min(trust radius, measured probe
steps), not mathematical 256/512D width. Default radius .15, hard maximum
.25. Refuse unobserved protected response, no explicit protected partition,
rank/response infeasibility or predicted reduction <20%.

A plan has zero write authority. Recompute it from its probe receipts, then
reacquire baseline, target, repeat and exact proposed cue with fresh source
IDs, same state/scope and fixed complete event support. Require measured
target error <=80% baseline and measured protected change <=1% baseline
protected norm (floor 1e-8), repeat consistency and original replay parity.
Any changed event support is refused. Verified status remains detached:
it does not apply weights or persist knowledge.

## 4. Native pilot budget and decision

Two fresh CPU seeds (8311,8317), two predeclared gains (unit and gain 4)
and 24 repeated complete ticks per arm. Fit actual Stage 6 stock64 input
operator and use its first predeclared held factorial group. Each regime
acquires four observed arms, exact baseline repeat, raw predicted, raw
role-swapped and zero cue from one strict rollback state. Upper bound
768 physical ticks (32 rollback transactions). Gain 4 is diagnostic,
not standard normalized semantic input. If the Stage 6 operator is
unidentifiable, skip its candidate arms explicitly (do not fabricate one).

Record current source frames, real formal L5 and legacy combined deep-drive
norms, actual ATP/Ado and SLL event features extracted by the exact native
Coincidence SLL over copied physical frames, with matching frame clock IDs.
A partial dependency fingerprint (apical/readout, SLL projector, ATP/Ado,
clocks, phase) plus strict native rollback; not a full checkpoint digest.

One group per seed/gain scope is insufficient for independent native
calibration, even if an event appears. No native correction or write is
authorized by this pilot, and no vocabulary is learned. No production
speech inference, HKB read/write or MESH plasticity is claimed.
Native qualification requires a separately preregistered multi-group
physical panel and protected intervention. CI execution status is not a
semantic gate.

## 5. Synthetic tests

Constructed source-tagged 2-zone worlds, independent nuisance/scales and
partitions; seeds 2100 development, 2101..2103 frozen held. Seven challenge
types: genuine interaction, recurrent-only, latency shift, route shift,
unstable repeat, additive/no interaction and reversed effect.
Correction tests: reachable linear, invisible-to-central-difference
quadratic protected drift, protected nullspace unreachable, changed event
support. This constructed law is deliberately favorable and not a
measurement of Flat learning. Thresholds are research choices, not a
physical metabolic cost model or globally calibrated causal estimator.
