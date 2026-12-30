# RFC24-S1 — Predictive Event Receptivity / Option Value of Waiting

Separate prospective follow-up, after primary negative gate. Primary actual
run 52654863734 artifact 18200183842, ZIP SHA256
99e047a427c0dea0e23f5e345e4e77453f9bfd7953bbd80ea59ad6c3585d43c5;
raw report SHA in predictive_model.json. Primary: 560 arms, 4480 ticks,
560 exact restorations, heterogeneous 24/24 owner/context baselines; 44/48
reference effects; no semantic qualification. FIT fixed phases 1/2/3/4:
64/0/64/2 of 64 nonzero target-window effects, respectively. A mere binary
readiness predictor cannot distinguish strength of two always-responding
phases. Therefore predict **option value of waiting**, not response probability.

## Model / leakage discipline
Frozen model is fitted only on the 256 primary FIT fixed-phase observations
(four owners x two contexts x 8 signed directions x 4 phases). Data contained
in the primary CAL/HOLD was not used for fitting or threshold selection.
For a matched phase let u=log(1+RMS(Mesh[0:6]-OFF[0:6])/.001).
Offline regression label for phases 1..3: u_now - max(u_later), via matched
trials. Ridge λ=2, intercept penalty .01, standardized pre-step features:
phase indicators, signed axis, local/global refractory-ready fractions,
refractory=1 fractions, prior-spike proxy refr=2 (only after tick 1, never
interpret engineered initial phase as a spike), local/global energy and
signed group readiness. Exact coefficients pinned. Threshold among
-1,-.5,-.25,0,.25,.5 selected by leave-one-FIT-owner-out sum utility, responses
then latency tie-break. Fixed per-axis/sign comparator selected by utility
on all FIT (same data, fixed phase). Frozen threshold -0.25; FIT CV utility
2.209213 vs fixed 2.208500, only a negligible apparent advantage. No GO yet.
Online first score >= frozen threshold, force final tick 4 if none; no future
state, no skipped budget. Model has no runtime authority. Its SHA binds data.

## Fresh test
Four new owners 2489,2503,2521,2531, same engineered native fixture, both
contexts, all 8 signed axes; 64 cases. For each, four separately executed
fixed phases, E6/E10 gates, and actual predictive controller (7 unique
executions; event and fixed may realize same schedule). OFF and repeat
per owner-context. 464 arms expected, 3712 ticks. Verify all exported
state+RNG restores, exact observed router/clock/prefix, pre/post state.
Whenever online control chooses a phase, exact full observed layers and
actual exported final pin must match its separately executed fixed-phase
arm. Every predictive and selected fixed arm must spend exactly .1296
squared-input units. E6/E10 may miss; their counts and costs are reported
separately, not compared as same-budget savings. Offline oracle (best of
the four fixed trials) is a diagnostic ceiling, never an online decision.

## Prospective decision
Require all four independent owner anchors and distinct per-context OFF
Mesh trajectories; predictive mean log utility >=110% of fixed; no more
than four fewer binary responses; at least three owners non-decreased
mean utility and no owner <75% of fixed; max protected drift <=.10 and
mean local positive energy deficit <=.05 in every arm. Report actual
utility, responses, raw RMS, realized phase, cost, spike/source metrics and
each owner. This is purely physical receptive scheduling, no semantic
promotion and no claims of global chemistry/ATP savings/G3/speech.
