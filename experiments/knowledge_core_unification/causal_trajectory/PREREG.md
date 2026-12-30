# RFC-22 preregistered protocol

Base: multidimensional e6b2d20d6ff68846b574e15449f482e994f4e1d4 (Wave4).
Archived RFC21 operators are prediction-only and never written to a live owner.
Run the original archive verification before judging physical independence.
Exact canonical float64 shape+bytes and near duplicates (maximum absolute
difference <= 1e-8, no learned threshold) are counted across splits.
Duplicate physical episodes across FIT/CAL/HOLD block independent evidence,
even with different documents/source receipts. Single shared initial state
is reported but does not alone imply full-trajectory replay.

New bounded actuator experiment: disposable 2 x 32 MoE, n_in=8, CPU,
three consecutive physical ticks, no learning. First tick only: 4-dimensional
perturbation of the real input, L2 cap .24. Later ticks are identical in all
arms; third is a fixed protected stimulus. Actual mesh activity (first 2
ticks) is the target response, third is the retention proxy. Measure
router_input, tick, anchor, end state and exported-state rollback. Never
write predicted mesh vectors or synapses. Same owner and RNG restored before
and after every arm; identical zero-dose repeat must match exactly.

FIT seeds [2201,2203,2207,2213]; CAL [2221,2227,2237,2239];
HOLD [2243,2251,2267,2269]. The two externally declared actuator labels A/B
are *fixture labels*, not language-derived roles or trusted UKC sources.
Generate independent signed +/- .12 axis responses on FIT; central finite
differences fit a pooled response Jacobian; solve ridge inverse (.02)
towards the FIT empirical response prototypes for A/B; clip to .24.
The two predeclared reference pulses are only sent to the evaluator.
Candidate gets neither CAL/HOLD target nor reference pulse. Freeze candidates
before CAL. No refit on CAL or HOLD. Controls: OFF, exact OFF repeat,
negative of candidate (same norm), wrong-label candidate normalized to
candidate norm (same norm). Reference is a separate matched native arm.
Physical fingerprint audit on OFF and reference trajectories, per label across
splits; any near/exact replay, insufficient source separation, insufficient
independent anchors, or invalid receipt blocks consolidation.

Gate for EACH label and EACH of CAL/HOLD: 4 matched groups, mean candidate
RMSE <= .90 * OFF and <= .95 * min(sham,wrong), nonzero OFF error for every
group, candidate no worse than OFF for every group, protected-tick RMS drift
<= .10 for every group, exact OFF repeat and exact anchor restore. A failed
CAL is never rescued by HOLD. Receipts capture all arms, including negatives.
Even a component PASS is only an experimentally qualified frozen candidate,
not authorization for organism/runtime promotion, acquired language or
synapse consolidation. Native full-owner and source authorization remain
mandatory separate future gates. No thresholds selected from results.
