# Y310 — fixed-clock, variable-event native forcing prediction

Y287 first fixed phase gate refuses all pairs because late extra events make the three-tick event schedule invalid. Y292 nevertheless reproduces the complete native recurrence bitwise with the observed historical minimal envelope. Test a new **fixed physical-clock** model, not an altered Y287 gate: learn minimum zonal forcing and event mask over all 24 actual target ticks including irregular timing, then run causal native sparse recurrent max competition. Source-disjoint fit12/val8/gaincal8/held8 paired sources unchanged. The model sees only the known target sensory input, cue vector, and actual raw reference state/last reference ACh at tick4. **No held future chemistry, source event timing or target state is supplied to candidate.** Every future step uses last observed reference ACh; mask prediction threshold .5 fixed. Ridge grid {.01,.1,1,10} and source/gain anchors as prior protocols; select by val raw MSE + odd MSE, no held tuning. Controls use same actual input/reference data: shuffled forcing target, mean forcing, pure recurrence, persistence, direct clocked state map, input-only state map. Predicted event flags are not factual witnesses.

Exploratory first owner 22001 (existing 4,256 true ticks; no extra ticks):

| Model | Intermediate raw / odd MSE | Held raw / odd MSE | Held event F1 |
|---|---:|---:|---:|
| Physical forcing | 3.105e−4 / 1.153e−4 | 6.978e−4 / 2.198e−4 | .974 |
| Direct state (same information) | 3.028e−4 / 1.136e−4 | 7.137e−4 / 2.244e−4 | .974 |
| Input-only state | 3.860e−4 / 1.743e−4 | 5.765e−4 / 2.342e−4 | .980 |
| Mean forcing | 4.604e−4 / 2.335e−4 | 6.491e−4 / 3.348e−4 | .980 |

Strict gate fails: require both raw and odd MSE strictly below every matched control on independent intermediate and held, and event F1 at least mean forcing. Independent primal SVD and dual fitted predictions agree on 688,128 coordinates; masks exact between solvers. Historical observed forcing + true ACh oracle has zero error (not offered to candidate). Most informative diagnostic: even **observed forcing + fixed reference ACh** reconstructs gaincal/held raw MSE 1.01e−6/1.04e−6, odd MSE 4.84e−9/6.09e−9, event F1=1/1. In this particular organism the large prediction error primarily comes from missing/incorrect zonal forcing, not small future ACh variation. This does not imply future ACh irrelevant in other physiological regimes.

Before any Y287 seed22003 and 22007 data: freeze same model, ridge grid, inputs, controls and strict gate; no changes to original Y287 phase-refusal protocol. Repeat on the two fresh captures. This is a conditional physical state prediction given known source sensory interaction, not autonomous cue-only factual acquisition or authority. [Measured exploratory owner](exploratory.json).

## Complete fixed cohort
22003 and 22007 independent fixed variable-clock candidates also fail, thus 0/3 strict qualifications. 22007 on intermediate and held physical forcing raw MSE .001227/.000649, odd .000419/.000188; direct input .000987/.000943 raw and .000377/.000127 odd, so physical candidate does not strictly beat all equal-information controls. Observed forcing with fixed reference ACh held raw MSE 1.059e−6 and odd 6.606e−9 (event F1=1); exact observed forcing+actual ACh raw/odd error zero. No inferred future forcing or automatic policy. [22003](seed22003.json) · [22007](seed22007.json).
