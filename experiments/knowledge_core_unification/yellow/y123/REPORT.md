# Y123 nominal wake replay forecast fails event-box robustness
Two independently audited real native paid trajectories:
Y116 seed3491 unconditional debt and newly completed seed3511
current-forecast-approved paid arm, exact 18 source-only current
read features, actual wake W and actual later W-chain. No held
labels enter forecasts. Actual seed3511 matched remaining two
controls still running; current and historical arms independently
audited exact final3/18, wake4/18, pre8/18. No claim of relative
benefit from current gain (current paid, historical abstained).

| Source-only diagnostic | 3491 | 3511 |
|---|---:|---:|
| Full current-gain nominal utility | -.548776 | +.227086 |
| Actual scored positions / 8 | 2 | 8 |
| Actual event-mask historic credit at actual gains | -.119960 | +.233792 |
| Actual frozen W source utility | -2.300264 | -2.988709 |
| Actual current frozen floor losses / crossings | 4 / 4 | 3 / 3 |
| Nominal admissible whole callback subsets / 15 | 0 | 15 |
| Box-robust admissible whole subsets / 15 | 0 | 0 |
| Nominal positive / admissible event subsets / 256 | 27 / 7 | 176 / 160 |

For every one of 15 whole-source subsets on each seed, exact
analytical lower margin over independent event multipliers
[0,1] agrees with minimum of all corresponding event-mask
vertices to <6.2e-16. On 3511 full four-source forecast can
look safe and profitable but its event-box worst utility
-.450451, one positive source floor vulnerable; stress [0,2]
two floor losses. Even every single whole-source pair has
a negative nonempty event subset. This is a conservative
conditional historical-gradient-box certificate: abstain,
not assume future directions equal history. 3491 likewise
none robust. Two focused geometry tests, including adversarial
cancellation and random continuous box samples.

**Actual direction mismatch:** isolate feature z from softmax
error e at realized gains, fixed measured source read Q and
wake W. On 3491 historical actual-gain utility -.119960,
replace only z -> -2.300491; replace only e -> -.119884;
both -2.300265. On 3511 +.233792, replace only z -> -2.991609,
replace only e -> +.234111; both -2.988709. Two-way utility
Shapley decomposition gives feature contribution -2.180456
and -3.224111; error +.000152 and +.001609 respectively.
Actual teacher z cosines .4410–.9469 / .4696–.9024, error
cosines >.99999996 on all10 events. Particularly STOP feature
projection cosines .3296–.7019. Effective native gain
changed across all8 actual events (.05539 to .06628) but
substituting exact realized gains alone still predicts positive
utility on3511. Actual W reconstructed independently:
3511 score/weight effects result frozen utility -2.9887094
within 1e-6 of rank-one factorization. Mean held absolute
weight/read margin effect .20746/.09909, actual read cosine
.96825. Two lost first answers, one recovered in current
paid arm, versus one lost/no recovery in abstaining historical.

Thus the decisive failure is native physical feature direction,
not scalar gain or output gradient. Do not select safe replay
on scalar historical transfer. Source-only refresh / actual
event-time credit protection (Y117, Y122) remain priorities.
No forced events, runtime gate, default or main integration.
