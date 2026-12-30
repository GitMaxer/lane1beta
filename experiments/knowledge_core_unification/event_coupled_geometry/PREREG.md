# RFC24 — Event-Coupled Semantic Geometry & Contextual Causal Separation
**Pre-result protocol.** Research-only, additive standalone implementation on
Wave4; no imports from unmerged RFC21–23, no runtime, trainer, readout or
tokenizer modifications.

## Hypotheses
H1: heterogeneous, non-saturated local refractory/energy states provide
causally useful event windows beyond the synchronized RFC23 fixture.
H2: a role-conditioned geometry of *observed* pulse-induced Mesh trajectories,
with joint distinct-axis assignment and same-budget role/context swaps, allows
counterfactual separation that independent greedy assignment need not supply.
H3: online readiness improves matched-budget predictive fit versus a
FIT-selected fixed-phase controller. H2 does not entail H3.

## Frozen protocol
12 fresh CPU MoE owners, 2 columns x 32, input width 8, distinct FIT/CAL/HOLD
sets of four; two predeclared contexts share each owner anchor. Eight
physical ticks each, first four admit exactly one pulse, final two protected.
The two contexts have contrasting input biases and a common final probe.
Engineering: FF gains uniform .65..5.25 in disjoint groups of eight cells per
input axis per column; c_m=.25, stochastic=False; zero dendritic contacts,
preserve initialized recurrent/feedback and Mesh paths; two warm-up steps,
then seed-dependent refractory 0/1/2 and +/-4 mV initial theta/theta_base
offset. No state modifications inside an intervention arm except normal step.
Not a learned linguistic representation or full organism.

Readiness counts the 16 mapped cells (8 x 2 columns) with refr<=0 and local
energy>=.72 *before* each tick. Event candidates E:i:s:k: four axes, two signs,
count threshold 6/10; fixed F:i:s:t: same axes/signs, 1..4. Equal squared input
dose .36^2=.1296 if fired; never make up a miss or call abstention a saving.
Separate reference R uses fixed mixtures .96 main-axis + .28 next-axis, count
8. Reference roles A/B use axes 0/2 in c0, 2/0 in c1 (external fixture labels,
not discovered semantic roles). Explicit reference changes the actual input;
never inject a desired Mesh output. No future measurements enter the policy.
Each context/owner: OFF/repeated OFF, both reference arms; all 48 candidates
only on FIT. Joint E and F: search different axes, prioritize strict FIT gate,
then fixed loss (mean own error + .25 worst + .25 alignment loss + .25
contrast shortfall; invalid receipts penalized); tie deterministic by key.
Independent greedy ablation: each role chooses lowest mean own relative error.
Freeze policy SHA before CAL/HOLD; collect only selected arms including
swapped-context choices. Wrong role is same-budget pair swap (no hidden
additional inference). Wrong context executes the other context's frozen
programs on the current context's identical anchor and current input.
No CAL/HOLD fitting. Report diagnostic best pair even if no FIT gate passes.

## Evidence contract
Restore exported MoE + torch/Python/NumPy RNG pin exactly for every arm.
Observe actual router input, clock, gating, afferents, spikes, Mesh and
categorical final source, local soma/basal/apical, adaptive theta, refractory,
FF current, local energy, calcium, adenosine. Exact pre/post continuity of
refractory and energy; all unactuated prefix layers equal OFF. No claim that
the adaptive theta field is the effective chemically modulated comparator.
No externally owned organism chemistry; only observed local fields.
12 distinct owner pins and 12 distinct OFF Mesh trajectories per context.
Heterogeneity: >=2 partial-spike ticks and different per-group readiness in
every owner/context. Report actual quantities even if fails.

## Decision
For each role/context/split four owners: all selected/reference pulses
executed, own RMS error normalized by OFF-to-reference RMS (nonzero)
mean <=.90, each <=1, mean swapped-role error minus own >=.10 for BOTH roles;
>=3/4 nonzero effects per role & pair separation; mean separation/reference
separation >=.25, mean signed cosine >=.25; max last-two-tick drift <=.10,
local mean positive energy deficit <=.05. Reject zero reference or contrast;
never convert to a success by epsilon division. Context additionally requires
mean wrong-context error minus own >=.10 for both roles with equal budget.
Fixture qualification requires FIT, CAL, HOLD and independence/heterogeneity.
Event advantage additionally requires qualified event context and <=95% of
fixed own mean on every CAL/HOLD context, same realized cost. Negative results
are scientifically valid. Source labels are native Mesh winner categories,
not linguistic source authority; no native G3, GPU, speech, ATP savings or
runtime promotion is claimed. Unit-test synthetic controls separate from
actual receipts.
