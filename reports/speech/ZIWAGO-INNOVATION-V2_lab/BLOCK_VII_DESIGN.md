# Block VII — State, Structure and Stable Speech

## Actual prior evidence
See review/vi2_seed_archive.json, independently parsed from V1 raw slots
045–048. In ordered_residual+memory_only seed 20263904 generated 0/4 exact
with first event ticks 1,2,1,1; seed 20263905 3/4 with 7,9,6,7. Z/R values
equal, ZT/RT topology different, E/T different. First refr_before fraction 0,
energy near 1 for both. This is descriptive and confounded, not causal.
V1 compared separate random cortical/VSA/encoder initializations and
separately fitted W. Same seed not merely same session ID.

## Innovation W — causal state intervention
Let parameters θ denote frozen synaptic/topological state, x the query,
s the dynamic physiological state, ξ the runtime random stream. Then
generation F_θ(x,s,ξ). A difference across base seeds changes many θ and
perhaps s,ξ. To test state, fix θ,x,ξ,W and change s by actual zero-sensory
physical ticks AFTER the same native preparation. s'=T_0^k(s), k=0,4,12.
Native dynamics continue, no artificial reset. Only matched prefix comparisons
are causal for later tokens. Same W in baseline and intervention. All own
prefix outputs also evaluated, and teacher capture only as diagnostic.
`state_vi2.py`, `compare_state_vi2.py`, `wave_vi2.py` implement these
contracts. A change in quality is evidence of sensitivity to history,
not proof of pure membrane synchronization. State-only intervention cannot
isolate chemistry from STP/recurrence/episodic dynamics without another test.

Constructor axes (`fixture_vi2.py`) isolate MoE, VSA and SLL seed arguments
and restore Python/NumPy/Torch global RNG after each constructor. Verify
actual hashes, not merely seed labels. Post-prep RNG control separate
from state and constructor. OU noise remains off; no claim stochastic
physiology tested. Use crossed seeds with same base and component override,
fit W from same component variant. Do not transplant hidden state across
different topology/coordinates.

## Innovation X — diversity-aware evidence clock
Require >=2 fresh selected event ticks and >=3 distinct active zonal
neuron identities observed on such ticks (not claiming all are selected
winners). Fixed upper bound 17. Baseline first/two/four/fixed17 retained.
A larger number of distinct units can increase information but may add
noise; compare tick-matched baseline and full physical budget, with train
readout and actual free generation. No access to token identity/target/logits.
May stop at cap without meeting diversity; record quota met separately,
never manufacture spikes or reuse old evidence.

## Innovation Y — state-consistent shared decoder
For each matched TRAIN example i, let f_i^0 and f_i^s be actual features
under baseline and state intervention. One existing W, labels y_i centered
one-hot, no new decoder or positional bias. Minimize
  J(W)=Σ_{i,s fresh} ||f_i^s W - y_i||² + λ||W||²
       + γ Σ_{i,s>0 both fresh} ||(f_i^s-f_i^0)W||².
The last term penalizes logit changes across paired states, not all changes.
Use augmentation X'=[X;sqrt(γ)D], Y'=[Y;0], and exact dual ridge
W=X'^T(X'X'^T+λI)^(-1)Y'. gamma=0 is pooled-state control; single-state W
is separate baseline. Same label vocabulary; no target or state selector
at inference. No new logits. TRAIN grouped CV leaves family out in ALL
state arms. gamma∈{0,.1,1,10}, λ∈{.1,.01,.001}; choose worst fold content
then aggregate and NLL. Full fresh TRAIN support and exact matched IDs,
topology and native prep parity required. Verify head reconstructs from
three independently rescored TRAIN captures. The penalty can erase useful
information if content/state directions overlap; compare no-harm to state0,
unconditional exact and first event coverage, not just lower train penalty.
This is supervised lab calibration, not live SLL.learn. Ledger with paired
head disallowed until a distinct provenance/learning test is designed.

## Work budget
V2 only: 240 scientific/16 repair slots, 10h wall, 9h15 work, 45min handoff.
Actual original V1 reports and old design docs retained as history.
All new live routes require protected Windows validation. No production
checkpoint load, no new Torch jobs in architect environment.

## Innovation Z — bounded local state-consensus credit (offline)
`state_credit_vi2.py` computes CE over matched, observed fresh views plus
γ/2 mean ||(f_s-f_0)W||²; analytic gradient; Frobenius and per-view logit
budget with monotone objective backtracking. Finite-difference tested.
Does not read state or labels at inference; no live ledger integration.
Needs actual state pairs, representation/version and margin guard before
use. Do not treat its offline local step as native learning.

## Additional archival development check
`audit_vi2_query_pairs.py` uses four historical V1 TRAIN captures 041–044,
192 positions with leave-family-out folds. This is query variation, NOT
same-input state intervention. Separate heads 101/192, common pooled 89/192,
penalty .1 89/192, 1 88/192, 10 87/192. Mean paired logit distances on
held TRAIN families increased, not decreased, with penalty. Thus no
evidence of generalization benefit from suppressing arbitrary differences;
state consistency remains a falsifiable candidate for actual same-input
pairs, never mix query arms into state training. Source audit JSON retained.
