# Wave67 — native compartment and effective readout results

**Outcome:** two-seed native diagnostic passed; no release or demonstrated
recall superiority. Tested commit `ce2fe1d87a7f31a5186bf2513910eea497a3fba4`,
[Actions run 52424350919](https://github.com/GitMaxer/lane1beta/actions/runs/52424350919),
research branch `research/wave41-neurotrust-causal-atlas`. Both logs show
57 kernel/observer tests plus one native experiment passed (58 per seed).
Primary job 162167979002, replication 162167978813. Downloaded ZIP SHA-256
verified against Actions metadata:

| Artifact | ID | SHA-256 |
|---|---:|---|
| wave67-native-primary | 18105485800 | cfd0c94f51a9048c045c847b25a823e8dd486217193bc0b6b5ffba7ac10d7cbd |
| wave67-native-replication | 18105146230 | dfd83b2679845abf9ef8515f3a13a68ee3922bd7e606aada7baebcfb7d7a133d |

Sources: `primary.json` and `replication.json`,
`arms.fixed.compartment_readout.experiment.capacity_branches.paced_post_specificity`,
`cycles[*].compartment_readout`, `delayed.compartment_readout` and
`learning_arms.residual_observe.awake_hold.delayed`. Both runs have 1584
physical experiment ticks, 9686/10750 executed speculative eval ticks,
matched physical cycles and exact outer/endpoint restoration. Four train cases
in two families and six protected cases from disjoint families. Six intact
repeat panels exactly matched. Values below are observed, not simulated.

## Capture and paired endpoint results

| Metric at cycle 6 | Primary 19/20 | Replication 29/30 |
|---|---:|---:|
| Actual strict replay L1 | 0.138392634 | 0.128497552 |
| Actual specificity replay slow L1 | 0.124116067 | 0.108355646 |
| Actual specificity fast L1 | 0.124116066 | 0.108355646 |
| Sum of per-contact signed-pair residual L1 across writes | 6.5193e-9 | 3.7253e-9 |
| Cumulative native rounded sum delta L1 | 1.8626e-9 | 5.5879e-9 |
| Cumulative effective weight delta L1 **at capture** | 0 | 0 |
| Paired nonzero certified contacts | 314 | 292 |
| Mixed-origin contacts | 290 | 286 |
| Final paired-both reversal effective L1 (endpoint) | 0 | 0 |
| Train exact (4) | 2 | 2 |
| Protected exact (6) | 0 | 0 |

All 230/277 first-cycle contacts and 314/292 sixth-cycle contacts had both
compartment certificates, unchanged after the delay. Actual positive slow
transfer is nearly exactly canceled by fast reduction. The native effective
weight changes in zero contacts by the recorded capture-time L1 metric;
tiny rounded sum residuals, later resource modulation and bitwise sensitivity
must not be treated as mathematically identical full trajectories.

Aggregate changes over the two seeds and cycle 1, 6, delayed endpoints
(repeated observations, not independent samples):

| Measured boundary | Slow undo | Fast undo | Both undo |
|---|---:|---:|---:|
| Comparable actual FF drive rows changed | 872/872 | 872/872 | 4/872 |
| Pre-background AMPA hash changed | 872/872 | 872/872 | 3/872 |
| Effective tracked weight hash changed | 872/872 | 872/872 | 154/872 |
| Raw eventful native logits hash changed | 11/166 | 7/166 | 0/166 |
| Reference-compatible native margin changed | 2/111 | 2/111 | 0/111 |
| Committed decision changed | 0/177 | 0/177 | 0/177 |
| Responses changed | 0/60 | 0/60 | 0/60 |

11 raw-score prefix observations and 66 reference-margin prefix observations
were unavailable (event absence and/or off-reference prefix). Even when
single-compartment perturbations affect all matched native FF drives, the
changes rarely reach the decoder's relevant margin and do not alter
selected tokens. Both reversals cancel the current effective dose at the
endpoint, yet tiny floating-rounding differences can surface elsewhere
during later gated readout. Do not equate exact endpoint cancellation to
bitwise drive identity.

First reference-prefix localization: 37 wrong-content argmax, 8 premature
EOS, 5 absent events, 10 reference closure committed, from 60 case-endpoints.
No intervention improves exact recall. Report full raw answers and all
individual denominators in the verified JSON artifacts.

## Native delay reveals a clock-gate coupling

Both delayed arms for both seeds stayed awake for precisely 512 ticks; no
new replay was admitted. Their fast/slow tensor digests matched before
and after for every FF column. Actual L1:

| Seed / delay branch | Before fast | After fast | Before slow | After slow |
|---|---:|---:|---:|---:|
| Primary awake hold | 23.958967471 | 23.958967471 | 2441.077633655 | 2441.077633655 |
| Primary specificity | 23.834851405 | 23.834851405 | 2441.201749721 | 2441.201749721 |
| Replication awake hold | 30.730658793 | 30.730658793 | 2473.127534479 | 2473.127534479 |
| Replication specificity | 30.622303147 | 30.622303147 | 2473.235890123 | 2473.235890123 |

Both matched delayed-awake comparisons retained 2/4 known cases, 0/6
protected exact. Replication specificity lost one protected onset and
had one unavailable train response; no exact advantage. Descriptive only:
sleep and awake histories differ.

The actual code explains why the age dose was zero:
- [integrated.py:1406–1407](https://github.com/GitMaxer/lane1beta/blob/ce2fe1d87a7f31a5186bf2513910eea497a3fba4/ziwago/organism/integrated.py#L1406-L1407)
  makes `plastic` require `training_active`.
- [column.py:1104–1115](https://github.com/GitMaxer/lane1beta/blob/ce2fe1d87a7f31a5186bf2513910eea497a3fba4/ziwago/cortex/column.py#L1104-L1115)
  passes that teaching gate as `decay_weights` at active columns;
  [moe_cortex.py:3290–3302](https://github.com/GitMaxer/lane1beta/blob/ce2fe1d87a7f31a5186bf2513910eea497a3fba4/ziwago/cortex/moe_cortex.py#L3290-L3302)
  does the same for dormant columns.
- [synapse.py:576–602](https://github.com/GitMaxer/lane1beta/blob/ce2fe1d87a7f31a5186bf2513910eea497a3fba4/ziwago/core/synapse.py#L576-L602)
  already has a protected-aware time-dependent two-reservoir law, with
  fast factor 0.9995 and slow cfg.decay. It is not called for these delays
  because `advance_time` respects the closed decay gate.

This is an experimental limitation of the current non-training path, not
evidence that consolidation cannot aid real age-dependent retention.
Do not globally unfreeze speculative evaluation (read-only contracts are
intentional) or raise replay budget. The next controlled protocol separates
durable, explicitly authorized physical awake aging of FF weights from
teaching and from speculative readout. Test the interaction between the
measured replay transfer and actual aging using paired before/after branches
from a common post-sleep state, with a stock and awake-hold control.
