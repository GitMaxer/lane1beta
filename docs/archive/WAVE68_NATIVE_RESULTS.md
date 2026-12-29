# Wave68 — native autonomous aging results

**Outcome:** both fixed seeds passed 65 native/kernel contracts and one
native experiment each. No evidence of recall superiority or release
authorization. Tested commit `28eb67b91648fd15f4cb0769337bc68d5376232a`.
[Actions run 52491117384](https://github.com/GitMaxer/lane1beta/actions/runs/52491117384).
Primary job 162389228401 (290.94 s experiment), replication 162389227915
(231.81 s experiment). Downloaded ZIP SHA-256 verified against Actions:

| Artifact | ID | SHA-256 |
|---|---:|---|
| wave68-native-primary | 18133340477 | 4433f79f4fa9c2ff5f4baa6600ac0c66103af8d5fde7665f9d5a517666b130ae |
| wave68-native-replication | 18132132418 | d6c35f35c1bb6cf912d15c903b4836fa84a4d51fa01deaadc281c6703b66db80 |

JSON paths: `arms.fixed.retention_aging.experiment.capacity_branches.paced_post_specificity.aging_factorial`
and `learning_arms.residual_observe.awake_hold.aging_factorial` under the same
experiment. Physical ticks 3632 per seed; speculative executed ticks
7692/8476. All six 512-tick holds per seed remained awake, no additional
replay, exact rollback, matched anchor; each had 1024 FF native-clock
receipts (512 × 2 columns). Every authorized FF clock was applied in aging
arms, zero in stock. No protected weight, tag or eligibility violations;
native rates 0.9995 fast, 0.999998 slow per ms.

| Observed delta (L1) / matched support | Primary | Replication |
|---|---:|---:|
| Awake control fast intact aging | -5.412734099 | -6.942573959 |
| Awake control slow intact aging | -2.043042571 | -2.076980262 |
| Specificity fast intact aging | -5.384694237 | -6.918094570 |
| Specificity slow intact aging | -2.043182612 | -2.077080406 |
| Paired contacts | 314 | 292 |
| Paired initial slow L1 difference | 0.124116067 | 0.108355645 |
| Paired initial fast L1 difference | 0.124116066 | 0.108355646 |
| Stock after 512 ticks native sum difference | 1.862645e-9 | 1.862645e-9 |
| Stock after 512 ticks effective difference | 0 | 0 |
| Aged after 512 ticks native sum difference | 0.027899693 | 0.024379320 |
| Aged after 512 ticks effective difference | 0.041849519 | 0.036568223 |
| Aged post-wait sum contacts changed | 304 | 287 |
| Aged post-wait effective contacts changed | 301 | 285 |
| Mass interaction: sum (intact minus reversed abs L1 difference-of-differences) | 0.027899691 | 0.024379321 |
| Mass interaction: effective | 0.041849519 | 0.036568223 |

Physical consolidation now makes a previously canceled native dose
distinguishable. Note that the observed effective dose includes native
resource/STP conditions after the wait; it is not raw reservoir mass.
All six arms per seed retained 2/4 train exact and 0/6 protected exact.
Different awake/sleep histories are descriptive only.

## Remaining bottleneck

Across seed-specific paired intact-vs-reversed comparisons (repeated
observations, not independent samples):

| Paired readout boundary | Stock | Autonomous FF aging |
|---|---:|---:|
| Actual FF drive different | 1/296 | 296/296 |
| Pre-background AMPA different | 1/296 | 296/296 |
| Tracked effective drive weight different | 79/296 | 296/296 |
| Raw eventful native logits different | 0/63 | 1/63 |
| Reference-compatible native margin different | 0/39 | 1/39 |
| Committed decision different | 0/64 | 0/64 |
| Response different | 0/20 | 0/20 |

One eventful raw-score comparison unavailable in replication, and 25
reference-compatible margin rows unavailable. The single aged paired
margin difference was a decrease in the intact condition (primary).
Global age vs stock intact specificity: 58/63 raw-score rows changed,
20/39 comparable margins changed, 0/64 decisions changed. Awake-hold
age vs stock (no replay) changed 57/61 comparable raw-score rows and
29/40 margins, but no decision changed. Aging alone therefore affects
native dynamics without demonstrated quality benefit.

The drive-to-score attenuation is established; its exact cellular boundary
is not yet established. Wave69 will record actual native pre-latch hard
comparator inputs and emitted cells, and test fixed, input-driven
readout-only afferent gain against a matched uniform-gain comparator.
No stronger consolidation dose, target-conditioned selection, or deployed
aging/gain policy is warranted from these results.
