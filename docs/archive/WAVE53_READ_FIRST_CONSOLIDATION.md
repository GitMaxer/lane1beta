# Wave53 — Read-First Consolidation & Retention

**Status: experimental, no checkpoint promotion or automatic policy selection.**

Wave52's fixed read-first rehearsal obtained a genuine direct hippocampal
receipt on one of two pre-pinned role queries. In the matched contrast arm,
its native error redistribution preserved target credit and total negative
mass; ordinary joint training had no episodic context on its scored tokens.
That qualification did not establish free generation or retention.

## Independent causal factors

`run_context_learning(..., disposable=True, compare_read_first=True)` starts
with the same fixed Wave52 role preparation, two rounds of joint native
spiking/hippocampal/dendritic training and a pinned contrastive corpus/panel.
From the exact learned state, each onset receives four isolated lessons:

| Arm | Native teacher reward | Hippocampal query plasticity |
|---|---|---|
| reward_before_plastic | before query | on |
| reward_before_read | before query | off |
| reward_after_plastic | after query | on |
| reward_after_read | after query | off |

Both factors use the same physical fixed theta preparation and native
SLL first-token prediction. Contrast is disabled in this factorial; passive
eligibility is measured from the real vote and retrieval receipt. Record
query receipt, DG→CA3 weight fingerprints, predicted token, NLL, weight
changes and actual admitted ticks. Reward timing is a manipulation, not an
assertion that dopamine alone explains differences. The observed DG→CA3
fingerprint is not an inventory of all transient hippocampal states.

## Repetition and retention

Two exact-before-image arms repeat only the first content-token lesson for
both pre-pinned prompts, three rounds, native CE versus qualified Wave52
contrast. In both, read before reward, disable hippocampal plasticity in
query and token window, and never store a new language episode. Native
`record_credit` admits the actual current scored event to cortical replay;
record whether a new real queue row appeared. No synthetic episode, score,
reward, spike, replay admission, decoder mask or forced read is introduced.
The existing native error law still requires verified direct recall and
conserves target credit and negative mass.

Evaluate prompt-only greedy beam (no ngrams, no active inference, no
adaptation), including strict full answer + learned EOS, actual first
committed event and protected cases after every round. A correct onset is
not a correct full answer. No prior exact recall means retention rate is
undefined, not 100%. Never select or fit using protected references.

From each post-repetition state, compare exactly eight actual zero-cue
physical ticks with and without a sleep request, then evaluate only if
awake. Native phase transitions, elapsed ticks, replay attempts, queue
counts, tag-transfer and audit telemetry are recorded. An incomplete natural
NREM→REM→awake cycle or a spontaneously sleeping awake control is explicitly
invalid for a matched sleep comparison. No forced wake. Before-image hashes
are checked after each nested branch and at the original anchor. The hard
physical training budget counts base acquisition, all teacher trials and all
retention waits; prompt-only evaluation has a separate executed-tick budget.

## Verification

CI runs `tests/test_wave53_native_read_first_consolidation.py` with the
existing deterministic tiny Flat and reversible synthetic codec. Natural
(non -80 mV engineered) thresholds; phase-duration parameters are explicitly
shortened as in Wave46. JSON `wave53-native-read-first-retention` is an actual
native diagnostic artifact, not proof on a real trained Lane1 checkpoint.
Pure accounting tests cover missing evidence, onset/exact distinction and
non-vacuous retention. Default model behavior is unchanged.

The initial experiment is deliberately bounded to two train and two
protected cases and one short cycle per arm. Full-sequence teaching,
longitudinal retention, genuinely acquired protected knowledge, real
checkpoint transfer and more seeds remain independent follow-up gates.
