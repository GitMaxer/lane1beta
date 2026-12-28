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

## Observed native result (2026-12-28)

Source commit [`6bd3294`](https://github.com/GitMaxer/lane1beta/commit/6bd329419b60f95df5b5a8f756c88ba1f81b8f66),
[Tests run #545](https://github.com/GitMaxer/lane1beta/actions/runs/52293128395),
[raw artifact](https://github.com/GitMaxer/lane1beta/actions/runs/52293128395/artifacts/18048193099).
The dedicated native test and artifact upload succeeded. This is a tiny
native fixture, not checkpoint transfer. Base joint acquisition took 72
physical ticks, the eight isolated factorial lessons 80, repeated teacher
lessons 128, and four retention waits 32 (312 total); prompt-only evaluation
executed another 750 ticks. The exact source and learned branches restored.

### Factorial: a useful negative result

All four arms had identical query/search rows, input/score hashes, native
loss and target prediction on each pinned case. Query 1 recovered DHT id 0
at prep tick 5 (score 0.3379), and query 2 missed in all four arms. The
observed DG→CA3 weights stayed identical even with prep plasticity enabled.
Thus neither factor explains direct retrieval on this learned state; the
original joint-training vs learned-anchor distinction remains unresolved.
Reward timing did change actual Mesh plasticity, not prediction:

| Pinned case | Pre-update NLL | Mesh update norm, reward before | Mesh update norm, reward after |
|---|---:|---:|---:|
| Agent onset | 2.769686699 | 0.000122218073 | 0.000122789075 |
| Person onset | 2.865282774 | 0.000062620544 | 0.000062912899 |

Projector delta norms were unchanged within each case; the final full
weight fingerprints grouped by reward timing, not by prep-plasticity flag.
This does not isolate a particular neurotransmitter or explain the earlier
misses. Keep both factors independently observable.

### Sequential teaching: acquired onset, not full answer

Both arms used 64 physical lesson ticks, scored five of six teacher targets,
and admitted five real replay rows. Contrast applied only at the first
lesson (fraction 0.15); subsequent retrieval missed the verified-next gate.
In round 2 (zero-based round index 1), all four free prompts had unavailable
first events in both arms. One third-round teacher event also remained
unscored. The lower observed teacher NLL is not a matched complete-sequence
loss or proof of recovery at every round.

| Stage | Native exact onset (two train prompts) | Contrast exact onset | Exact full answers (either arm) |
|---|---:|---:|---:|
| Base learned state | 0/2 | 0/2 | 0/2 |
| After round 1 | 2/2 | 2/2 | 0/2 (one unavailable) |
| After round 2 | both unavailable | both unavailable | both unavailable |
| After round 3 | 2/2 | 2/2 | 0/2 |
| After matched awake hold | 2/2 | 2/2 | 0/2 |
| After natural sleep cycle | 2/2 | 2/2 | 0/2 |

Final free generation began with the correct `Agent` / `Person` onsets,
but repeatedly emitted those content tokens rather than the intended full
answer and learned EOS. Protected prompts were never exactly correct even
at baseline; their retention rate remains null. Neither arm had any exact
full-answer acquisition. Contrast changed the weights and slightly lowered
observed NLL on the following scored lessons but did not change exact or
onset accuracy in this panel.

### Native consolidation, not yet a sleep-specific recall gain

Each requested sleep branch entered NREM, naturally transitioned to REM,
then naturally woke; native elapsed phase ticks were NREM 2, REM 2, awake
4. The matched controls stayed awake all 8 ticks, with no replay. Both
sleep branches attempted two real cortical replay events, queue 21 → 19;
positive located tagged weight transfer was 0.002707553591 L1 (native,
274 matching synapses) and 0.002620795683 L1 (contrast, 272 matching
synapses). The awake holds left persistent weights unchanged. Both sleep
and awake endpoint outputs were identical within each teaching arm; no
causal recall advantage from sleep is demonstrated. The artifact has tagged
locators but no enabled replay audit; event locators can overlap base
acquisition and repeated onset events, so the exact new replay cohort is
not identified. Do not equate transfer with full-answer retention.

### Next gates

1. Localize the real eventlessness in round 2 (AHP, calcium, ATP and PV/SST
   inhibition) before further increasing learning pressure.
2. Add read-first full-sequence credit, including context-conditioned
   continuation and genuine EOS teaching; compare to the onset-only control
   at a matched physical budget, with no EOS suppression.
3. Add a pre-qualified protected panel with genuinely acquired exact
   responses and trace source-unique replay admissions to consumption;
   measure multiple naturally completed cycles and long-delay retention.
4. Require more seeds and actual checkpoint transfer before any live
   policy change. No checkpoint is promoted by Wave53.
