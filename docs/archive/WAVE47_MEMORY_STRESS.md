# Wave47 — Memory Stress & Evolution

Diagnostic only. Wave46 normal/default runtime, transfer law and priorities
are unchanged. No candidate installed, master/checkpoint overwritten or
automatic promotion. Full trained checkpoint unavailable in this run.

## Sequential native pressure protocol

`tools.probes.memory_stress.run_stress_experiment`: 2–4 operator-pinned
ordered train stages, each at least 2 keys, disjoint connected families,
total <=16 pairs / <=128 scored positions. Entire compiled corpus and
tokenizer digest verified, no dev/reserve/independent protected training.
Same declared order, capacity, awake native trainer and fixed sleep ticks
in no-replay, priority, balanced, resilient, homeostatic arms. Actual
learning uses native spiking + hippocampus. Unlike Wave46, every stage
trains a different block before its own NREM/REM/wake cycle. Wave indices
continue across stages. Initial pre-sleep native trainable owner hash,
credit receipts and tick count must match. Later hashes/receipts may
diverge because earlier sleep policies differ; record (don't hide) this
and require matched physical training tick budgets.

Protected exact free recall baseline, after every awake training block
and after each naturally completed sleep; full trace of earlier
trained-task recall before/after each block and after sleep, including
actual responses, committed EOS, unavailable, previously acquired and
earlier tasks. Forgetting = previously observed correct then incorrect;
unavailable is censored, not a counted loss or retention. First observed
protected loss remains visible even after recovery. Missing intermediate protected observations or missing candidate
acquired recall cannot yield a positive screen; acquired-task losses are
reported separately. No panel answer ever
steers the trainer, selector or threshold. Independent protected panel
is separate from descriptive train-task recall. Never equate absence of
known baseline items to successful protection. Incomplete phase/score/
budget/intervention/queue/audit evidence cannot authorize a positive
screen. Exact anchor rollback after each trajectory, no forced wake.

## Preregistered native diagnostic suite

Two measurements run in CI with JSON artifact and compact printed
observations (including negative results):
1. Tiny native Flat from test_trace_first_trainer, explicit synthetic
   32-token codec/VSA, two disjoint connected family stages (2 keys each),
   capacity 2, 5 arms, 8 physical sleep ticks per stage. Short configured
   NREM=3 ms, REM=2 ms; native phase transitions, no forced wake.
   No artificial tag seeding for this experiment. Two independent
   protected prompts must actually decode correctly before retention
   can be measured. Native trainable hashes, scored receipts and
   actual free answers retained in JSON.
2. Causal local energy challenge: seeds 4701, 4702, 4703, matched
   pre-intervention local queue/weight/tag digest; two policy arms
   (resilient/homeostatic) x two ATP schedules; 4 NREM ticks in each of
   two windows. Initial ATP .05 vs .95, both externally reset to .95
   for window 2, Ado zero at the same boundaries; no forced phase.
   Synthetic tagged cue fixture, actual native eligibility, transfer,
   queue and capture audit. No reseeding between windows. This tests
   causation of the added veto and recovery under controlled ATP reset,
   not natural energy recovery or semantic learned memory.

The report artifact `wave47-native-memory-stress` stores both JSON files.
Values are real measured fixture outputs, not calibrated full organism
performance. Full trained checkpoint, normal-duration long sleep,
independent learned baseline and GPU remain required for a quality claim.
AGENTS.md resource and master checkpoint restrictions apply.
