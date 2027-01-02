# GOA-YELLOW: learned resource allocation over cheap navigation continuation

**Negative execution admission.** The previous independently verified continuation eliminated repeated candidate normalization and slot acquisition; this tests whether learning can improve decisions even after that optimization, rather than retesting expensive full navigation restarts.

## Protocol

- Each episode has **three separate owner-scoped navigation intents**, each its own actual pinned HKB Map and query token; shared total logical resource cap1024/2048/4096/8192. These are externally declared synthetic availability tiers, not measured ATP/ADO or physiology. All owner cues rotate across 64 dimensions. FIT/CAL/GATE/HELD 8 disjoint owner groups ×6 episode templates ×4 caps =192 episodes/partition, 576 intents each. Held includes four new explicit collision cases: late active functional clash, same-valued early prefix with late missing knowledge, dense cross-zone duplicates with source constraints, active unregistered candidate. No global geometry or second memory.
- Real incremental NavigationContinuation stages 8 candidate/4 seed,24/8,256/16; each action grants512 or1024 logical units (or remaining cap), preserves exact immutable session and previously independently verified slots; final claimed complete batch independently reverified. Actual step work, global pooled fee and unused resources tracked. No hidden candidate scan, identity or truth from geometry; incomplete/uncertain result remains explicit. Correct alternative recall includes correct unresolved/conflict slot statuses, not facts.
- FIT counterfactual action labels from two predefined strong fixed trajectories (round1024 and short512). For every eligible query/action pair, replay **only that actual query's prior charged continuation history** deterministically in a separate detached FIT session; then execute proposed actual action, measure exact oracle quality gain. Target change = completed exact count +.25×oracle-exact alternative fraction, divided by actual incremental cost including candidate selection overhead. No node count label. Replay/data cost fully recorded; no replay at inference. 13,098 FIT action labels, 1,699 key bins; supported bin must have ≥12 observations from ≥3 independent owner groups. Pre-action features only declared menu size/source flag, actual stage/cursor/verified slot cache, alternatives count/score gap/status, chunk and resource cap. No family labels, source/entity IDs, hidden true answer or unseen coordinates in model. Mean and conservative lower-confidence value per work with explicit stop.
- Controls: one-shot exact HKB navigation equal/short-menu/proportional cap split with redistribution; fixed cheap continuation round512/1024, shortest remaining512/1024, finish-first1024, receipt-count-priority512. Actual selection fees charged to each, model pays bounded lookup/feature work for **both** actions on every active candidate. The earlier uncorrected fee snapshot remains scratch only; corrected final panel charges all active checks and per-action features plus dispatch. CAL chooses strongest complete-first baseline `short512`, learning conservative. Gate requires both complete/partial aggregate and every owner/cap/family subgroup noninferiority plus 2% cost savings; all offline arithmetic is included, but result already fails without training amortization.

## Results (completed exact /576 intents)

| Arm | CAL | GATE | HELD |
|---|---:|---:|---:|
| One-shot equal |220|205|247|
| One-shot short |217|202|251|
| One-shot proportional |195|195|230|
| Round512 |208|198|192|
| Round1024 |197|184|171|
| Short512 (frozen) |245|244|208|
| Short1024 |244|243|209|
| Finish1024 |244|243|209|
| Partial512 |229|193|184|
| Learned mean |193|172|87|
| Learned conservative (frozen) |194|171|85|

GATE frozen short512:244 complete,330.389 equivalent partial recall /4,002 actual oracle-exact alternatives,568,287 work; conservative171 complete,277.066 partial /3,488 alternatives,577,222 work. Selector fee15,912→164,396, model stops43 episodes. Every cap and owner group regresses. Late collision family33→2 complete. Novel HELD frozen short512 208 complete /365.194 partial /3,481 alternatives,563,337 work vs learned85 /282.274 /2,954,573,499 work. Retrospective one-shot short is especially strong held:251 complete,364.589 partial,436,117 work; this is a distribution-shift diagnostic, not a held-tuned deployment selection. Unattempted queries counted (GATE111 control vs100 learned; held109 vs117). No unsafe positives, cap overruns or identity/native claims.

FIT data-generation/replay costs14,635,829 logical units, fit aggregation392,940. Even ignoring them, learned loses quality and work. A coefficient model's per-action inference cost now dominates cheap verified continuation; completing a latent difficult query can require non-myopic future gains, and an observed high marginal partial recall is not a guarantee of correct complete closure. Stop/cost estimates do not transfer to held collision families. **No activation of learned route or automatic stop.** Retain deterministic explicit multi-intent allocation and one-shot default according to independently qualified workload. Four tests pass: actual paired session replay, real HKB cap/determinism, independent owner-group model support, novel collision/identity safety.

Files: benchmark_continuation_learning.py, continuation_learning_metrics.json, test_continuation_learning.py. Code/source pins in JSON; V1 scratch only, not for publication.
