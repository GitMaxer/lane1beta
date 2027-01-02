# CSA25 — progressive bounded anchor acquisition with independent stop evidence

**Decision: preserve fixed CSA24 source-only acquisition.** The progressive alternative is a useful hard-cap, evidence-separation control, but extra development target observations and fitting did not pay for themselves in real WISDM transfer or controlled HKB. No default, no graph, no writes, no native activation; no further threshold tuning on already-audited HELD data.

## Mechanism

One source-only D-opt ranking fixed to maximum FIT budget before any target access. Acquire only the next unmeasured target rows when an independent DEV gate rejects a current candidate. Fixed checkpoints 10,20,40; hard FIT cap40 and explicit total cap FIT+DEV+final CAL. Caller supplies exact common-entity inventory and independent DEV/final CAL. No inferred identity, target replacement or retry after malformed, missing or revoked target association. Stop gate does not access final CAL. Cap exhaustion without DEV qualification refuses instead of opportunistically trying final CAL. Final CAL read once only after DEV stop; exact same original map FIT on accumulated selected target rows, DEV neither fit evidence nor final map support. Failure of final CAL is terminal; no additional target acquisition. Unknown target complement remains unknown. Actual HKB implementation combines exact observed receipts within a single current invocation, then existing strict fresh support projection performs requalification; no cached HKB facts across calls.

WISDM stop criterion preregistered: DEV mean group-weighted ridge forecast improvement ≥.10 over FIT target mean, ≥3 of five independent DEV actors improved, source affine observed rank ≥ceil(.70×full source affine rank). Fixed ten DEV target observations chosen source-only across five independent DEV actors (two per actor), known contexts only. DEV scales evaluation only, no fitting; no CAL/HELD target opened before stop and final predictions. HKB stop uses existing strict rank2 partial alignment on DEV, independent final strict CAL on six new anchors with same thresholds. Actual `target_read_cap` preflight conservatively includes all possible FIT+DEV+CAL rows. Controlled tests include insufficient initial rank (3 FIT →10), exact final map parity vs fixed10, cap refusal, final CAL revocation unchanged stop/no retry, actual DEV/CAL target group dependency, source partition coalescence, wrong target association and explicit cap rejection.

## WISDM real participant/context transfer

Same pinned CSA24 source/target FIT/CAL/HELD shards: 10 FIT, five CAL and 16 HELD actors in each split, 12 known / six held activity contexts. Additional DEV actors are unused C1 partition, five actors disjoint from all existing roles. Original 600/600 fixed comparison rows exactly match CSA24 numeric RMS, CAL gain, CAL gate, covered counts, selected source indices (timings naturally differ). 12 adaptive split×device arms and 624 total arm/scope rows. Prior archive and new DEV shards SHA pinned; source-only DEV source file, separate exact target rows. This is coarse participant/activity match between devices, not exact synchronization or independent causal truth.

**Stops:** 11/12 stop at10, one phone at20; all DEV qualified, 10/12 independent final CAL qualified (same as fixed10). No final CAL retry; two DEV-pass/final-CAL-fail cases demonstrate why evidence must remain separate. Mean FIT acquisition10.83 + extra10 DEV target rows =20.83 before CAL. Fixed20 read count is smaller and provides stronger transfer in both directions. RMS diagnostic (known / held-new activity), along with final CAL qualified cases. Random is mean of five draws per case; repeat cases are not independent samples.

|Device/source|Adaptive (mean FIT+DEV targets)|Fixed D-opt10|Fixed D-opt20|Fixed D-opt40|Full|
|---|---:|---:|---:|---:|---:|
|phone|.949 / 1.068 (21.67)|.950 / 1.072|.938 / 1.025|.913 / .987|.882 / .994|
|watch|.872 / 1.033 (20)|.872 / 1.033|.825 / 1.006|.789 / .997|.736 / .920|
|phone CAL|5/6|5/6|5/6|5/6|5/6|
|watch CAL|5/6|5/6|5/6|5/6|6/6|

At total acquisition~20, strong fixed farthest held-new RMS phone1.016 / watch1.011 and fixed random1.093/1.112. At 10 fixed farthest1.128/1.160 and random1.217/1.270. Adaptive improves only one phone case, no general advantage beyond fixed10 and no effect on watch. Final held-new coverage phone341/571 vs fixed10 340/571 and fixed20 347/571; watch328/571 vs fixed10 328/571 and fixed20 338/571. Adaptive diagnostic RMS includes refused cases; coverage only independent CAL-qualified. No held outcomes used to tune gates.

Cost accounting: mean total target FIT+DEV+CAL10,464 B versus fixed10 9,424 B, fixed20 10,384 B, fixed40 12,304 B, full19,744 B. Adaptive saves 47% vs full target volume, but spends ~80 B more than fixed20 on average while quality worse. DEV source scan adds mean5,600 numeric B plus separate source file/setup. Median adaptive all FIT stages + final refit ~24ms vs fixed10/20 ~11ms; planner ~9ms adaptive vs fixed10~2.5ms and fixed20~4ms; actual row reads and DEV evaluation separately counted. Full target fit contiguous one file read; selective rows require separate reads, no latency gain. Exact fixed full is strongest comparator where observations cheap. Stop diagnostic gates not factual truth, no synthetic claim of semantics or causal learning.

## Actual HKB typed fixture

6 seeds × widths4/8 =12 owners, 60 candidate FIT anchors in 20 independent source groups, six separate DEV anchors, six final CAL,12 held target audit. Source-only setup84 actual source reads, each strategy fresh current84 source reads; HKB project strict support requalification44 calls at budget10,144 full. Fixed budgets10/20/40/full, D-opt/farthest/fixed prefix and three balanced random draws; 240 actual arms total. Every adaptive arm stops10, then 11/12 final CAL qualifies, 132/144 held candidate projections within .045; fixed10 D-opt exactly matches qualification and held count, width8 prefix weaker. Adaptive needs 10 FIT+6 DEV+6 CAL=22 target calls, fixed10 requires16; both preserve unknown target rank2/6. Width4 target bytes adaptive~30.9KB vs fixed10~22.5KB; width8 ~35.8KB vs26KB; direct full66 target calls. Direct held audit only12 target query rows, cheaper for one batch where those facts already available. Adaptive overhead not warranted in this controlled map. HKB writes occur only to create authored benchmark fixture or explicit adversarial mutation; per-arm reads leave body bytes exact. No native execution authority.

## Reproduction

```
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_progressive_acquisition --prior /path/to/goa-anchor-acquisition --descriptor /path/to/atlas-descriptors.json --shards /path/to/goa-progressive-acquisition --reference experiments/knowledge_core_unification/goa_orange/anchor_acquisition_results.json.xz
OPENBLAS_NUM_THREADS=1 python -m experiments.knowledge_core_unification.goa_orange.benchmark_hkb_progressive_acquisition
OPENBLAS_NUM_THREADS=1 python -m unittest experiments.knowledge_core_unification.goa_orange.test_progressive_acquisition
```

Compressed results retain selections, DEV actor/source identities, per-stage gate decisions and cost, final target source commitments before audit, fixed comparators and qualification. Actual public sensor data external. Fixed CSA24 quality-per-acquisition remains incumbent; a future adaptive idea would need truly costly target reads, already available independently witnessed DEV measurements, or independently preregistered geometry-only stopping evidence. This experiment provides no reason to add another learned stop threshold variant on these same HELD samples.
