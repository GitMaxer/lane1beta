# Ziwago SCCO I-15 — Capture-ready replay and interference

## Scope

I-14 measured many tagged replay operations with no actual transfer. I-15 adds an **opt-in physical capture-readiness filter**, not an episode-specific credit or behavioral utility estimator. The original host priority is retained among ready records. Existing awake training, language decoder, metabolic equations, native wake criteria and SCCO shadow execution are unchanged. In a separate controlled decay assay we test the slow/fast memory law. In paired real host runs we test actual subsequent contradictory supervised learning; no general retention advantage is established.

## Use

```python
core.scco_metabolic_mode = 'calcium'
core.life.cfg.replay_qualification_enabled = True
core.life.cfg.replay_audit_enabled = True  # optional, expensive audit
core.life.sleep_report = {}
```

Default qualification is False. Read `core.life.sleep_report['cortical_replay_qualification']` for scan counts, checked records, dense profile cells, cue checks and predicted L1, and `cortical_tagged_replay` / `cortical_tagged_replay_audit` for actual transfer. Counts refer to operations, not globally unique contacts. `matching_synapses` in opt-in qualified capture counts only nonzero actual transfers, whereas the legacy count includes all consumed matching tags; use `transferred_synapses` from audit for direct comparison. `predicted_l1` is reduced per presynaptic index, and small floating reduction differences from actual L1 are expected. Audit has extra tensor-copy cost. No new dependency. Backwards checkpoint compatibility not exercised; new flags use getattr defaults in live driver.

## Algorithm

`plan_capture` computes the host's clamped portion/new slow weight/actual rounded delta, limited to tagged connected cue-active FF contacts; `preview_capture` is read-only. Factor zero means no change. `qualified_capture` updates only contacts with nonzero actual slow change, subtracts that change from fast, clears only the transferred tag. Nontransferring contacts are left alone (ordinary tag aging still applies). Existing host bounds assumed valid. `select_capture` tests the existing replay queue in descending original priority, stable ties. On each scan, it builds the sum of absolute possible transfers per presynaptic input once per referenced column. A candidate is ready when its nonzero presynaptic cue intersects positive mass. Dense profiles are not cached across ticks; grouped sums are only used for readiness, not priority. Exact actual transfer is recomputed after the cortical tick. Existing metabolic/learning/phase/interval admission remains in force. Separate scan time throttles empty scans too. Unready records remain in the bounded existing queue; no TTL or episode provenance added. If a candidate becomes nontransferable between preview and actual capture, replay has already executed and the record is consumed, though no tags are consumed by zero transfer. No transaction across the entire host tick is claimed. Queue can hold stale records and existing eviction remains; scans are not charged to modeled ATP and dense cell counts exclude all other computation. No skipping physical ticks. This is a capture-only policy, not appropriate if nontransfer replay has other functional roles. No FEC/SEM changes.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python run_retention_15.py
python run_interference_15.py --seeds 2503 2609 --workers 3
python summarize_15.py
```

The corpus is not needed. Tests use existing reduced CPU 3x64 host and PyArrow test-only stub if missing. The final result files are six individual runs and `interference_15.json`; `profile_direct_15_2503.json` and the original run log preserve the direct-scan pilot before grouping by pre index. The pilot used `preview_capture` separately on every referenced column of every considered queue entry; same stable priority order, same scan interval. Final seed 2503 qualified run reran with grouped profiles; seed 2609 qualified already used final profiles. `summarize_15.py` compares pilot to final on learned and post weights, chemistry, replay stats, and all test/interference results (exact equality); scan prediction sum and timing excluded. The direct pilot's 3,132 records / 9,350 cue checks / 38,297,600 dense cells become 3,132 / 9,350 / 614,400 (98.40% less dense-cell work in preview only). The original run log includes the pilot; final `profile_15_2503.log` records optimized rerun. No claim of whole-host speedup.

## Actual host experiment

Two fresh seeds 2503, 2609, three variants each (legacy capture, qualified capture, rest-only clears queue). All identical training within seed (hash of FF learned weights and tags matches), synthetic three-class prototypes and independent noisy held-out cues as in I-14, 72 training/36 test cues per seed, 12 ticks each. Existing local training and SpikingLanguageLoop.learn with true class, record_credit with measured nonzero cross-entropy, no manually assigned tags or ATP. I-06 sensory calibration, I-13 calcium mode, criticality disabled, ordinary training inactive during sleep. All six wake after 3,000 physical ticks. Post-sleep evaluate on same held-out cues in restored diagnostic copies; FF fast zeroing is separate intervention. Then 36 actual contradictory training presentations using first 36 training inputs with rotated class labels `(k+1)%3`, no record_credit in this phase. All branches complete 36. Evaluate old labels and rotated labels on held-out cues using same predictions; diagnostic restores only pre-conflict output matrix w_projector, not learned encoders or cortex. This is deliberately conflicting labeling, not independent new task acquisition; inability to acquire new labels limits conclusions. All evaluation windows end awake, not guaranteed phase throughout each window. Full snapshot restoration checked by I-14 evaluate helper. 25,776 committed ticks plus 12,960 diagnostic ticks for six final runs; the extra direct-scan pilot is excluded.

## Results

| Metric | Legacy capture | Qualified | Rest only |
|---|---:|---:|---:|
| Replays | 99 | 7 | 0 |
| Productive replays | 7 | 7 | 0 |
| Actual transfer count | 1462 | 1462 | 0 |
| Actual slow L1 (audit) | 2.237393379 | 2.237393379 | 0 |
| Consumed without transfer | 10892 | 0 | 0 |
| Pending records at wake | 45 | 137 | 0 |
| Mean effective model load | .2739085 | .1867700 | .1856914 |
| Mean wake release | .7006345 | .7647657 | .7668144 |
| Old task before sleep | 48/72 | 48/72 | 48/72 |
| Old task after sleep | 42/72 | 44/72 | 47/72 |
| Old task after conflict | 53/72 | 44/72 | 46/72 |
| Rotated labels after conflict | 18/72 | 23/72 | 22/72 |
| Old task with old output matrix | 50/72 | 45/72 | 53/72 |

Combined FF effective weight shift L1 from capture = 0 for each final branch before subsequent learning. Same transfer counts and audit L1, not necessarily identity of contacts inferred from count alone. Number of replay events -92.93%; model load -31.81% (scan work uncharged), no wall-clock gain established. Qualified mode did not improve retention versus legacy or rest; old task after conflict worse than legacy, rotated-label results low and below/near chance. Replays without transfer can have dynamic effects; changing schedule changes later physiology and training. The small synthetic experiment does not isolate a causal FF contribution to behavioral retention.

## Isolated decay assay

5 seed x 2 signs, GenesisSynapse 12x16 with deliberately initialized slow and fast weights, matched slow-only baseline, 10% capture, actual advance_time(..., decay_weights=True) at intervals. No new input or learning. Initial combined weight equal; subtract aged matched slow-only baseline and normalize by initial additive fast L1. At 4000 ms no capture retains .13527 vs .22094; at 8000 ms .01830 vs .11488 (6.28x). Supports the existing two-reservoir decay law under explicitly enabled decay, not observed natural host forgetting or behavior.

## Next

Episode-specific responsibility and a bounded stale-record policy before expanding replay; separate capture from useful reactivation. Use distinct old/new tasks and frozen/continually trained encoders, measure retention over time and compare actual slow/fast contribution under matched physiological history. Ultimately integrate FEC and SCCO SEM with this controller; do not infer language improvement from weight retention. No full-size GPU, pretrained checkpoint, natural-language or live SCCO consolidation validation in this release.
