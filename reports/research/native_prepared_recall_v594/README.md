# V594 — exact physical query receipt for retained earlier native recall

V592 refused a previous-tick Pool C recall because the final physical modality query can differ. This phase implements the missing source evidence without altering native dispatch. [Diagnostic](../../../tools/probes/deep_research/native_prepared_recall_receipt.py) temporarily installs a bounded same-thread Python return profiler only around actual stock target-blind native prefill. It observes the actual `DualHippocampus.verify` return frame called by stock `DualHippocampus.tick` with physical theta gate, actual `slot_codes`, original raw recall IDs/scores, hippocampal/chemistry/MoE clocks, and exact current DHT revision. No monkeypatch of native method identity (the native fast path checks stock methods). No retained frame/tensor references, only copied bounded data, digest and actual tick. Existing profile hook refuses rather than being replaced; hook restored in finally and captures capped at 16. The exact window must be fresh at capture and after prefill (same quiescent owner, no ABA assumed).

For stock previous-tick recall, require matching owner's actual `_language_recall` tuple (tick, IDs, raw scores), age within stock theta cycle, witnessed successful same prefill verifier, exact revision and codes; reject missing, old, ambiguous, stale or mismatched provenance. For current recall require exact current physical hippocampal tick match. If no qualifying observed recall, do not manufacture one. Then qualify key/source and exact actual earlier query via V586/V587, intersect stock raw max-vote winning owners with currently qualified native source witnesses exactly as V592. No recomputation of lower scores, insertion of candidate IDs, mutation of answer logits, or generation route; read-only **preview**, not a production route. Caller supplies semantic key and valid time. Actual physical query dynamics advance on disposable owner, learning disabled; SLL projector and current DHT owner/head unchanged. Not a signature or source authentication.

## Matched actual native experiment

Same seed panels 5921/5923/5927, same ordered real IUPAC source old/new observations and 72 target-blind seen/held-out prompts as V592. 30 genuine terminal source stores/135 training ticks, 144 native query ticks, full 50,257 GPT-2 BPE vocabulary. Capture and baseline gates applied to the **same raw native prefill**. All 72 original V592 raw votes, baseline retained votes and actual stock recalled ID lists independently reproduce exactly even with profiler enabled: the diagnostic does not alter observed raw recall. Successful actual stock recall 18/72, all 18 physically bound and exact source qualified; 54 no stock recall, no captured proof. All 18 captured verification calls showed chemistry pre-cortical tick exactly one ahead of MoE, as the actual native ordering here dictates, then clocks aligned at query completion. Nine actual retained previous-tick recalls bound to their true earlier codes, and all nine differ from last tick codes (direct confirmation why V592 refused the final-code approximation).

| Stage/prompt | Queries | V592 same-observation retained raw votes | V594 physically bound retained votes |
|---|---:|---:|---:|
| old / seen | 18 | 0 | 0 |
| old / held-out | 18 | 0 | 5 |
| revised / seen | 18 | 7 | 7 |
| revised / held-out | 18 | 0 | 0 |
| total | 72 | **7** | **12** |

114 raw token-vote entries unchanged. Retained exact unmodified raw entries rise 7→12 (+5 witnessed, +71.4% on small count); positive query count 5→10 including five old-stage held-out prompts. No revised-stage held-out witness yet. Only recover votes already actually present and whose max winning episode is currently source-eligible; no native free-answer accuracy or retention fraction claim. This is measured provenance/availability improvement, not artificial output. V593 still showed no free correct answer, so do not activate answer routing.

[Raw output](summary.json). Ten pure negative/positive receipt tests verify wrong previous owner tuple, score, ID, stale age, revision, prefill boundary, ambiguous tick, tampered digest, invalid shape/clock; physical capture verified by full three-seed probe. Latest observed main `66bd740a94804974921c4d4e96e6f6cfeeb805ce`: unchanged [STEPGUARD gate](source_gate.txt), [218 selected tests passed](current_main_pytest.txt) on detached overlay, independent actual benchmark on research receiver. No native file edits. No G3 or native acceptance claim.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_prepared_recall_v594.py --assets /path/to/gpt2 --out /tmp/594.json
python -m pytest -q tests/test_deep_research_native_prepared_recall_receipt.py
```
