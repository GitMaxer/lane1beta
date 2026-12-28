# V592 — target-blind Pool C ancestry preview for current source revisions

Continues V591 real-source language observations. Native Pool C already exposes raw per-token max votes, every positive native episode owner and tied winning owners via `DualHippocampus.language_evidence(...capture_vote_ancestry=True)`. The detached preview uses exactly that stock **pre-neuromodulation** raw score ancestry, not a reconstruction, score scaling, final Mesh input or answer logits. [Mechanism](../../../tools/probes/deep_research/native_current_source_vote_preview.py) runs a genuine native target-blind prompt prefill with learning flags temporarily disabled on explicitly disposable core, then obtains actual stock episodic evidence and a V586 exact DHT query on the physical last hippocampal modality. Journal V587 qualifies current bitemporal source row(s) for caller-supplied directed key, expected head and DHT revision. The caller supplies semantic key/valid time; no text-to-fact parsing or external answer lookup introduced.

For each raw token max (v_t=max_i c_{it}), return the unchanged value only if at least one actual tied winning native episode belongs to (current eligible ∩ actual stock recalled). Otherwise remove that diagnostic vote entirely. A current episode that contributed a lower-than-max score cannot justify the old higher score, so it is dropped (not recomputed). No token/score/ID is injected. Raw recalled and winner/owner metadata must be unique, finite, correctly scoped; malformed provenance fails closed. If native stock recall was retained from an earlier physical tick, refuse all such vote eligibility rather than binding earlier recall to last tick's different modality. No write to neural state/readout beyond actual native query dynamics; check V586 owner/head freshness and unchanged SLL projector; learning flags restored. No generated answer, no runtime default change, no whole owner rollback or release.

## Actual experiment

Three independent seeds 5921/5923/5927, actual 2×128 core with all 50,257 GPT-2 BPE vocabulary IDs, old and revised IUPAC source record inventory from [V591](../native_language_source_v591/README.md). Each seed independently stores 10 real integrated source observations, 135 native training ticks total. Actual target-blind native prefill in sequence: at old and revised stages, each six keys gets one held-out paraphrase and one seen prompt. No per-query answer or token selection; probes share the exact same actual raw vote observation with the detached comparison. 72 query observations, 144 added physical query ticks. All 72 exact full-resident source qualifications succeeded; this is **not stock retrieval success**.

| Stage / prompt | Physical queries | Raw token-vote entries | Retained exact raw entries | Retained previous tick |
|---|---:|---:|---:|---:|
| old / seen | 18 | 0 | 0 | 0 |
| old / held-out | 18 | 60 | 0 | 9 |
| revised / seen | 18 | 54 | 7 | 0 |
| revised / held-out | 18 | 0 | 0 | 0 |
| Total | **72** | **114** | **7** | **9** |

Stock recall status: 54 no recall, 9 supported current, 9 supported previous tick. Positive raw votes in 18 queries. Current eligible tied winning witness present in just **5 queries**, all seen revisited source prompts; 58 no current winning witness, 9 previous-tick refused. All seven retained raw entries match exact original raw token scores without reweighting, including two EOS entries. This identifies the distinction between numerical complete DHT source eligibility and actual native cue availability. No held-out retained vote yet, so no generalization/acquisition claim, and the 107 removed entries are not an accuracy gain or proof of corrected output. The next narrow gate is capture the actual physical earlier recall query with exact receipt and independently validate retained recall; do not broaden by assuming it was the same query. Event availability in native Mesh remains separate.

[Raw panel summary](summary.json). Seven additional pure filter tests cover tied eligible winner, stale larger score, no recovery of lower score, foreign/not-recalled id, retained previous tick, malformed/nonfinite/duplicate ancestry. Actual native prefill path exercised by the probe. Latest independently observed main `66bd740a94804974921c4d4e96e6f6cfeeb805ce` selected detached overlay **205 tests passed** [output](current_main_pytest.txt), [STEPGUARD qualification](source_gate.txt) unchanged. Actual probe run on research receiver, tests on current receiver separately; no native source edits.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_current_source_vote_v592.py --assets /path/to/gpt2 --out /tmp/592.json
python -m pytest -q tests/test_deep_research_native_current_source_vote_preview.py
```
