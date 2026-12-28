# V587 — source-bound bitemporal knowledge journal

**Detached research candidate, continuing V586** at `8520ac54245c2c875f3b9635bd083af303426b50`. Main receiver `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed`. Native source untouched and Wave42 source qualification unchanged. Module: [native_knowledge_journal.py](../../../tools/probes/deep_research/native_knowledge_journal.py). This is an auditable knowledge revision **eligibility** mechanism, not a new answering subsystem, replacement recall, semantic parser, claim truth verifier, physical learning rule, or default organism behavior.

## Motivation and research

The distinction between valid time (when a statement applies) and transaction time (when it was known) follows temporal database work; see Fowler, Galpin and Cheney, [Language-Integrated Query for Temporal Data, GPCE 2022](https://www.sigplan-www.sigplan.hosting.acm.org/OpenTOC/gpce22.html). Hu, Wang and McAuley, [Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions / MemoryAgentBench](https://arxiv.org/abs/2507.05257), identify retrieval and selective forgetting as separate challenges. A later preprint, Levchenko, Li and Luo, [StateFuse](https://arxiv.org/abs/2607.05844), motivates exposing disagreement rather than blindly overwriting across different sources. Our implementation is neither a CRDT nor that benchmark; it tests a stricter, specifically Lane 1 owner-bound mechanism. Earlier Lane 1 research already has `memory.VersionLedger` and `versioned_routes.capture_native_version_binding` (metadata-only routing); V587 **reuses** the existing native replay ownership/chronology/four-address validation, joins it with the V586 exact DHT receipt and adds transactional observations, content fingerprints, retraction, per-source interval semantics and availability/abstention. It does not duplicate or replace native persistence.

## Mechanism

An asserted directed key, stable source stream, half-open valid interval [a,b), operation and explicit previous version are caller-attested metadata. Native trajectory ID must match that source stream and the source SHA must match actual stored native chronology; the SHA may differ on the same stream across source revisions. Source identity, validity and retraction intent are not inferred from neural similarity or cryptographically authenticated. The actual value is a digest of the *native stored target token sequence*, not arbitrary answer text supplied to the journal. Withdrawal has no value and needs an explicit previous version plus new native observation. Token digests distinguish exact stored sequences, not semantic equivalence, truth, or independent witnesses.

For requested key k, valid-time v and transaction-time t, select **within each source** s the latest covering observation:
`r_s(k,v,t) = argmax_{r: key=k, source=s, tx<=t, a<=v<b} tx`.
Open-ended intervals have b=+infinity. An expired finite correction does not replace the earlier interval outside its range; a withdrawal masks old source claims only in its declared interval. Active positive observations across different sources must agree on their exact value digest, otherwise the projection reports conflict. No last-writer-wins across sources. No votes, independent-source claim, trust weight, or confidence probability. A withdrawal does not erase history or other streams. An empty set is unknown; tombstones alone mean withdrawn. An expired or missing new episode does not implicitly reactivate its predecessor within the interval.

A bounded, all-or-nothing transaction (strict journal head CAS, same live V586 window/revision, original native self-query and verified exact receipt containing the actual observation, unique native language replay owner with complete four native addresses, original chronology, content and native source identity) validates before publication. Source chains cannot fork, duplicate native IDs cannot be consumed, invalid batch has no partial effect. Chronology constraints and duplicate observed source/trajectory/step are retained across replay eviction using native chronology conflict rules on the historical rows. Native writes are not part of journal commit; a rejection does **not** roll back a previous external physical store. Caller retains exclusive quiescent ownership.

Each live qualification checks a current V586 exact receipt and journal head, revalidates every active binding including withdrawals; if a binding changed/vanished, abstain. If positive bindings agree but any necessary positive ID is not in the exact query hits, abstain. A successful eligibility receipt contains only an intersection with those exact hit IDs in their existing order. It does not inject IDs, read out target tokens, change weights, update physiological state, or route an answer. Historical projection is metadata only; even after closing the live window it can show what was recorded at t, never produce live eligibility. `execution_permitted=False` on all returned projection, audit and eligibility objects. Any prior eligibility becomes stale after journal commit or DHT revision. The session intentionally cannot be rebound to a new owner/window or compaction incarnation. No concurrency/ABA guarantee.

Data-only audit manifests preserve immutable rows, binding/receipt digests, genesis and chained transaction head. With an **independently pinned** head, offline `verify_audit` checks exact chain, predecessor, source/owner metadata, unique observations, chronology and bounds; alteration, truncation or reorder fails. This is not a signature, durable journal loader, source authentication or proof of a truthful statement. Raw target tokens and query vectors are not in the audit manifest. Synthetic fixture records in the benchmark separately expose their own generated token IDs for reproducibility. No serialized recovery or cross-owner replay admitted. Logical bounds: at most 4,096 history rows, 32 rows per transaction, 32 source streams per directed key, 9,600 resident replay rows scanned, 4,096 targets per source payload. Defaults are 1,024/16/16. Existing native payload fingerprinting and Python allocation are **not** hard RSS bounds. Metadata lookup currently scans bounded history, commits recheck complete historical chronology; no incremental-index speedup claimed.

## Reproducible paired experiment

Three fixed seeds (5871/5873/5877), capacities 16 and 64, matched controlled synthetic source revision streams. Each panel starts with explicit assertion, conflict, same-value revision, individual withdrawals, all-withdrawn status, new assertion and finite interval correction, followed by seeded randomized overlapping validity and source revisions. Synthetic target tokens are actual teacher payloads stored in native replay, not native generated text. Actual physical input is a shared key cue plus noise; target tokens do not drive those input vectors. Query uses the first stored cue for each key (independent of its current answer), exact top-3 and full-capacity retrieval. Actual `DualHippocampus.episodic.step`, `store_episode`, V586 refresh, independent native exhaustive scalar DHT score comparator and source-owner validation. No training, free language generation or real-world knowledge corpus in this panel.

| Capacity / seeds | Native ticks & writes | Auto DHT evictions | Exact scalar comparisons | Live eligibility comparisons | Historical grid rows |
|---|---:|---:|---:|---:|---:|
| 16 / 3 | 120 | 72 | 594 | 1,422 | 3,444 |
| 64 / 3 | 120 | 0 | 594 | 1,422 | 3,444 |
| Total | **240** | **72** | **1,188** | **2,844** | **6,888** |

Every exact raw score, rank and hit count matched the independent native scalar comparator; every live eligibility status and retained ID set matched an independent ascending transaction interpreter plus resident native evidence and actual exact hits. All 6,888 historical key×valid-time×knowledge-time grid projections matched independent reference (**0 disagreements**); the 3,444 logical histories per capacity are *paired repeats*, not independent sources. 240 stale DHT receipts/revisions refused, 480 before/after checks verified complete native hippocampal logical state and torch RNG preservation across journal commits and qualifications. All six offline audit chains verified.

| Live outcome | Count / 2,844 |
|---|---:|
| Eligible agreement (IDs already in receipt) | 938 |
| Conflict | 904 |
| Not recalled (required positive ID missing) | 470 |
| Binding unavailable after eviction | 362 |
| Withdrawn | 170 |

The abstentions are intentional, not successes on a native question-answer task. No older claims resurrected after withdrawal or loss of their successor. The naive newest-*global*-covering-source rule disagreed with the declared independent source policy in 3,370/6,888 grid rows (1,685/3,444 unique matched metadata rows): conflicts were collapsed, and withdrawals could suppress known other-source assertions. This is an intentionally mismatched-policy control, **not an accuracy gain or comparison with an LLM**. Historical statuses: agreement 3,594, conflict 2,670, withdrawn 372, unknown 252. Exact query recall misses remain visible rather than replaced by the journal.

Median per-panel commit latency ranged 1.665–2.126 ms, qualification 1.186–1.666 ms, measured on these tiny CPU panels without full organism generation, paired code timings not RSS/energy. Native-state hash check outside the timing; qualification includes validation/recomputed receipt and per-active replay binding. No speed claim relative to a different architecture. This deliberately does not test native G3, GPU, actual factual understanding, physical retraction/deletion or sleep learning; those gates remain open.

## Reproduce

See [raw summary and six data-only audits](summary.json), [CPU test output](pytest.txt), [unchanged Wave42 source pin](source_gate.txt). 152 selected CPU tests pass (11 new tests plus V586, existing version route, native hippocampal/compactor/source qualification and deep-research offline checks). New negative controls include atomic batch rollback, forged source/receipt, stale head/revision, mixed owners, closure, payload drift despite unchanged DHT, chronology reuse after actual replay eviction, budget, altered offline audit and retired tombstones. Targeted sample, not the full project suite.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_knowledge_journal_v587.py --out /tmp/v587-summary.json
python -m tools.probes.prepare_wave42_release_source_qualification --record wave42-release-01d21b2
python -m pytest -q tests/test_deep_research_native_knowledge_journal.py tests/test_deep_research_native_dht_version_window.py tests/test_cam_dht_tuple_intern.py tests/test_dual_hippocampus.py tests/test_hippocampus_audit_fixes.py tests/test_v25_hippocampus_i17_regressions.py tests/test_integrated_hippocampus.py tests/test_zano_source_qualification.py tests/test_research_native_version_routes_offline.py tests/test_deep_research_v_offline.py
```

## Next gate

Design explicit durable provenance receipts and independently pinned restoration for metadata only; do not make a restored historical record live without a current independently qualified native owner and new observation policy. Then evaluate native language versioned recall/retention with held-out fact revision and same-value controls, genuine independent source documents, chronology, open-world abstention, free native answers, and honest no-external-answer routing. Compare against unchanged native retrieval and isolated metadata controls; test incorrect claims/conflicting values separately from retrieval misses. Capacity 16 reveals the real dependency on resident replay/DHT ownership: conservative abstention after loss is safe but cannot be mistaken for unlimited knowledge retention.
