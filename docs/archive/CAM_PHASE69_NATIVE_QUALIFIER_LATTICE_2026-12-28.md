# CAM LXIX: explicit contextual applicability for native bitemporal memory

**Experimental, default-off: exact admission integrity, not semantic extraction or answer generation.**

## Model

A caller declares an entity/relation and a finite tuple of restrictive applicability qualifiers Q={(dimension,value)}. Qualifier keys are canonical JSON, sorted, bounded, and reject duplicate dimensions. Different declarations for the same entity/relation live in separate exact native FactKey scopes. A query supplies an explicit qualifier tuple P, valid time v and acquired-by time k. Consider only records actually acquired by k and valid at v (half-open intervals) through the existing immutable bitemporal ledger; supersession only with explicit links to prior versions of the *same* key.

- If Q conflicts with provided P on any common dimension, it does not apply.
- If Q ⊆ P, the existing causal resolution of that key applies.
- If Q is compatible but contains an omitted active dimension, it is potentially applicable and induces conservative incomplete_context abstention (even when currently visible values happen to agree).
- Independent aligned/overlapping declarations with different values, or a known claim alongside explicit unknown, are conflict. Neither latest nor most specific wins without an explicit valid correction within the same key.
- If known, admit only actual resident, authenticated DHT episode addresses supporting the known declaration(s); historical metadata with no resident owner is known_not_resident. For all other outcomes no candidate IDs. No truth value or token is passed to native language retrieval.

This models only explicitly restrictive caller-declared applicability, not nonrestrictive annotations, ontology inference, open-world domain completeness, or natural-language qualifier discovery. It wraps the existing actual DHT pre-top-k and induced PPR / language source filter, so native score computation and physical candidate availability remain the source of retrieval.

## Actual fresh 503/509/521

24 real terminal TRAIN stores, 162 actual learning ticks, 210 native DHT + PPR query pairs, 72 true physical Life ticks with 1,008 matched consumer comparisons (14 explicit temporal/qualifier scenarios per tick). Independent oracle reconstructed the exact active records, suppression closure, qualifier match and resident allowlist from raw declarations, verified every native pre-top-k candidate and score against full native results, PPR against independently iterated actual edges, and no new/increased language vote. Each resolution also matched a ledger truncated at its acquired-by cutoff. Three actual evictions returned known_not_resident, not a fabricated live replacement.

| Outcome | DHT/PPR query pairs | Consumer comparisons | Positive DHT / PPR | Positive language vote |
|---|---:|---:|---:|---:|
| Known |75|360|44 / 44|35|
| Incomplete context |60|288|0 / 0|0|
| Conflict |30|144|0 / 0|0|
| Unknown |45|216|0 / 0|0|

All 648 incomplete/conflicting/unknown consumer comparisons and 135 graph comparisons produce no positive scoped evidence. This proves admission for explicitly declared synthetic fixtures, **not** abstention correctness on arbitrary language or semantic truth. Even known metadata frequently has no native evidence: 44/75 graph queries and only 35/360 actual consumer comparisons yield positive evidence. Report that limitation explicitly rather than equating metadata status to a correct answer. No emitted-language response accuracy claimed. Exact rollback before/after and actual evicted-owner controls.

Source SHA facc52faa494d5b0194d59aad816c8debf1e54f6d824a0d9f323490a59b988b7; [raw gzip JSON](cam_phase69_native_qualifier_lattice_2026-12-28.json.gz) SHA 1bda9a4b8325de9f49ab7cca63f36afc9f2736b7fa8ba1169b1fd77bf4d32c04; [independent audit](cam_phase69_native_qualifier_lattice_audit_2026-12-28.json) SHA 72c3c6b08a2b070365d2d299815807384ebb49696acafbafba74fd77bd6ec372.

## Research context

[Wikidata data model: restrictive vs nonrestrictive qualifiers](https://www.wikidata.org/wiki/Wikidata%3AData_model), [TRACE-KG](https://arxiv.org/abs/2604.03496), [ContextConflict, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.918/), [ProStruct-RAG](https://aclanthology.org/2026.emnlp-main.294/), [ConTExT](https://aclanthology.org/2026.findings-emnlp.706/), [IA-RAG](https://aclanthology.org/2026.findings-emnlp.817/). These provide evidence for structured applicability, conflict and temporal scope; the implementation is a conservative caller-declared native gate, not those external model frameworks or a trained reasoning system.

## Regression gates

Focused 2 passed. CPU contract + CAM: 3,403 passed, 8 skipped, 15 subtests passed (390.43 seconds); NightLab/native generation: 1,007 passed (78.68 seconds). Separate selections, not additive.

G3_tested=false; release_permitted=false.
